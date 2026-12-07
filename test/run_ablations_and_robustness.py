"""Sanitized Reproduction Suite for Paper Tables V, VI, VII & Supplement Tables S-VI, S-VII.

Covers every auxiliary/ablation experiment in the IEEE TCSVT paper with 0 internal dependencies:
  - `--suite ablations`  : Table V (15 unified DirectOneHopPGDU runs: 7 ablations + 8 anchor/K_NS/EMA-beta sweeps on Market-1501 STRIDE)
  - `--suite edge`       : Table S-VI (Edge deployment sensitivity: B in {16, 32}, Q in {512, 1024})
  - `--suite robustness` : Table VI (Reverse camera order on Market/MSMT17 + 3-seed Market i.i.d.)
  - `--suite efficiency` : Table VII (Exact CUDA-synced peak VRAM, ms/batch64, ms/img, FPS for all methods)
  - `--suite plugandplay`: Table S-VII (VLM-free Stage-1 DirectOneHopPGDU on external TEMP*-Stream & SAR-Stream)
  - `--suite all`        : Runs all 5 suites cleanly with `--resume` support.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.baselines import (
    CoTTAStreamingEngine,
    PRAISEAttributeBank,
    PRAISEStreamingEngine,
    S2PStreamingEngine,
    SARStreamingEngine,
    TEMPStreamingEngine,
)
from core.datasets import build_stream_order, load_reid_dataset
from core.hub import resolve_checkpoint
from core.orps import ORPSStreamingReferee, build_orps_basis
from core.pg_du import DirectOneHopPGDU
from core.streaming_eval import causal_column_znorm, compute_drr, evaluate_from_sim_matrix, evaluate_per_camera_stage
from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import UGSSAConfig, UGSSAEngine
from core.utils import extract_adaptable_from_u8, extract_siglip2_naflex_two_views, make_progress, preload_u8_tensor
from core.vlm_wrappers import CLIPReIDWrapper, SigLIP2Wrapper
from test.run_benchmark import _eos_sim_cpu_fp16, run_competitor_stream, run_ours_stream


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: str, payload: Dict) -> None:
    if isinstance(payload, dict) and "timestamp" in payload:
        payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def unified_adaptive_cfg(**kw) -> UGSSAConfig:
    base = dict(
        method="ug_ssa_self", adapt_mode="lora_last6", lr=2.5e-4, w_view=0.4, w_pos=1.0,
        w_distill=2.0, w_hard_neg=0.6, w_l2sp=0.3, w_feat_anchor=0.15, max_pos_per_row=4,
        use_reservoir=True, use_full_ugssa=True, use_abstention_nce=True, use_recip_distill=True,
        require_mnn_pos=True, adaptive_thresholds=True, alpha_recip=0.45, eta_sem=0.14,
        use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38,
        l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80, seed=42,
    )
    base.update(kw)
    return UGSSAConfig(**base)


def _run_ablation_case(
    tag: str, model: AdaptableCLIPReID, referee: ORPSStreamingReferee, cfg: UGSSAConfig,
    gallery_samples, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams,
    q_init_reid, q_alpha_self, src_thr_raw: float, src_thr_z: float,
    pgdu_gamma: float = 0.5, pgdu_ns_iters: int = 12, pgdu_ema_beta: float = 0.97,
    batch_size: int = 64, stream_mode: str = "stride_cam_seq", device: str = "cuda",
) -> Dict:
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=cfg.seed)
    ord_t = torch.tensor(orig_order, dtype=torch.long)
    N_q, N_g = q_init_reid.shape[0], g_u8.shape[0]
    D = q_init_reid.shape[1]
    K_attr = q_alpha_self.shape[1] if q_alpha_self is not None else 32
    is_pure_visual = (cfg.method == "pure_visual_tta")
    eff_referee = None if is_pure_visual else referee
    eff_gamma = 0.0 if is_pure_visual else pgdu_gamma

    engine = UGSSAEngine(model=model, referee=eff_referee, cfg=cfg, device=device)
    pgdu = DirectOneHopPGDU(
        feat_dim=D, num_attrs=K_attr, ema_beta=pgdu_ema_beta, lambda_r=0.002, lambda_s=0.05,
        n0_shrink=0.15, gamma=eff_gamma, ns_iters=pgdu_ns_iters, recompute_every=1, device=device,
    )
    Q_0 = q_init_reid.to(device).float()
    Q_al = None if (is_pure_visual or q_alpha_self is None) else q_alpha_self.to(device).float()
    Q_pg = Q_0.clone()
    sim_pg_z = torch.empty((N_q, N_g), dtype=torch.float16)
    G_canon_s = torch.empty((N_g, D), dtype=torch.float32, device=device)

    fit_ms, q_ms, step_idx = 0.0, 0.0, 0
    cursors = range(0, N_g, batch_size)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + batch_size)
        bt = ord_t[cursor:end_c]
        step_idx += 1

        def _hk(zp, zc, al, z0):
            nonlocal fit_ms
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tp0 = time.time()
            pgdu.update(z0, zc, al)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            fit_ms += (time.time() - tp0) * 1000.0
            return (pgdu.forward_linear, pgdu.inverse_linear)

        so = engine.adapt_step(g_u8[bt], on_paired_update=_hk)
        z_c = so["z_curr"]
        with torch.no_grad():
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tq0 = time.time()
            Q_pg = pgdu.forward_full(Q_0, Q_al)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            q_ms += (time.time() - tq0) * 1000.0
            G_canon_s[cursor:end_c] = pgdu.inverse_linear(z_c)
            sim_pg_z[:, cursor:end_c] = causal_column_znorm(Q_pg @ z_c.t()).to(torch.float16).cpu()
        eff_anc = getattr(engine, "_eff_anc", cfg.w_feat_anchor)
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())} anc={eff_anc:.2f}")
    pbar.close()

    gp_s, gc_s = g_pids[ord_t], g_cams[ord_t]
    pa_z = evaluate_from_sim_matrix(sim_pg_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=src_thr_z, device=device)
    del sim_pg_z
    pb = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pg, pgdu.forward_linear(G_canon_s)), q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=src_thr_raw, device=device)
    del G_canon_s

    with torch.no_grad():
        Q_T = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
        G_T = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
        ortho_err = float((pgdu.R.t() @ pgdu.R - torch.eye(D, device=device)).abs().max().item())

    sim_ora = _eos_sim_cpu_fp16(Q_T, G_T)
    eos_ora = evaluate_from_sim_matrix(sim_ora, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, G_T), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pg, G_T), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    cam0 = evaluate_per_camera_stage(sim_ora[:, g_cams == 0], q_pids, q_cams, g_pids[g_cams == 0], g_cams[g_cams == 0], device=device).get("cam_0", {})
    del sim_ora

    cos_nc = float((Q_0 * Q_T).sum(-1).mean().item())
    cos_pg = float((Q_pg * Q_T).sum(-1).mean().item())
    drr = compute_drr(eos_pg["mAP"], eos_nc["mAP"], eos_ora["mAP"])
    res = {
        "tag": tag,
        "batch_size": batch_size,
        "queue_size": cfg.queue_size,
        "steps": step_idx,
        "queue_plus_ring_mb": round(29.33 * (cfg.queue_size / 2048.0), 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "pgdu_params": {"gamma": eff_gamma, "ns_iters": pgdu_ns_iters, "ema_beta": pgdu_ema_beta},
        "pgdu_fit_ms_per_step": round(fit_ms / max(1, step_idx), 3),
        "pgdu_applyQ_ms_per_step": round(q_ms / max(1, step_idx), 3),
        "pgdu_ortho_err": ortho_err,
        "protocol_A_zcal_pgdu": pa_z,
        "protocol_B_retroactive_pgdu": pb,
        "end_of_stream_exact": {
            "oracle": eos_ora, "no_comp": eos_nc, "pgdu": eos_pg,
            "drr_pgdu_pct": round(drr, 2), "cos_align_nocomp": round(cos_nc, 5), "cos_align_pgdu": round(cos_pg, 5),
        },
        "cam_0_eos": cam0,
    }
    print(
        f"  [{tag:28s}] ({res['elapsed_sec']:4.1f}s, fit={res['pgdu_fit_ms_per_step']:.2f}ms, orth={ortho_err:.1e}) | "
        f"EOS={eos_ora['mAP']:.2f}%/{eos_ora['Rank-1']:.2f}% | PA_Z={pa_z['mAP']:.2f}% | PB={pb['mAP']:.2f}% | "
        f"EOS_PG={eos_pg['mAP']:.2f}% (DRR={drr:.1f}%) | Cam0={cam0.get('mAP',0):.2f}%",
        flush=True,
    )
    return res


@torch.no_grad()
def _forward_ln_source_frozen(model: AdaptableCLIPReID, src_ln: Dict[str, torch.Tensor], x_norm: torch.Tensor) -> torch.Tensor:
    saved = {}
    try:
        for name, p in model.visual.named_parameters():
            if name in src_ln:
                saved[name] = p.data.clone()
                p.data.copy_(src_ln[name])
        r0, _, _ = model.forward_normalized(x_norm)
        return F.normalize(r0, dim=-1)
    finally:
        for name, p in model.visual.named_parameters():
            if name in saved:
                p.data.copy_(saved[name])


def _run_plugandplay_case(
    tag: str, engine_name: str, model: AdaptableCLIPReID, gallery_samples,
    q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init_reid, stream_mode: str,
    src_thr_raw: Optional[float], src_thr_z: Optional[float], device: str = "cuda",
) -> Dict:
    t0 = time.time()
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=42)
    ord_t = torch.tensor(orig_order, dtype=torch.long)
    N_q, N_g, D = q_init_reid.shape[0], g_u8.shape[0], q_init_reid.shape[1]

    engine = SARStreamingEngine(model, device=device) if engine_name == "sar_stream" else TEMPStreamingEngine(model, device=device)
    src_ln = {n: p.detach().clone() for n, p in model.visual.named_parameters() if p.requires_grad}

    def _new_pgdu():
        return DirectOneHopPGDU(
            feat_dim=D, num_attrs=1, ema_beta=0.97, lambda_r=0.002, lambda_s=0.05,
            n0_shrink=0.15, gamma=0.0, ns_iters=12, recompute_every=(2 if N_g > 40000 else 1), device=device,
        )

    pgdu = _new_pgdu()
    Q_0 = q_init_reid.to(device).float()
    Q_pg = Q_0.clone()
    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_pg_z = torch.empty((N_q, N_g), dtype=torch.float16)
    G_canon_s = torch.empty((N_g, D), dtype=torch.float32, device=device)

    prev_resets = 0
    cursors = range(0, N_g, 64)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + 64)
        bt = ord_t[cursor:end_c]
        imgs_u8 = g_u8[bt]
        with torch.no_grad():
            z0 = _forward_ln_source_frozen(model, src_ln, model.normalize_u8(imgs_u8))
        _, z_curr = engine.adapt_step(imgs_u8)
        cur_resets = int(getattr(engine, "resets", 0))
        if cur_resets > prev_resets:
            pgdu = _new_pgdu()
            prev_resets = cur_resets
        with torch.no_grad():
            pgdu.update(z0, z_curr, torch.zeros((z_curr.shape[0], 1), dtype=torch.float32, device=device))
            Q_pg = pgdu.forward_linear(Q_0)
            G_canon_s[cursor:end_c] = pgdu.inverse_linear(z_curr)
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(Q_0 @ z_curr.t()).to(torch.float16).cpu()
            sim_pg_z[:, cursor:end_c] = causal_column_znorm(Q_pg @ z_curr.t()).to(torch.float16).cpu()
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())} resets={cur_resets}")
    pbar.close()

    gp_s, gc_s = g_pids[ord_t], g_cams[ord_t]
    pa_nc_z = evaluate_from_sim_matrix(sim_nc_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=src_thr_z, device=device)
    pa_pg_z = evaluate_from_sim_matrix(sim_pg_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=src_thr_z, device=device)
    del sim_nc_z, sim_pg_z
    pb = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pg, pgdu.forward_linear(G_canon_s)), q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=src_thr_raw, device=device)
    del G_canon_s

    Q_T = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    G_T = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    eos_ora = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_T, G_T), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, G_T), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pg, G_T), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    cos_nc = float((Q_0 * Q_T).sum(-1).mean().item())
    cos_pg = float((Q_pg * Q_T).sum(-1).mean().item())
    drr_eos = compute_drr(eos_pg["mAP"], eos_nc["mAP"], eos_ora["mAP"])
    res = {
        "tag": tag, "engine": engine_name, "stream_mode": stream_mode,
        "resets": int(getattr(engine, "resets", 0)), "elapsed_sec": round(time.time() - t0, 2),
        "protocol_A_zcal": {"no_comp": pa_nc_z, "pgdu": pa_pg_z, "gain_mAP": round(pa_pg_z["mAP"] - pa_nc_z["mAP"], 2)},
        "protocol_B_retroactive_pgdu": pb,
        "end_of_stream_exact": {
            "oracle": eos_ora, "no_comp": eos_nc, "pgdu": eos_pg,
            "drr_pgdu_pct": round(drr_eos, 2), "cos_align_nocomp": round(cos_nc, 5), "cos_align_pgdu": round(cos_pg, 5),
        },
    }
    print(
        f"  [PNP {tag:28s}] ({res['elapsed_sec']:4.1f}s) | EOS={eos_ora['mAP']:.2f}% (NoC={eos_nc['mAP']:.2f}% -> PG={eos_pg['mAP']:.2f}%, DRR={drr_eos:.1f}%) | "
        f"PA_Z={pa_nc_z['mAP']:.2f}% -> {pa_pg_z['mAP']:.2f}% ({res['protocol_A_zcal']['gain_mAP']:+.2f}%) | PB={pb['mAP']:.2f}%",
        flush=True,
    )
    return res


def run_efficiency_benchmark(
    data_root: str, ckpt_msmt: str, clip_backbone: str, siglip2_backbone: str,
    skip_siglip2: bool = False, n_warmup: int = 5, n_measure: int = 40, batch_size: int = 64, device: str = "cuda",
) -> Dict:
    print("\n=== [SUITE: EFFICIENCY] Peak CUDA VRAM, ms/batch64 & FPS (Table VII) ===", flush=True)
    ds = load_reid_dataset("market1501", data_root)
    q_u8, _, _ = preload_u8_tensor(ds.query, mode="resize_256x128")
    g_u8, _, _ = preload_u8_tensor(ds.gallery[: (n_warmup + n_measure) * batch_size], mode="resize_256x128")

    clip_base = CLIPReIDWrapper(ckpt_msmt, clip_hf_id=clip_backbone, device=device)
    self_basis = build_orps_basis(clip_base.encode_texts, clip_base.logit_scale, None, is_siglip=False)
    praise_bank = PRAISEAttributeBank(clip_base.encode_texts, device=device)
    clip_base.offload_text_encoder()

    model = AdaptableCLIPReID(clip_base, use_frozen_bn=True, device=device)
    model.configure("frozen")
    q_init = extract_adaptable_from_u8(model, q_u8, batch_size=256)
    referee = ORPSStreamingReferee(basis=self_basis, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
    Q_0 = q_init["reid"].to(device).float()
    Q_al = referee.encode_semantic_state(q_init["vl"], q_init["part"])["alpha_simplex"].to(device).float()
    total_params = sum(p.numel() for p in model.visual.parameters())
    methods: Dict[str, Dict] = {}

    def _reset_mem():
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    # 1. Source-Only
    _reset_mem()
    model.configure("frozen")
    with torch.no_grad():
        for i in range(n_warmup + n_measure):
            if i == n_warmup:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()
            z, _, _ = model.forward_normalized(model.normalize_u8(g_u8[i * batch_size : (i + 1) * batch_size]))
            _ = Q_0 @ z.t()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        el = time.time() - t0
    methods["source_only"] = {
        "trainable_params": 0, "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if str(device).startswith("cuda") else 0.0,
        "ms_per_batch64": round(el / n_measure * 1000.0, 2), "ms_per_image": round(el / (n_measure * batch_size) * 1000.0, 3),
        "fps": round((n_measure * batch_size) / el, 1), "raw_images_stored": 0,
    }

    # 2. All 5 streaming competitors
    for cname, maker in [
        ("temp_stream", lambda: TEMPStreamingEngine(model, device=device)),
        ("praise_stream", lambda: PRAISEStreamingEngine(model, praise_bank, device=device)),
        ("s2p_stream", lambda: S2PStreamingEngine(model, seed=42, device=device)),
        ("cotta_stream", lambda: CoTTAStreamingEngine(model, seed=42, device=device)),
        ("sar_stream", lambda: SARStreamingEngine(model, device=device)),
    ]:
        _reset_mem()
        eng = maker()
        tp = model.count_trainable_params()
        for i in range(n_warmup + n_measure):
            if i == n_warmup:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()
            _, zc = eng.adapt_step(g_u8[i * batch_size : (i + 1) * batch_size])
            with torch.no_grad():
                _ = Q_0 @ zc.t()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        el = time.time() - t0
        methods[cname] = {
            "trainable_params": int(tp), "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if str(device).startswith("cuda") else 0.0,
            "ms_per_batch64": round(el / n_measure * 1000.0, 2), "ms_per_image": round(el / (n_measure * batch_size) * 1000.0, 3),
            "fps": round((n_measure * batch_size) / el, 1), "raw_images_stored": 0,
        }
        del eng

    # 3. POLAR-ReID (Self-VL Unified Adaptive + DirectOneHopPGDU)
    _reset_mem()
    eng_s = UGSSAEngine(model, referee, unified_adaptive_cfg(method="ug_ssa_self"), device=device)
    pgdu = DirectOneHopPGDU(feat_dim=Q_0.shape[1], num_attrs=Q_al.shape[1], ema_beta=0.97, lambda_r=0.002, lambda_s=0.05, n0_shrink=0.15, gamma=0.5, ns_iters=12, recompute_every=1, device=device)
    sp = model.count_trainable_params()
    pgdu_ms = 0.0
    for i in range(n_warmup + n_measure):
        if i == n_warmup:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.time()
            pgdu_ms = 0.0
        def _hk(zp, zc, al, z0):
            nonlocal pgdu_ms
            if i >= n_warmup and str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tp0 = time.time()
            pgdu.update(z0, zc, al)
            if i >= n_warmup:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                pgdu_ms += (time.time() - tp0) * 1000.0
            return (pgdu.forward_linear, pgdu.inverse_linear)
        so = eng_s.adapt_step(g_u8[i * batch_size : (i + 1) * batch_size], on_paired_update=_hk)
        with torch.no_grad():
            if i >= n_warmup and str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tq0 = time.time()
            q_pg = pgdu.forward_full(Q_0, Q_al)
            if i >= n_warmup:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                pgdu_ms += (time.time() - tq0) * 1000.0
            _ = q_pg @ so["z_curr"].t()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    el = time.time() - t0
    methods["polar_reid_adaptive_self_vl"] = {
        "trainable_params": int(sp), "trainable_pct_of_vit": round(sp / total_params * 100.0, 3),
        "trainable_mb": round(sp * 4 / (1024 ** 2), 3),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if str(device).startswith("cuda") else 0.0,
        "ms_per_batch64": round(el / n_measure * 1000.0, 2), "pgdu_total_ms_per_batch64": round(pgdu_ms / n_measure, 2),
        "ms_per_image": round(el / (n_measure * batch_size) * 1000.0, 3),
        "fps": round((n_measure * batch_size) / el, 1), "raw_images_stored": 0, "queue_ram_mb": 29.33,
    }
    del eng_s, pgdu

    if not skip_siglip2:
        _reset_mem()
        base_before_sig = torch.cuda.memory_allocated(device) if str(device).startswith("cuda") else 0
        sig = SigLIP2Wrapper(siglip2_backbone, device=device)
        _, sig_sec = extract_siglip2_naflex_two_views(sig, ds.gallery[: (n_warmup + n_measure) * batch_size], batch_size=batch_size, show_progress=False)
        sig_ms = (sig_sec / (n_warmup + n_measure)) * 1000.0
        sig_vram = (torch.cuda.max_memory_allocated(device) - base_before_sig) / (1024 ** 2) if str(device).startswith("cuda") else 0.0
        comb_ms = methods["polar_reid_adaptive_self_vl"]["ms_per_batch64"] + sig_ms
        methods["polar_reid_adaptive_siglip2_naflex"] = {
            "trainable_params": int(sp), "trainable_mb": round(sp * 4 / (1024 ** 2), 3),
            "peak_vram_mb": methods["polar_reid_adaptive_self_vl"]["peak_vram_mb"],
            "siglip2_vram_mb": round(sig_vram, 1), "ms_per_batch64": round(comb_ms, 2),
            "siglip2_referee_ms_per_batch64": round(sig_ms, 2),
            "ms_per_image": round(comb_ms / batch_size, 3), "fps": round(batch_size / (comb_ms / 1000.0), 1),
            "raw_images_stored": 0, "queue_ram_mb": 31.33,
        }
        del sig
        _reset_mem()

    for k, v in methods.items():
        print(f"  [{k:34s}] params={v['trainable_params']:7d} | VRAM={v['peak_vram_mb']:6.1f}MB | {v['ms_per_image']:.2f}ms/img | {v['fps']:6.1f} FPS", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
        "backbone_total_params": int(total_params),
        "batch_size": batch_size,
        "n_queries": len(ds.query),
        "methods": methods,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Ablations, Edge Sensitivity, Robustness, Efficiency & Plug-and-Play Runner")
    parser.add_argument("--suite", type=str, default="all", help="all | comma-separated: ablations,edge,robustness,efficiency,plugandplay")
    parser.add_argument("--datasets", type=str, default="market1501,msmt17", help="Datasets for robustness & plugandplay (market1501 or market1501,msmt17)")
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--ckpt_msmt", type=str, default="auto:msmt17_clipreid")
    parser.add_argument("--ckpt_market", type=str, default="auto:market1501_clipreid")
    parser.add_argument("--clip_backbone", type=str, default=os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"))
    parser.add_argument("--siglip2_backbone", type=str, default=os.environ.get("SIGLIP2_BACKBONE", "google/siglip2-base-patch16-naflex"))
    parser.add_argument("--out_dir", type=str, default="results/raw_json")
    parser.add_argument("--skip_siglip2", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    suites = {"ablations", "edge", "robustness", "efficiency", "plugandplay"} if args.suite == "all" else {s.strip() for s in args.suite.split(",") if s.strip()}
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = str(device).startswith("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_msmt: Optional[str] = None

    def _get_ckpt_msmt() -> str:
        nonlocal ckpt_msmt
        if ckpt_msmt is None:
            ckpt_msmt = resolve_checkpoint(args.ckpt_msmt)
        return ckpt_msmt

    # 1. Efficiency (Table VII) — preserve sibling keys in shared tcsvt_efficiency_robustness.json
    eff_path = os.path.join(args.out_dir, "tcsvt_efficiency_robustness.json")
    eff_rob: Dict = _load_json(eff_path) if os.path.isfile(eff_path) else {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "efficiency" in suites and not (args.resume and "efficiency" in eff_rob):
        eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        eff_rob["efficiency"] = run_efficiency_benchmark(args.data_root, _get_ckpt_msmt(), args.clip_backbone, args.siglip2_backbone, skip_siglip2=args.skip_siglip2, device=device)
        _save_json(eff_path, eff_rob)

    # Load Market-1501 once if needed by ablations / edge / robustness / plugandplay
    need_market = bool(suites & {"ablations", "edge"}) or ("market1501" in ds_list and bool(suites & {"robustness", "plugandplay"}))
    if need_market:
        abl_path = os.path.join(args.out_dir, "planb_unified_ablations.json")
        pnp_path = os.path.join(args.out_dir, "pgdu_plugandplay_audit.json")
        abl_rep = _load_json(abl_path) if os.path.isfile(abl_path) else {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": "market1501", "stream": "stride_cam_seq",
            "ablations": {}, "sensitivity": {}, "edge_sensitivity": {},
        }
        abl_rep.setdefault("ablations", {})
        abl_rep.setdefault("sensitivity", {})
        abl_rep.setdefault("edge_sensitivity", {})
        if not args.resume:
            if "ablations" in suites:
                abl_rep["ablations"] = {}
                abl_rep["sensitivity"] = {}
            if "edge" in suites:
                abl_rep["edge_sensitivity"] = {}

        pnp_rep = _load_json(pnp_path) if os.path.isfile(pnp_path) else {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "experiments": {}}
        pnp_rep.setdefault("experiments", {})
        if not args.resume and "plugandplay" in suites and "market1501" in ds_list:
            for tag in ("market_stride_temp_pgdu", "market_stride_sar_pgdu"):
                pnp_rep["experiments"].pop(tag, None)

        if not args.resume and "robustness" in suites and "market1501" in ds_list:
            eff_rob.setdefault("reverse_camera_order", {})["market1501"] = {}
            eff_rob.pop("multiseed_iid_market", None)

        abl_keys = {
            "full_polar_adaptive", "wo_orps_pure_visual", "wo_recip_distill", "wo_abstention_nce",
            "wo_reservoir_pure_fifo", "wo_mnn_pos", "pgdu_stage1_only_gamma0",
        }
        sens_keys = {
            "anchor_fixed_015", "anchor_fixed_035", "anchor_fixed_060",
            "ns_iters_4", "ns_iters_8", "ema_beta_090", "ema_beta_095", "ema_beta_099",
        }
        edge_keys = {"batch_size_32", "batch_size_16", "queue_size_1024", "queue_size_512"}
        mk_rev_keys = {"source_only", "temp_stream", "praise_stream", "pure_visual", "ours_self_a035", "polar_adaptive_self"}
        mk_pnp_keys = {"market_stride_temp_pgdu", "market_stride_sar_pgdu"}

        has_market_work = (
            ("ablations" in suites and (not abl_keys.issubset(abl_rep["ablations"]) or not sens_keys.issubset(abl_rep["sensitivity"])))
            or ("edge" in suites and not edge_keys.issubset(abl_rep["edge_sensitivity"]))
            or ("robustness" in suites and "market1501" in ds_list and (
                not mk_rev_keys.issubset(eff_rob.get("reverse_camera_order", {}).get("market1501", {}))
                or "multiseed_iid_market" not in eff_rob
            ))
            or ("plugandplay" in suites and "market1501" in ds_list and not mk_pnp_keys.issubset(pnp_rep["experiments"]))
        )
    else:
        has_market_work = False

    if need_market and has_market_work:
        ds_m = load_reid_dataset("market1501", args.data_root)
        q_u8, q_pids, q_cams = preload_u8_tensor(ds_m.query, mode="resize_256x128")
        g_u8, g_pids, g_cams = preload_u8_tensor(ds_m.gallery, mode="resize_256x128")
        clip_m = CLIPReIDWrapper(_get_ckpt_msmt(), clip_hf_id=args.clip_backbone, device=device)
        basis_m = build_orps_basis(clip_m.encode_texts, clip_m.logit_scale, None, is_siglip=False)
        pbank_m = PRAISEAttributeBank(clip_m.encode_texts, device=device)
        clip_m.offload_text_encoder()
        model_m = AdaptableCLIPReID(clip_m, use_frozen_bn=True, device=device)
        model_m.configure("frozen")
        q_init = extract_adaptable_from_u8(model_m, q_u8, batch_size=256)
        ref_m = ORPSStreamingReferee(basis=basis_m, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
        q_alpha = ref_m.encode_semantic_state(q_init["vl"], q_init["part"])["alpha_simplex"].cpu()

        src_m = run_ours_stream(
            "source_only_lr0", model_m, ref_m, UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True),
            ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq",
            q_init["reid"], q_alpha, None, None, None, oracle_refresh_interval=25, device=device,
        )
        thr_raw = src_m["end_of_stream_exact"]["oracle"]["eer_thresh"]
        thr_z = src_m["protocol_A_causal"]["zcal"]["oracle"]["eer_thresh"]

        # 2. Ablations & Edge Sensitivity (Table V & Table S-VI)
        if suites & {"ablations", "edge"}:
            if "ablations" in suites:
                print("\n=== [SUITE: ABLATIONS] Unified DirectOneHopPGDU Table V (15 Core Runs: 7 Ablations + 8 Sensitivity; +4 Edge in edge suite) ===", flush=True)
                for tag, cfg, gam, nsi, beta in [
                    ("full_polar_adaptive", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 12, 0.97),
                    ("wo_orps_pure_visual", unified_adaptive_cfg(method="pure_visual_tta"), 0.0, 12, 0.97),
                    ("wo_recip_distill", unified_adaptive_cfg(method="ug_ssa_self", use_recip_distill=False), 0.5, 12, 0.97),
                    ("wo_abstention_nce", unified_adaptive_cfg(method="ug_ssa_self", use_abstention_nce=False), 0.5, 12, 0.97),
                    ("wo_reservoir_pure_fifo", unified_adaptive_cfg(method="ug_ssa_self", use_reservoir=False), 0.5, 12, 0.97),
                    ("wo_mnn_pos", unified_adaptive_cfg(method="ug_ssa_self", require_mnn_pos=False), 0.5, 12, 0.97),
                    ("pgdu_stage1_only_gamma0", unified_adaptive_cfg(method="ug_ssa_self"), 0.0, 12, 0.97),
                ]:
                    if tag not in abl_rep["ablations"]:
                        abl_rep["ablations"][tag] = _run_ablation_case(
                            tag, model_m, ref_m, cfg, ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams,
                            q_init["reid"], q_alpha, thr_raw, thr_z, pgdu_gamma=gam, pgdu_ns_iters=nsi, pgdu_ema_beta=beta, device=device,
                        )
                        _save_json(abl_path, abl_rep)

                for tag, cfg, gam, nsi, beta in [
                    ("anchor_fixed_015", unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.15, w_l2sp=0.3, lr=2.5e-4), 0.5, 12, 0.97),
                    ("anchor_fixed_035", unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.35, w_l2sp=0.8, lr=2.0e-4), 0.5, 12, 0.97),
                    ("anchor_fixed_060", unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.60, w_l2sp=1.5, lr=1.5e-4), 0.5, 12, 0.97),
                    ("ns_iters_4", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 4, 0.97),
                    ("ns_iters_8", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 8, 0.97),
                    ("ema_beta_090", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 12, 0.90),
                    ("ema_beta_095", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 12, 0.95),
                    ("ema_beta_099", unified_adaptive_cfg(method="ug_ssa_self"), 0.5, 12, 0.99),
                ]:
                    if tag not in abl_rep["sensitivity"]:
                        abl_rep["sensitivity"][tag] = _run_ablation_case(
                            tag, model_m, ref_m, cfg, ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams,
                            q_init["reid"], q_alpha, thr_raw, thr_z, pgdu_gamma=gam, pgdu_ns_iters=nsi, pgdu_ema_beta=beta, device=device,
                        )
                        _save_json(abl_path, abl_rep)

            if "edge" in suites:
                print("\n=== [SUITE: EDGE SENSITIVITY] Batch Size B & Queue Size Q (Table S-VI) ===", flush=True)
                for tag, bs, qs in [("batch_size_32", 32, 2048), ("batch_size_16", 16, 2048), ("queue_size_1024", 64, 1024), ("queue_size_512", 64, 512)]:
                    if tag not in abl_rep["edge_sensitivity"]:
                        abl_rep["edge_sensitivity"][tag] = _run_ablation_case(
                            tag, model_m, ref_m, unified_adaptive_cfg(method="ug_ssa_self", queue_size=qs),
                            ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams,
                            q_init["reid"], q_alpha, thr_raw, thr_z, batch_size=bs, device=device,
                        )
                        _save_json(abl_path, abl_rep)

        # 3. Robustness on Market-1501 (Reverse Cam Order + 3-Seed i.i.d.)
        if "robustness" in suites and "market1501" in ds_list:
            print("\n=== [SUITE: ROBUSTNESS] Market-1501 Reverse STRIDE & 3-Seed i.i.d. (Table VI) ===", flush=True)
            eff_rob.setdefault("reverse_camera_order", {})
            mk_rev = eff_rob["reverse_camera_order"].setdefault("market1501", {})
            if "source_only" not in mk_rev:
                mk_rev["source_only"] = run_ours_stream("market_rev_source_only", model_m, ref_m, UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device)
                eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _save_json(eff_path, eff_rob)
            for cname in ("temp_stream", "praise_stream"):
                if cname not in mk_rev:
                    mk_rev[cname] = run_competitor_stream(f"market_rev_{cname}", cname, model_m, pbank_m, ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], thr_raw, thr_z, oracle_refresh_interval=25, device=device)
                    eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    _save_json(eff_path, eff_rob)
            if "pure_visual" not in mk_rev:
                mk_rev["pure_visual"] = run_ours_stream("market_rev_pv", model_m, ref_m, unified_adaptive_cfg(method="pure_visual_tta", use_adaptive_anchor=False), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device)
                eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _save_json(eff_path, eff_rob)
            if "ours_self_a035" not in mk_rev:
                mk_rev["ours_self_a035"] = run_ours_stream("market_rev_fixed035", model_m, ref_m, unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.35, w_l2sp=0.80, lr=2.0e-4), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device)
                eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _save_json(eff_path, eff_rob)
            if "polar_adaptive_self" not in mk_rev:
                mk_rev["polar_adaptive_self"] = run_ours_stream("market_rev_adaptive", model_m, ref_m, unified_adaptive_cfg(method="ug_ssa_self"), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device)
                eff_rob["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _save_json(eff_path, eff_rob)

            if "multiseed_iid_market" not in eff_rob:
                seeds = [42, 123, 2026]
                ms_runs: Dict[str, List[Dict]] = {"pure_visual": [], "ours_self_a035": [], "polar_adaptive_self": []}
                for sd in seeds:
                    ms_runs["pure_visual"].append(run_ours_stream(f"market_iid_pv_s{sd}", model_m, ref_m, unified_adaptive_cfg(method="pure_visual_tta", use_adaptive_anchor=False, seed=sd), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "iid", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device))
                    ms_runs["ours_self_a035"].append(run_ours_stream(f"market_iid_fixed035_s{sd}", model_m, ref_m, unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.35, w_l2sp=0.80, lr=2.0e-4, seed=sd), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "iid", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device))
                    ms_runs["polar_adaptive_self"].append(run_ours_stream(f"market_iid_polar_s{sd}", model_m, ref_m, unified_adaptive_cfg(method="ug_ssa_self", seed=sd), ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "iid", q_init["reid"], q_alpha, None, thr_raw, thr_z, oracle_refresh_interval=25, device=device))
                summary_ms = {}
                for mk, rlist in ms_runs.items():
                    maps = [r["end_of_stream_exact"]["oracle"]["mAP"] for r in rlist]
                    r1s = [r["end_of_stream_exact"]["oracle"]["Rank-1"] for r in rlist]
                    paz = [r["protocol_A_causal"]["zcal"]["pgdu"]["mAP"] for r in rlist]
                    pb = [r["protocol_B_retroactive_pgdu"]["mAP"] for r in rlist]
                    drrs = [r["end_of_stream_exact"]["drr_pgdu_pct"] for r in rlist]
                    summary_ms[mk] = {
                        "seeds": seeds,
                        "eos_mAP": {"values": maps, "mean": round(float(np.mean(maps)), 2), "std": round(float(np.std(maps)), 2)},
                        "eos_R1": {"values": r1s, "mean": round(float(np.mean(r1s)), 2), "std": round(float(np.std(r1s)), 2)},
                        "protoA_zcal_mAP": {"values": paz, "mean": round(float(np.mean(paz)), 2), "std": round(float(np.std(paz)), 2)},
                        "protoB_mAP": {"values": pb, "mean": round(float(np.mean(pb)), 2), "std": round(float(np.std(pb)), 2)},
                        "eos_drr_pct": {"values": drrs, "mean": round(float(np.mean(drrs)), 2), "std": round(float(np.std(drrs)), 2)},
                    }
                eff_rob["multiseed_iid_market"] = {"summary": summary_ms, "raw_runs": ms_runs}
                _save_json(eff_path, eff_rob)

        # 4. Plug-and-Play on Market-1501 (Table S-VII)
        if "plugandplay" in suites and "market1501" in ds_list:
            print("\n=== [SUITE: PLUG-AND-PLAY] Module 3 on External Baselines — Market-1501 (Table S-VII) ===", flush=True)
            for tag, eng_n in [("market_stride_temp_pgdu", "temp_stream"), ("market_stride_sar_pgdu", "sar_stream")]:
                if tag not in pnp_rep["experiments"]:
                    pnp_rep["experiments"][tag] = _run_plugandplay_case(tag, eng_n, model_m, ds_m.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init["reid"], "stride_cam_seq", thr_raw, thr_z, device=device)
                    _save_json(pnp_path, pnp_rep)

        del ds_m, q_u8, g_u8, clip_m, model_m, ref_m, pbank_m
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    # Optional MSMT17 part for robustness & plugandplay
    if "msmt17" in ds_list and bool(suites & {"robustness", "plugandplay"}):
        pnp_path = os.path.join(args.out_dir, "pgdu_plugandplay_audit.json")
        pnp_rep = _load_json(pnp_path) if os.path.isfile(pnp_path) else {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "experiments": {}}
        pnp_rep.setdefault("experiments", {})
        if not args.resume:
            if "robustness" in suites:
                eff_rob.setdefault("reverse_camera_order", {})["msmt17"] = {}
            if "plugandplay" in suites:
                for tag in ("msmt17_stride_temp_pgdu", "msmt17_stride_sar_pgdu", "msmt17_iid_sar_pgdu"):
                    pnp_rep["experiments"].pop(tag, None)

        ms_rev_keys = {"source_only", "temp_stream", "praise_stream", "pure_visual", "ours_self_a035", "polar_adaptive_self"}
        ms_pnp_keys = {"msmt17_stride_temp_pgdu", "msmt17_stride_sar_pgdu", "msmt17_iid_sar_pgdu"}
        has_msmt_work = (
            ("robustness" in suites and not ms_rev_keys.issubset(eff_rob.get("reverse_camera_order", {}).get("msmt17", {})))
            or ("plugandplay" in suites and not ms_pnp_keys.issubset(pnp_rep["experiments"]))
        )
        if not has_msmt_work:
            print(f"\n=== FINISHED SUITES {sorted(suites)} -> {args.out_dir} (all MSMT17 entries cached) ===", flush=True)
            return

        ckpt_mkt = resolve_checkpoint(args.ckpt_market)
        ds_ms = load_reid_dataset("msmt17", args.data_root)
        q_u8, q_pids, q_cams = preload_u8_tensor(ds_ms.query, mode="resize_256x128")
        g_u8, g_pids, g_cams = preload_u8_tensor(ds_ms.gallery, mode="resize_256x128")
        clip_ms = CLIPReIDWrapper(ckpt_mkt, clip_hf_id=args.clip_backbone, device=device)
        basis_ms = build_orps_basis(clip_ms.encode_texts, clip_ms.logit_scale, None, is_siglip=False)
        pbank_ms = PRAISEAttributeBank(clip_ms.encode_texts, device=device)
        clip_ms.offload_text_encoder()
        model_ms = AdaptableCLIPReID(clip_ms, use_frozen_bn=True, device=device)
        model_ms.configure("frozen")
        q_init = extract_adaptable_from_u8(model_ms, q_u8, batch_size=256)
        ref_ms = ORPSStreamingReferee(basis=basis_ms, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
        q_alpha = ref_ms.encode_semantic_state(q_init["vl"], q_init["part"])["alpha_simplex"].cpu()

        # Dynamically obtain MSMT17 source EER thresholds (reuse audited JSON if present, else compute fresh)
        ms_pk_path = os.path.join(args.out_dir, "msmt17_competitor_pk.json")
        thr_raw_ms = thr_z_ms = None
        if os.path.isfile(ms_pk_path):
            ms_prev = _load_json(ms_pk_path).get("streaming_experiments", {}).get("source_only_lr0")
            if ms_prev:
                thr_raw_ms = ms_prev["end_of_stream_exact"]["oracle"]["eer_thresh"]
                thr_z_ms = ms_prev["protocol_A_causal"]["zcal"]["oracle"]["eer_thresh"]
        if thr_raw_ms is None or thr_z_ms is None:
            src_ms = run_ours_stream(
                "source_only_lr0", model_ms, ref_ms, UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True),
                ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq",
                q_init["reid"], q_alpha, None, None, None, oracle_refresh_interval=80, device=device,
            )
            thr_raw_ms = src_ms["end_of_stream_exact"]["oracle"]["eer_thresh"]
            thr_z_ms = src_ms["protocol_A_causal"]["zcal"]["oracle"]["eer_thresh"]

        if "robustness" in suites:
            print("\n=== [SUITE: ROBUSTNESS] MSMT17 Reverse Camera Order (Cam 14 -> 0, 1,284 Steps) ===", flush=True)
            ms_rev = eff_rob.setdefault("reverse_camera_order", {}).setdefault("msmt17", {})
            if "source_only" not in ms_rev:
                ms_rev["source_only"] = run_ours_stream("msmt_rev_source_only", model_ms, ref_ms, UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True), ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw_ms, thr_z_ms, oracle_refresh_interval=80, device=device)
                _save_json(eff_path, eff_rob)
            for cname in ("temp_stream", "praise_stream"):
                if cname not in ms_rev:
                    ms_rev[cname] = run_competitor_stream(f"msmt_rev_{cname}", cname, model_ms, pbank_ms, ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], thr_raw_ms, thr_z_ms, oracle_refresh_interval=80, device=device)
                    _save_json(eff_path, eff_rob)
            if "pure_visual" not in ms_rev:
                ms_rev["pure_visual"] = run_ours_stream("msmt_rev_pv", model_ms, ref_ms, unified_adaptive_cfg(method="pure_visual_tta", use_adaptive_anchor=False), ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw_ms, thr_z_ms, oracle_refresh_interval=80, device=device)
                _save_json(eff_path, eff_rob)
            if "ours_self_a035" not in ms_rev:
                ms_rev["ours_self_a035"] = run_ours_stream("msmt_rev_fixed035", model_ms, ref_ms, unified_adaptive_cfg(method="ug_ssa_self", use_adaptive_anchor=False, w_feat_anchor=0.35, w_l2sp=0.80, lr=2.0e-4), ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw_ms, thr_z_ms, oracle_refresh_interval=80, device=device)
                _save_json(eff_path, eff_rob)
            if "polar_adaptive_self" not in ms_rev:
                ms_rev["polar_adaptive_self"] = run_ours_stream("msmt_rev_adaptive", model_ms, ref_ms, unified_adaptive_cfg(method="ug_ssa_self"), ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq_rev", q_init["reid"], q_alpha, None, thr_raw_ms, thr_z_ms, oracle_refresh_interval=80, device=device)
                _save_json(eff_path, eff_rob)

        if "plugandplay" in suites:
            print("\n=== [SUITE: PLUG-AND-PLAY] Module 3 on External Baselines — MSMT17 (Table S-VII) ===", flush=True)
            for tag, eng_n, sm in [
                ("msmt17_stride_temp_pgdu", "temp_stream", "stride_cam_seq"),
                ("msmt17_stride_sar_pgdu", "sar_stream", "stride_cam_seq"),
                ("msmt17_iid_sar_pgdu", "sar_stream", "iid"),
            ]:
                if tag not in pnp_rep["experiments"]:
                    pnp_rep["experiments"][tag] = _run_plugandplay_case(tag, eng_n, model_ms, ds_ms.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init["reid"], sm, thr_raw_ms, thr_z_ms, device=device)
                    _save_json(pnp_path, pnp_rep)

    print(f"\n=== FINISHED SUITES {sorted(suites)} -> {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
