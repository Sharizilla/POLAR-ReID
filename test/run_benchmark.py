"""Unified One-Command Benchmark & Competitor Reproduction Runner.

Examples:
    # Reproduce ALL methods on MSMT17 -> Market-1501 (auto-downloads checkpoint from Hugging Face Hub):
    python test/run_benchmark.py --dataset market1501 --ckpt auto:msmt17_clipreid --method all --stream both

    # Reproduce a single selected method (e.g. Ours Self-VL or PRAISE-Stream or TEMP*-Stream):
    python test/run_benchmark.py --dataset msmt17 --ckpt auto:market1501_clipreid --method polar_adaptive_self --stream stride_cam_seq
    python test/run_benchmark.py --dataset cuhk03_detected --ckpt ./checkpoints/MSMT17_clipreid_ViT-B-16_60.pth --method praise_stream --stream stride_cam_seq
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, Optional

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
    run_praise_offline_episodic,
    run_temp_offline_queryside,
)
from core.datasets import build_stream_order, load_reid_dataset
from core.hub import resolve_checkpoint
from core.orps import ORPSStreamingReferee, build_orps_basis
from core.pg_du import DirectOneHopPGDU, PGDUUnifier, UnpairedMeanShiftUnifier
from core.streaming_eval import (
    causal_column_znorm,
    compute_drr,
    evaluate_from_sim_matrix,
    evaluate_per_camera_stage,
)
from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import UGSSAConfig, UGSSAEngine, compute_effective_rank
from core.utils import extract_adaptable_from_u8, extract_siglip2_naflex_two_views, make_progress, preload_u8_tensor
from core.vlm_wrappers import CLIPReIDWrapper, SigLIP2Wrapper


def _eval_sim_pair(sim_raw_cpu, sim_z_cpu, q_pids, q_cams, g_pids, g_cams, src_thr_raw, src_thr_z, device):
    res_raw = evaluate_from_sim_matrix(sim_raw_cpu, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    res_z = evaluate_from_sim_matrix(sim_z_cpu, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_z, device=device)
    return res_raw, res_z


@torch.no_grad()
def _eos_sim_cpu_fp16(Q_gpu: torch.Tensor, G_gpu: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    Nq, Ng = Q_gpu.shape[0], G_gpu.shape[0]
    out = torch.empty((Nq, Ng), dtype=torch.float16)
    Gt = G_gpu.t()
    for s in range(0, Nq, chunk):
        e = min(Nq, s + chunk)
        out[s:e] = (Q_gpu[s:e] @ Gt).to(torch.float16).cpu()
    return out


def run_competitor_stream(
    tag: str,
    engine_type: str,
    model: AdaptableCLIPReID,
    praise_bank: PRAISEAttributeBank,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    stream_mode: str,
    q_init_reid: torch.Tensor,
    src_thr_raw: Optional[float],
    src_thr_z: Optional[float],
    batch_size: int = 64,
    oracle_refresh_interval: int = 40,
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"\n[COMPETITOR STREAM] {tag} | engine={engine_type} | stream={stream_mode}", flush=True)
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    N_q, N_g = q_init_reid.shape[0], g_u8.shape[0]
    if engine_type == "temp_stream":
        engine = TEMPStreamingEngine(model, device=device)
    elif engine_type == "praise_stream":
        engine = PRAISEStreamingEngine(model, praise_bank, device=device)
    elif engine_type == "s2p_stream":
        engine = S2PStreamingEngine(model, seed=seed, device=device)
    elif engine_type == "cotta_stream":
        engine = CoTTAStreamingEngine(model, seed=seed, device=device)
    elif engine_type == "sar_stream":
        engine = SARStreamingEngine(model, device=device)
    else:
        raise ValueError(f"Unknown competitor engine: {engine_type}")

    Q_0 = q_init_reid.to(device).float()
    Q_oracle_cur = Q_0.clone()

    sim_nc_raw = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_or_z = torch.empty((N_q, N_g), dtype=torch.float16)

    step_idx = 0
    last_feats = []
    cursors = range(0, N_g, batch_size)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + batch_size)
        bt = orig_order_t[cursor:end_c]
        imgs_u8 = g_u8[bt]
        step_idx += 1
        _, z_curr = engine.adapt_step(imgs_u8)
        if len(last_feats) < 16:
            last_feats.append(z_curr.detach())
        else:
            last_feats[step_idx % 16] = z_curr.detach()

        with torch.no_grad():
            if step_idx % oracle_refresh_interval == 0:
                Q_oracle_cur = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
            s_nc = Q_0 @ z_curr.t()
            s_or = Q_oracle_cur @ z_curr.t()
            sim_nc_raw[:, cursor:end_c] = s_nc.to(torch.float16).cpu()
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(s_nc).to(torch.float16).cpu()
            sim_or_z[:, cursor:end_c] = causal_column_znorm(s_or).to(torch.float16).cpu()
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())}")
    pbar.close()

    g_pids_s = g_pids[orig_order_t]
    g_cams_s = g_cams[orig_order_t]
    pa_nc_raw, pa_nc_z = _eval_sim_pair(sim_nc_raw, sim_nc_z, q_pids, q_cams, g_pids_s, g_cams_s, src_thr_raw, src_thr_z, device)
    pa_or_z = evaluate_from_sim_matrix(sim_or_z, q_pids, q_cams, g_pids_s, g_cams_s, src_nqr_threshold=src_thr_z, device=device)
    del sim_nc_raw, sim_nc_z, sim_or_z
    gc.collect()

    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    sim_eos_ora = _eos_sim_cpu_fp16(q_eos, g_eos)
    eos_ora = evaluate_from_sim_matrix(sim_eos_ora, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    per_cam = evaluate_per_camera_stage(sim_eos_ora, q_pids, q_cams, g_pids, g_cams, device=device)
    cam0_res = per_cam.get("cam_0", {})
    del sim_eos_ora
    erank_end = round(compute_effective_rank(torch.cat(last_feats, dim=0)), 2)

    out = {
        "tag": tag,
        "engine_type": engine_type,
        "stream_mode": stream_mode,
        "elapsed_sec": round(time.time() - t0, 2),
        "erank_end": erank_end,
        "protocol_A_causal": {"no_comp_raw": pa_nc_raw, "no_comp_zcal": pa_nc_z, "oracle_zcal": pa_or_z},
        "end_of_stream_exact": {"oracle": eos_ora, "no_comp": eos_nc, "drift_gap_mAP": round(eos_ora["mAP"] - eos_nc["mAP"], 2)},
        "cam_0_eos": cam0_res,
    }
    print(
        f"  -> DONE ({out['elapsed_sec']}s, erank={erank_end}) | "
        f"EOS={eos_ora['mAP']:.2f}%/{eos_ora['Rank-1']:.2f}% (NoComp={eos_nc['mAP']:.2f}%, SC5={eos_ora['SC-FPR@5']:.2f}%, NQR={eos_ora['NQR-AUROC']:.2f}%) | "
        f"ProtoA(Raw/ZCal)={pa_nc_raw['mAP']:.2f}%/{pa_nc_z['mAP']:.2f}% | Cam0={cam0_res.get('mAP', 0):.2f}%",
        flush=True,
    )
    return out


def run_ours_stream(
    tag: str,
    model: AdaptableCLIPReID,
    referee: ORPSStreamingReferee,
    cfg: UGSSAConfig,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    stream_mode: str,
    q_init_reid: torch.Tensor,
    q_alpha_simplex: torch.Tensor,
    ext_gallery_cache: Optional[Dict[str, torch.Tensor]],
    src_thr_raw: Optional[float],
    src_thr_z: Optional[float],
    batch_size: int = 64,
    oracle_refresh_interval: int = 40,
    device: str = "cuda",
) -> Dict:
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    print(f"\n[OURS STREAM] {tag} | stream={stream_mode} | method={cfg.method} | anchor={cfg.w_feat_anchor} | lr={cfg.lr}", flush=True)
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=cfg.seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    N_q, N_g = q_init_reid.shape[0], g_u8.shape[0]
    D = q_init_reid.shape[1]
    K_attr = q_alpha_simplex.shape[1] if q_alpha_simplex is not None else 32
    is_pure_visual = (cfg.method == "pure_visual_tta")
    eff_referee = None if is_pure_visual else referee
    pgdu_gamma = 0.0 if is_pure_visual else 0.5

    engine = UGSSAEngine(model=model, referee=eff_referee, cfg=cfg, device=device)
    pgdu = DirectOneHopPGDU(
        feat_dim=D, num_attrs=K_attr, ema_beta=0.97, lambda_r=0.002, lambda_s=0.05,
        n0_shrink=0.15, gamma=pgdu_gamma, ns_iters=12, recompute_every=2 if N_g > 40000 else 1, device=device,
    )
    unpaired_u = UnpairedMeanShiftUnifier(feat_dim=D, momentum=0.1, device=device)

    Q_0 = q_init_reid.to(device).float()
    Q_alpha = None if (is_pure_visual or q_alpha_simplex is None) else q_alpha_simplex.to(device).float()
    Q_pgdu = Q_0.clone()
    Q_unp = Q_0.clone()
    Q_oracle_cur = Q_0.clone()

    sim_nc_raw = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_pg_raw = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_pg_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_or_raw = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_or_z = torch.empty((N_q, N_g), dtype=torch.float16)
    G_canon_s = torch.empty((N_g, D), dtype=torch.float32, device=device)

    pgdu_fit_ms, pgdu_q_ms, step_idx = 0.0, 0.0, 0
    cursors = range(0, N_g, batch_size)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + batch_size)
        batch_orig_t = orig_order_t[cursor:end_c]
        imgs_u8 = g_u8[batch_orig_t]
        step_idx += 1

        if ext_gallery_cache is not None and cfg.method == "ug_ssa_siglip2":
            ext_vl_v1 = ext_gallery_cache["vl_v1"][batch_orig_t].to(device, non_blocking=True)
            ext_p_v1 = ext_gallery_cache["part_v1"][batch_orig_t].to(device, non_blocking=True)
            ext_vl_v2 = ext_gallery_cache["vl_v2"][batch_orig_t].to(device, non_blocking=True)
            ext_p_v2 = ext_gallery_cache["part_v2"][batch_orig_t].to(device, non_blocking=True)
        else:
            ext_vl_v1 = ext_p_v1 = ext_vl_v2 = ext_p_v2 = None

        def _pgdu_hook(z_prev_b, z_curr_b, alpha_b, z0_b):
            nonlocal pgdu_fit_ms
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tp0 = time.time()
            pgdu.update(z0_b, z_curr_b, alpha_b)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            pgdu_fit_ms += (time.time() - tp0) * 1000.0
            return (pgdu.forward_linear, pgdu.inverse_linear)

        step_out = engine.adapt_step(
            imgs_u8=imgs_u8, ext_vl_v1=ext_vl_v1, ext_part_v1=ext_p_v1,
            ext_vl_v2=ext_vl_v2, ext_part_v2=ext_p_v2, on_paired_update=_pgdu_hook,
        )
        z_curr = step_out["z_curr"]

        with torch.no_grad():
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            tq0 = time.time()
            Q_pgdu = pgdu.forward_full(Q_0, Q_alpha)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            pgdu_q_ms += (time.time() - tq0) * 1000.0

            G_canon_s[cursor:end_c] = pgdu.inverse_linear(z_curr)
            Q_unp = unpaired_u.fit_step(z_curr)(Q_unp)

            if cfg.method != "source_only" and cfg.lr > 0.0 and (step_idx % oracle_refresh_interval == 0):
                Q_oracle_cur = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()

            s_nc, s_pg, s_or = Q_0 @ z_curr.t(), Q_pgdu @ z_curr.t(), Q_oracle_cur @ z_curr.t()
            sim_nc_raw[:, cursor:end_c] = s_nc.to(torch.float16).cpu()
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(s_nc).to(torch.float16).cpu()
            sim_pg_raw[:, cursor:end_c] = s_pg.to(torch.float16).cpu()
            sim_pg_z[:, cursor:end_c] = causal_column_znorm(s_pg).to(torch.float16).cpu()
            sim_or_raw[:, cursor:end_c] = s_or.to(torch.float16).cpu()
            sim_or_z[:, cursor:end_c] = causal_column_znorm(s_or).to(torch.float16).cpu()

        cur_cam = int(g_cams[batch_orig_t[0]].item())
        eff_anc = getattr(engine, "_eff_anc", cfg.w_feat_anchor)
        er_hist = engine.stats.get("erank_history", [])
        er_str = f" erank={er_hist[-1]['erank']:.1f}" if er_hist else ""
        pbar.set_postfix_str(f"cam=C{cur_cam} anc={eff_anc:.2f}{er_str}")
    pbar.close()

    g_pids_s, g_cams_s = g_pids[orig_order_t], g_cams[orig_order_t]
    pa_nc_raw, pa_nc_z = _eval_sim_pair(sim_nc_raw, sim_nc_z, q_pids, q_cams, g_pids_s, g_cams_s, src_thr_raw, src_thr_z, device)
    pa_pg_raw, pa_pg_z = _eval_sim_pair(sim_pg_raw, sim_pg_z, q_pids, q_cams, g_pids_s, g_cams_s, src_thr_raw, src_thr_z, device)
    pa_or_raw, pa_or_z = _eval_sim_pair(sim_or_raw, sim_or_z, q_pids, q_cams, g_pids_s, g_cams_s, src_thr_raw, src_thr_z, device)
    del sim_nc_raw, sim_nc_z, sim_pg_raw, sim_pg_z, sim_or_raw, sim_or_z
    gc.collect()

    G_retro_s = F.normalize(pgdu.forward_linear(G_canon_s), dim=-1)
    proto_b = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pgdu, G_retro_s), q_pids, q_cams, g_pids_s, g_cams_s, src_nqr_threshold=src_thr_raw, device=device)
    del G_retro_s, G_canon_s
    gc.collect()

    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    sim_eos_ora = _eos_sim_cpu_fp16(q_eos, g_eos)
    eos_ora = evaluate_from_sim_matrix(sim_eos_ora, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pgdu, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_unp = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_unp, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    q_fifo = Q_0.clone()
    q_fifo[-min(64, N_q) :] = q_eos[-min(64, N_q) :]
    eos_fifo = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_fifo, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)

    per_cam = evaluate_per_camera_stage(sim_eos_ora, q_pids, q_cams, g_pids, g_cams, device=device)
    cam0_res = per_cam.get("cam_0", {})
    del sim_eos_ora
    cos_nc = float((F.normalize(Q_0, dim=-1) * F.normalize(q_eos, dim=-1)).sum(dim=-1).mean().item())
    cos_pg = float((F.normalize(Q_pgdu, dim=-1) * F.normalize(q_eos, dim=-1)).sum(dim=-1).mean().item())

    er_hist = engine.stats.get("erank_history", [])
    if er_hist:
        last_item = er_hist[-1]
        er_last = round(float(last_item["erank"] if isinstance(last_item, dict) else last_item), 2)
    else:
        er_last = None

    rho_hist = engine.stats.get("rho_history") or []
    anc_hist = engine.stats.get("anc_history") or []
    eng_stats_out = {
        "steps": engine.stats["steps"],
        "burst_skips": engine.stats["burst_skips"],
        "avg_pos_per_step": round(engine.stats["total_pos_pairs"] / max(1, engine.stats["steps"]), 1),
        "avg_hard_neg_per_step": round(engine.stats["total_hard_neg_pairs"] / max(1, engine.stats["steps"]), 1),
        "erank_end": er_last,
    }
    if rho_hist:
        eng_stats_out["mean_rho_phi0"] = round(sum(rho_hist) / len(rho_hist), 4)
    if anc_hist:
        eng_stats_out["mean_eff_anc"] = round(sum(anc_hist) / len(anc_hist), 4)

    out = {
        "tag": tag,
        "stream_mode": stream_mode,
        "config": asdict(cfg),
        "elapsed_sec": round(time.time() - t0, 2),
        "pgdu_fit_ms_per_step": round(pgdu_fit_ms / max(1, step_idx), 3),
        "pgdu_applyQ_ms_per_step": round(pgdu_q_ms / max(1, step_idx), 3),
        "engine_stats": eng_stats_out,
        "protocol_A_causal": {
            "raw": {"no_comp": pa_nc_raw, "pgdu": pa_pg_raw, "oracle": pa_or_raw, "drr_pct": round(compute_drr(pa_pg_raw["mAP"], pa_nc_raw["mAP"], pa_or_raw["mAP"]), 2)},
            "zcal": {"no_comp": pa_nc_z, "pgdu": pa_pg_z, "oracle": pa_or_z, "drr_pct": round(compute_drr(pa_pg_z["mAP"], pa_nc_z["mAP"], pa_or_z["mAP"]), 2)},
        },
        "protocol_B_retroactive_pgdu": proto_b,
        "end_of_stream_exact": {
            "oracle": eos_ora,
            "no_comp": eos_nc,
            "pgdu": eos_pg,
            "unpaired_mean": eos_unp,
            "stride_fifo64": eos_fifo,
            "drift_gap_mAP": round(eos_ora["mAP"] - eos_nc["mAP"], 2),
            "drr_pgdu_pct": round(compute_drr(eos_pg["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
            "drr_unpaired_pct": round(compute_drr(eos_unp["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
            "drr_fifo64_pct": round(compute_drr(eos_fifo["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
            "cos_align_nocomp": round(cos_nc, 5),
            "cos_align_pgdu": round(cos_pg, 5),
        },
        "cam_0_eos": cam0_res,
    }
    print(
        f"  -> DONE ({out['elapsed_sec']}s, PGDU fit={out['pgdu_fit_ms_per_step']:.2f}ms + applyQ={out['pgdu_applyQ_ms_per_step']:.2f}ms/st, erank={out['engine_stats']['erank_end']}) | "
        f"EOS={eos_ora['mAP']:.2f}%/{eos_ora['Rank-1']:.2f}% (SC5={eos_ora['SC-FPR@5']:.2f}%, NQR={eos_ora['NQR-AUROC']:.2f}%) | "
        f"ProtoA_Z={pa_pg_z['mAP']:.2f}% (DRR={out['protocol_A_causal']['zcal']['drr_pct']:.1f}%) | "
        f"ProtoB={proto_b['mAP']:.2f}% | EOS_PGDU={eos_pg['mAP']:.2f}% (DRR={out['end_of_stream_exact']['drr_pgdu_pct']:.1f}%) | Cam0={cam0_res.get('mAP', 0):.2f}%",
        flush=True,
    )
    return out


def run_chained_stream(
    tag: str,
    model: AdaptableCLIPReID,
    referee: ORPSStreamingReferee,
    cfg: UGSSAConfig,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    stream_mode: str,
    q_init_reid: torch.Tensor,
    q_alpha_simplex: torch.Tensor,
    src_thr_raw: Optional[float],
    batch_size: int = 64,
    device: str = "cuda",
) -> Dict:
    """Chained incremental Umeyama Procrustes (R_T ... R_1) diagnostic (Table IV)."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    print(f"\n[CHAINED PG-DU STREAM] {tag} | stream={stream_mode} | lr={cfg.lr}", flush=True)
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=cfg.seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    N_g, D = g_u8.shape[0], q_init_reid.shape[1]
    K_attr = q_alpha_simplex.shape[1]
    engine = UGSSAEngine(model=model, referee=referee, cfg=cfg, device=device)
    chained = PGDUUnifier(feat_dim=D, num_attrs=K_attr, mode="umeyama_full", lambda_r=1.0, lambda_s=1.0, n0_shrink=5.0, gamma=0.7, device=device)

    Q_0 = q_init_reid.to(device).float()
    Q_alpha = q_alpha_simplex.to(device).float()
    Q_pgdu = Q_0.clone()
    G_retro_s = torch.empty((N_g, D), dtype=torch.float32, device=device)

    cursors = range(0, N_g, batch_size)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + batch_size)
        bt = orig_order_t[cursor:end_c]
        step_fns = {}

        def _hk(zp, zc, al):
            rot_u, full_u = chained.fit_step(zp, zc, al)
            step_fns["rot_u"], step_fns["full_u"] = rot_u, full_u
            return rot_u

        so = engine.adapt_step(imgs_u8=g_u8[bt], on_paired_update=_hk)
        z_curr = so["z_curr"]
        with torch.no_grad():
            Q_pgdu = step_fns["full_u"](Q_pgdu, Q_alpha)
            if cursor > 0:
                G_retro_s[:cursor] = step_fns["rot_u"](G_retro_s[:cursor])
            G_retro_s[cursor:end_c] = z_curr
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())}")
    pbar.close()

    g_pids_s, g_cams_s = g_pids[orig_order_t], g_cams[orig_order_t]
    proto_b = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pgdu, G_retro_s), q_pids, q_cams, g_pids_s, g_cams_s, src_nqr_threshold=src_thr_raw, device=device)
    del G_retro_s
    gc.collect()

    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    eos_ora = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_eos, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pgdu, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device)
    cos_pg = float((F.normalize(Q_pgdu, dim=-1) * F.normalize(q_eos, dim=-1)).sum(dim=-1).mean().item())

    out = {
        "tag": tag,
        "elapsed_sec": round(time.time() - t0, 2),
        "protocol_B_retroactive_pgdu": proto_b,
        "end_of_stream_exact": {
            "oracle": eos_ora,
            "no_comp": eos_nc,
            "pgdu": eos_pg,
            "drr_pgdu_pct": round(compute_drr(eos_pg["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
            "cos_align_pgdu": round(cos_pg, 5),
        },
    }
    print(
        f"  -> CHAINED DONE ({out['elapsed_sec']}s) | EOS_Ora={eos_ora['mAP']:.2f}% | "
        f"EOS_Chained={eos_pg['mAP']:.2f}% (DRR={out['end_of_stream_exact']['drr_pgdu_pct']:.1f}%, cos={cos_pg:.3f}) | ProtoB={proto_b['mAP']:.2f}%",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Unified Causal Streaming & Competitor Reproduction Runner")
    parser.add_argument("--dataset", type=str, required=True, choices=["market1501", "msmt17", "cuhk03_detected", "cuhk03_labeled", "personx"])
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--ckpt", type=str, required=True, help="Local .pth path, 'auto:msmt17_clipreid', or 'hf://<owner>/<repo>/<file>.pth'")
    parser.add_argument("--clip_backbone", type=str, default=os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"))
    parser.add_argument("--siglip2_backbone", type=str, default=os.environ.get("SIGLIP2_BACKBONE", "google/siglip2-base-patch16-naflex"))
    parser.add_argument(
        "--method", type=str, default="all",
        help="Comma-separated methods or 'all': source_only,offline,temp_stream,praise_stream,s2p_stream,cotta_stream,sar_stream,pure_visual,polar_adaptive_self,polar_adaptive_siglip2 (also accepts ablations pure_visual_adaptive,ours_self_a015,ours_self_a035; 'all' can be combined e.g. all,ours_self_a015,ours_self_a035)",
    )
    parser.add_argument("--stream", type=str, default="both", choices=["stride_cam_seq", "iid", "both"])
    parser.add_argument("--out", type=str, default="results/raw_json/benchmark_out.json")
    parser.add_argument("--skip_siglip2", action="store_true")
    parser.add_argument("--run_chained", action="store_true", help="Also run Chained incremental Procrustes diagnostic (Table IV)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = resolve_checkpoint(args.ckpt)
    default_methods = {"source_only", "offline", "temp_stream", "praise_stream", "s2p_stream", "cotta_stream", "sar_stream", "pure_visual", "polar_adaptive_self", "polar_adaptive_siglip2"}
    known_methods = default_methods | {"pure_visual_adaptive", "ours_self_adaptive", "ours_siglip2_adaptive", "ours_self_a015", "ours_self_a035", "ours_siglip2_a015"}
    raw_tokens = {m.strip() for m in args.method.split(",") if m.strip()}
    unknown_tokens = sorted(raw_tokens - known_methods - {"all"})
    if unknown_tokens:
        raise ValueError(f"Unknown --method value(s): {unknown_tokens}. Supported: {sorted(known_methods)}")
    selected = (default_methods | (raw_tokens - {"all"})) if "all" in raw_tokens else raw_tokens
    streams = ["stride_cam_seq", "iid"] if args.stream == "both" else [args.stream]
    if args.run_chained and "stride_cam_seq" not in streams:
        print("[INFO] --run_chained targets stride_cam_seq (Table IV); skipped because --stream excludes stride_cam_seq.", flush=True)

    print(f"=== UNIFIED BENCHMARK | target={args.dataset} | ckpt={os.path.basename(ckpt_path)} | methods={sorted(selected)} ===", flush=True)
    ds = load_reid_dataset(args.dataset, args.data_root)
    q_u8, q_pids, q_cams = preload_u8_tensor(ds.query, mode="resize_256x128")
    g_u8, g_pids, g_cams = preload_u8_tensor(ds.gallery, mode="resize_256x128")

    clip_base = CLIPReIDWrapper(ckpt_path, clip_hf_id=args.clip_backbone, device=device)
    self_basis = build_orps_basis(clip_base.encode_texts, clip_base.logit_scale, None, is_siglip=False)
    praise_bank = PRAISEAttributeBank(clip_base.encode_texts, device=device)
    clip_base.offload_text_encoder()

    adapt_model = AdaptableCLIPReID(clip_base, use_frozen_bn=True, device=device)
    adapt_model.configure("frozen")
    q_init = extract_adaptable_from_u8(adapt_model, q_u8, batch_size=256)

    self_referee = ORPSStreamingReferee(basis=self_basis, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
    q_alpha_self = self_referee.encode_semantic_state(q_init["vl"], q_init["part"])["alpha_simplex"].cpu()

    sig_referee = sig_g_cache = q_alpha_sig = None
    if not args.skip_siglip2 and ({"polar_adaptive_siglip2", "ours_siglip2_adaptive", "ours_siglip2_a015"} & selected):
        siglip2 = SigLIP2Wrapper(args.siglip2_backbone, device=device)
        sig_basis = build_orps_basis(siglip2.encode_texts, siglip2.logit_scale, siglip2.logit_bias, is_siglip=True)
        sig_referee = ORPSStreamingReferee(basis=sig_basis, orps_lambda=10.0, cal_temp=None, sigma_stab=0.12, top_r=12, use_part_level=True, device=device)
        sig_q_cache, _ = extract_siglip2_naflex_two_views(siglip2, ds.query, batch_size=128)
        sig_g_cache, _ = extract_siglip2_naflex_two_views(siglip2, ds.gallery, batch_size=128)
        q_alpha_sig = sig_referee.encode_semantic_state(sig_q_cache["vl_v1"], sig_q_cache["part_v1"])["alpha_simplex"].cpu()
        del siglip2, sig_q_cache
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "ckpt": os.path.basename(ckpt_path),
        "pgdu_version": "DirectOneHopPGDU_NewtonSchulz",
        "num_query": len(ds.query),
        "num_gallery": len(ds.gallery),
        "offline_reference": {},
        "streaming_experiments": {},
    }
    if args.resume and os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        report["offline_reference"] = prev.get("offline_reference", {})
        report["streaming_experiments"] = prev.get("streaming_experiments", {})

    def _save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    ora_int = 80 if len(ds.gallery) > 40000 else (25 if len(ds.gallery) > 10000 else 10)

    if "source_only_lr0" not in report["streaming_experiments"]:
        res_src = run_ours_stream(
            tag="source_only_lr0", model=adapt_model, referee=self_referee,
            cfg=UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True, seed=args.seed),
            gallery_samples=ds.gallery, q_u8=q_u8, q_pids=q_pids, q_cams=q_cams, g_u8=g_u8, g_pids=g_pids, g_cams=g_cams,
            stream_mode="stride_cam_seq", q_init_reid=q_init["reid"], q_alpha_simplex=q_alpha_self,
            ext_gallery_cache=None, src_thr_raw=None, src_thr_z=None, oracle_refresh_interval=ora_int, device=device,
        )
        report["streaming_experiments"]["source_only_lr0"] = res_src
        _save()
    else:
        res_src = report["streaming_experiments"]["source_only_lr0"]
    src_thr_raw = res_src["end_of_stream_exact"]["oracle"]["eer_thresh"]
    src_thr_z = res_src["protocol_A_causal"]["zcal"]["oracle"]["eer_thresh"]

    if "offline" in selected:
        if "praise_episodic" not in report["offline_reference"]:
            tp0 = time.time()
            po = run_praise_offline_episodic(adapt_model, praise_bank, q_u8, g_u8, batch_size=64, device=device)
            report["offline_reference"]["praise_episodic"] = {
                "elapsed_sec": round(time.time() - tp0, 2),
                "reid_1280": evaluate_from_sim_matrix(po["sim_reid_1280"], q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device),
                "vl_512_acs": evaluate_from_sim_matrix(po["sim_vl_acs"], q_pids, q_cams, g_pids, g_cams, device=device),
            }
            del po
            gc.collect()
            _save()
        if "temp_offline" not in report["offline_reference"]:
            tt0 = time.time()
            tsim = run_temp_offline_queryside(adapt_model, q_u8, g_u8, batch_size=32, device=device)
            report["offline_reference"]["temp_offline"] = {
                "elapsed_sec": round(time.time() - tt0, 2),
                "reid_1280": evaluate_from_sim_matrix(tsim, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=src_thr_raw, device=device),
            }
            del tsim
            gc.collect()
            _save()

    def _frozen(**kw):
        base = dict(
            method="ug_ssa_self", adapt_mode="lora_last6", lr=2.5e-4, w_view=0.4, w_pos=1.0,
            w_distill=2.0, w_hard_neg=0.6, w_l2sp=0.3, w_feat_anchor=0.15, max_pos_per_row=4,
            use_reservoir=True, use_full_ugssa=True, use_abstention_nce=True, use_recip_distill=True,
            require_mnn_pos=True, adaptive_thresholds=True, alpha_recip=0.45, eta_sem=0.14,
            use_adaptive_anchor=False, seed=args.seed,
        )
        base.update(kw)
        return UGSSAConfig(**base)

    for sm in streams:
        for comp_name in ("temp_stream", "praise_stream", "s2p_stream", "cotta_stream", "sar_stream"):
            if comp_name in selected and f"{sm}_{comp_name}" not in report["streaming_experiments"]:
                report["streaming_experiments"][f"{sm}_{comp_name}"] = run_competitor_stream(
                    f"{sm}_{comp_name}", comp_name, adapt_model, praise_bank, ds.gallery,
                    q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"],
                    src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, seed=args.seed, device=device,
                )
                _save()
        if "pure_visual" in selected and f"{sm}_pure_visual" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_pure_visual"] = run_ours_stream(
                f"{sm}_pure_visual", adapt_model, self_referee, _frozen(method="pure_visual_tta"),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_self,
                None, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if "pure_visual_adaptive" in selected and f"{sm}_pure_visual_adaptive" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_pure_visual_adaptive"] = run_ours_stream(
                f"{sm}_pure_visual_adaptive", adapt_model, self_referee,
                _frozen(method="pure_visual_tta", use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38, l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_self,
                None, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if ({"polar_adaptive_self", "ours_self_adaptive"} & selected) and f"{sm}_polar_adaptive_self" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_polar_adaptive_self"] = run_ours_stream(
                f"{sm}_polar_adaptive_self", adapt_model, self_referee,
                _frozen(method="ug_ssa_self", use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38, l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_self,
                None, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if ({"polar_adaptive_siglip2", "ours_siglip2_adaptive"} & selected) and sig_referee is not None and f"{sm}_polar_adaptive_siglip2" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_polar_adaptive_siglip2"] = run_ours_stream(
                f"{sm}_polar_adaptive_siglip2", adapt_model, sig_referee,
                _frozen(method="ug_ssa_siglip2", use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38, l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_sig,
                sig_g_cache, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if "ours_self_a015" in selected and f"{sm}_ours_self_a015" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_ours_self_a015"] = run_ours_stream(
                f"{sm}_ours_self_a015", adapt_model, self_referee, _frozen(method="ug_ssa_self"),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_self,
                None, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if "ours_self_a035" in selected and f"{sm}_ours_self_a035" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_ours_self_a035"] = run_ours_stream(
                f"{sm}_ours_self_a035", adapt_model, self_referee,
                _frozen(method="ug_ssa_self", w_feat_anchor=0.35, w_l2sp=0.8, lr=2.0e-4),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_self,
                None, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()
        if "ours_siglip2_a015" in selected and sig_referee is not None and f"{sm}_ours_siglip2_a015" not in report["streaming_experiments"]:
            report["streaming_experiments"][f"{sm}_ours_siglip2_a015"] = run_ours_stream(
                f"{sm}_ours_siglip2_a015", adapt_model, sig_referee, _frozen(method="ug_ssa_siglip2"),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, sm, q_init["reid"], q_alpha_sig,
                sig_g_cache, src_thr_raw, src_thr_z, oracle_refresh_interval=ora_int, device=device,
            )
            _save()

    if args.run_chained and "stride_cam_seq" in streams:
        if "source_only_lr0_chained" not in report["streaming_experiments"]:
            report["streaming_experiments"]["source_only_lr0_chained"] = run_chained_stream(
                "source_only_lr0_chained", adapt_model, self_referee,
                UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True, seed=args.seed),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq",
                q_init["reid"], q_alpha_self, src_thr_raw, device=device,
            )
            _save()
        if "stride_cam_seq_chained_pgdu_self" not in report["streaming_experiments"]:
            report["streaming_experiments"]["stride_cam_seq_chained_pgdu_self"] = run_chained_stream(
                "stride_cam_seq_chained_pgdu_self", adapt_model, self_referee,
                _frozen(method="ug_ssa_self", use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38, l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80),
                ds.gallery, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, "stride_cam_seq",
                q_init["reid"], q_alpha_self, src_thr_raw, device=device,
            )
            _save()

    report["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _save()
    print(f"\n=== FINISHED ({args.dataset}) in {report['total_elapsed_sec']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
