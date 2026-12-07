#!/usr/bin/env python3
"""Targeted supplemental robustness & fairness verification suite for POLAR-ReID.

Runs four lightweight, self-contained GPU checks without modifying any pre-archived JSON:
  1. Broad [rho_lo, rho_hi] cohesion-window sensitivity on Market-1501 STRIDE & MSMT17 i.i.d.
     (+ frozen-phi_0 cohesion readout on pure-visual 120-epoch ResNet-50-IBN-a).
  2. Queue-fairness control: TEMP*-Stream & SAR-Stream equipped with the same 50/50 FIFO +
     Vitter Reservoir queue (Q=2048) on Market-1501 STRIDE.
  3. Synthetic single-person burst-stream stress test verifying burst_skips > 0 activation
     and anti-collapse protection (burst_guard ON vs OFF).
  4. Paired same-stream Stage-1 (gamma=0) vs Stage-1+2 (gamma=0.5) query transport audit
     across Market-1501 (309 st), PersonX (482 st), and MSMT17 (1,284 st), eliminating
     run-to-run bf16 variance; plus dual-color-slot (upper_color & lower_color) rho_color check.

Output:
  results/raw_json/reviewer_defense_checks.json (or custom --out path).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.baselines import SARStreamingEngine, TEMPStreamingEngine
from core.datasets import build_stream_order, load_reid_dataset
from core.hub import resolve_checkpoint
from core.orps import (
    COLOR_SLOT_NAMES,
    ORPSStreamingReferee,
    build_orps_basis,
    build_projection_operator,
)
from core.pg_du import DirectOneHopPGDU
from core.streaming_eval import (
    causal_column_znorm,
    evaluate_from_sim_matrix,
    evaluate_per_camera_stage,
)
from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import UGSSAConfig, UGSSAEngine
from core.utils import extract_adaptable_from_u8, preload_u8_tensor
from core.vlm_wrappers import CLIPReIDWrapper
from test.run_benchmark import _eos_sim_cpu_fp16, _eval_sim_pair, run_ours_stream
from test.run_resnet50_pk import AdaptableResNet50, _extract_r50


class _ReservoirDualQueue:
    """Drop-in 50/50 FIFO + Vitter Reservoir queue matching _SimpleFIFOQueue's API."""

    def __init__(self, capacity: int = 2048, reid_dim: int = 1280, vl_dim: int = 512, seed: int = 42, device: str = "cuda"):
        self.capacity = int(capacity)
        self.fifo_cap = self.capacity // 2
        self.res_cap = self.capacity - self.fifo_cap
        self.device = device
        self.rng = random.Random(seed)
        self.fifo_r = torch.zeros((self.fifo_cap, reid_dim), dtype=torch.float32, device=device)
        self.fifo_v = torch.zeros((self.fifo_cap, vl_dim), dtype=torch.float32, device=device)
        self.fifo_ptr = 0
        self.fifo_size = 0
        self.res_r = torch.zeros((self.res_cap, reid_dim), dtype=torch.float32, device=device)
        self.res_v = torch.zeros((self.res_cap, vl_dim), dtype=torch.float32, device=device)
        self.res_size = 0
        self.total_seen = 0

    @torch.no_grad()
    def enqueue(self, z_reid: torch.Tensor, z_vl: torch.Tensor):
        r = z_reid.detach().float()
        v = z_vl.detach().float()
        B = r.shape[0]
        for i in range(B):
            self.fifo_r[self.fifo_ptr] = r[i]
            self.fifo_v[self.fifo_ptr] = v[i]
            self.fifo_ptr = (self.fifo_ptr + 1) % self.fifo_cap
            self.fifo_size = min(self.fifo_size + 1, self.fifo_cap)

            self.total_seen += 1
            if self.res_size < self.res_cap:
                self.res_r[self.res_size] = r[i]
                self.res_v[self.res_size] = v[i]
                self.res_size += 1
            else:
                j = self.rng.randint(0, self.total_seen - 1)
                if j < self.res_cap:
                    self.res_r[j] = r[i]
                    self.res_v[j] = v[i]

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        parts_r, parts_v = [], []
        if self.fifo_size > 0:
            parts_r.append(self.fifo_r[: self.fifo_size])
            parts_v.append(self.fifo_v[: self.fifo_size])
        if self.res_size > 0:
            parts_r.append(self.res_r[: self.res_size])
            parts_v.append(self.res_v[: self.res_size])
        if not parts_r:
            return self.fifo_r[:0], self.fifo_v[:0]
        return torch.cat(parts_r, dim=0), torch.cat(parts_v, dim=0)


def _unified_cfg(coh_lo: float = 0.32, coh_hi: float = 0.37, enable_burst_guard: bool = True, seed: int = 42) -> UGSSAConfig:
    return UGSSAConfig(
        method="ug_ssa_self",
        adapt_mode="lora_last6",
        lora_r=8,
        lora_alpha=16.0,
        lr=2.5e-4,
        w_view=0.4,
        w_pos=1.0,
        w_distill=2.0,
        w_hard_neg=0.6,
        w_l2sp=0.30,
        w_feat_anchor=0.15,
        max_pos_per_row=4,
        use_reservoir=True,
        use_full_ugssa=True,
        use_abstention_nce=True,
        use_recip_distill=True,
        require_mnn_pos=True,
        adaptive_thresholds=True,
        enable_burst_guard=enable_burst_guard,
        alpha_recip=0.45,
        eta_sem=0.14,
        use_adaptive_anchor=True,
        coh_rho_low=coh_lo,
        coh_rho_high=coh_hi,
        anc_max=0.38,
        l2sp_max=0.90,
        lr_min_ratio=0.80,
        coh_sense_every=4,
        coh_ema=0.80,
        seed=seed,
    )


def _extract_summary(res: Dict) -> Dict:
    eos = res["end_of_stream_exact"]
    pa = res["protocol_A_causal"]
    pb = res.get("protocol_B_retroactive_pgdu", {})
    ug = res.get("engine_stats", {})
    return {
        "eos_map": eos["oracle"]["mAP"],
        "eos_r1": eos["oracle"]["Rank-1"],
        "sc_fpr5": eos["oracle"]["SC-FPR@5"],
        "nqr_auroc": eos["oracle"]["NQR-AUROC"],
        "cam0_map": res.get("cam_0_eos", {}).get("mAP"),
        "pa_z_map": pa.get("zcal", {}).get("pgdu", {}).get("mAP"),
        "pb_map": pb.get("mAP"),
        "eos_pgdu_map": eos.get("pgdu", {}).get("mAP"),
        "eos_nocomp_map": eos.get("no_comp", {}).get("mAP"),
        "eos_drr": eos.get("drr_pgdu_pct"),
        "mean_rho0": ug.get("mean_rho_phi0"),
        "mean_lambda_anc": ug.get("mean_eff_anc"),
        "burst_skips": ug.get("burst_skips"),
        "elapsed_sec": res.get("elapsed_sec"),
    }


def run_competitor_with_reservoir(
    engine_type: str,
    model: AdaptableCLIPReID,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    q_init: torch.Tensor,
    stream_mode: str = "stride_cam_seq",
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _, orig_order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    if engine_type == "temp_reservoir":
        engine = TEMPStreamingEngine(model, device=device)
    elif engine_type == "sar_reservoir":
        engine = SARStreamingEngine(model, device=device)
    else:
        raise ValueError(engine_type)
    engine.queue = _ReservoirDualQueue(capacity=2048, reid_dim=1280, vl_dim=512, seed=seed, device=device)

    N_q, N_g = q_init.shape[0], g_u8.shape[0]
    Q_0 = q_init.to(device).float()
    sim_nc_raw = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)

    for cursor in range(0, N_g, 64):
        end_c = min(N_g, cursor + 64)
        bt = orig_order_t[cursor:end_c]
        _, z_curr = engine.adapt_step(g_u8[bt])
        with torch.no_grad():
            s_nc = Q_0 @ z_curr.t()
            sim_nc_raw[:, cursor:end_c] = s_nc.to(torch.float16).cpu()
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(s_nc).to(torch.float16).cpu()

    g_pids_s, g_cams_s = g_pids[orig_order_t], g_cams[orig_order_t]
    _, pa_nc_z = _eval_sim_pair(sim_nc_raw, sim_nc_z, q_pids, q_cams, g_pids_s, g_cams_s, None, None, device)
    del sim_nc_raw, sim_nc_z
    gc.collect()

    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    sim_eos = _eos_sim_cpu_fp16(q_eos, g_eos)
    eos_ora = evaluate_from_sim_matrix(sim_eos, q_pids, q_cams, g_pids, g_cams, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    cam0 = evaluate_per_camera_stage(sim_eos, q_pids, q_cams, g_pids, g_cams, device=device).get("cam_0", {})
    return {
        "engine_type": engine_type,
        "stream_mode": stream_mode,
        "eos_map": eos_ora["mAP"],
        "eos_r1": eos_ora["Rank-1"],
        "sc_fpr5": eos_ora["SC-FPR@5"],
        "nqr_auroc": eos_ora["NQR-AUROC"],
        "pa_z_map": pa_nc_z["mAP"],
        "eos_nocomp_map": eos_nc["mAP"],
        "cam0_map": cam0.get("mAP"),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_synthetic_burst_test(
    model: AdaptableCLIPReID,
    referee: ORPSStreamingReferee,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    q_init: torch.Tensor,
    q_alpha: torch.Tensor,
    enable_burst_guard: bool,
    n_burst_batches: int = 12,
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    """Inject 12 synthetic stationary-pedestrian burst batches (64 duplicated crops of 1 ID/cam) into Market STRIDE."""
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    _, orig_order = build_stream_order(gallery_samples, stream_mode="stride_cam_seq", seed=seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    # Pick 12 distinct valid pedestrian IDs (each repeated 64 times to simulate stalled/stationary burst batches)
    pid_to_indices: Dict[Tuple[int, int], List[int]] = {}
    for idx in orig_order:
        pid = int(g_pids[idx].item())
        cam = int(g_cams[idx].item())
        if pid > 0:
            pid_to_indices.setdefault((cam, pid), []).append(idx)
    multi_img_keys = [k for k, v in pid_to_indices.items() if len(v) >= 4]
    rng.shuffle(multi_img_keys)
    chosen_keys = multi_img_keys[:n_burst_batches]
    burst_batches = []
    for k in chosen_keys:
        pool = pid_to_indices[k]
        burst_idx = [pool[i % len(pool)] for i in range(64)]
        burst_batches.append(torch.tensor(burst_idx, dtype=torch.long))

    cfg = _unified_cfg(enable_burst_guard=enable_burst_guard, seed=seed)
    engine = UGSSAEngine(model=model, referee=referee, cfg=cfg, device=device)
    pgdu = DirectOneHopPGDU(
        feat_dim=q_init.shape[1], num_attrs=q_alpha.shape[1], ema_beta=0.97,
        lambda_r=0.002, lambda_s=0.05, n0_shrink=0.15, gamma=0.5, ns_iters=12, device=device,
    )

    N_g = g_u8.shape[0]
    n_normal_steps = (N_g + 63) // 64
    inject_every = max(1, n_normal_steps // (n_burst_batches + 1))
    burst_ptr = 0
    step_idx = 0

    def _run_batch(imgs_u8_b: torch.Tensor):
        def _hook(z_prev_b, z_curr_b, alpha_b, z0_b):
            pgdu.update(z0_b, z_curr_b, alpha_b)
            return (pgdu.forward_linear, pgdu.inverse_linear)
        engine.adapt_step(imgs_u8=imgs_u8_b, on_paired_update=_hook)

    for cursor in range(0, N_g, 64):
        end_c = min(N_g, cursor + 64)
        bt = orig_order_t[cursor:end_c]
        step_idx += 1
        _run_batch(g_u8[bt])
        if burst_ptr < n_burst_batches and step_idx % inject_every == 0:
            _run_batch(g_u8[burst_batches[burst_ptr]])
            burst_ptr += 1

    Q_0 = q_init.to(device).float()
    Q_alpha = q_alpha.to(device).float()
    Q_pgdu = pgdu.forward_full(Q_0, Q_alpha)
    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    eos_ora = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_eos, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_pgdu, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    cam0 = evaluate_per_camera_stage(_eos_sim_cpu_fp16(q_eos, g_eos), q_pids, q_cams, g_pids, g_cams, device=device).get("cam_0", {})
    return {
        "enable_burst_guard": enable_burst_guard,
        "injected_burst_batches": burst_ptr,
        "burst_skips": int(engine.stats["burst_skips"]),
        "eos_map": eos_ora["mAP"],
        "eos_r1": eos_ora["Rank-1"],
        "sc_fpr5": eos_ora["SC-FPR@5"],
        "eos_pgdu_map": eos_pg["mAP"],
        "eos_nocomp_map": eos_nc["mAP"],
        "cam0_map": cam0.get("mAP"),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_paired_stage1_vs_stage2(
    dataset_name: str,
    model: AdaptableCLIPReID,
    referee: ORPSStreamingReferee,
    gallery_samples,
    q_u8: torch.Tensor,
    q_pids: torch.Tensor,
    q_cams: torch.Tensor,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    g_cams: torch.Tensor,
    q_init: torch.Tensor,
    q_alpha: torch.Tensor,
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    """Exact same-stream paired evaluation of Stage 1 (gamma=0) vs Stage 1+2 (gamma=0.5)."""
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _, orig_order = build_stream_order(gallery_samples, stream_mode="stride_cam_seq", seed=seed)
    orig_order_t = torch.tensor(orig_order, dtype=torch.long)

    N_q, N_g = q_init.shape[0], g_u8.shape[0]
    cfg = _unified_cfg(seed=seed)
    engine = UGSSAEngine(model=model, referee=referee, cfg=cfg, device=device)
    pgdu = DirectOneHopPGDU(
        feat_dim=q_init.shape[1], num_attrs=q_alpha.shape[1], ema_beta=0.97,
        lambda_r=0.002, lambda_s=0.05, n0_shrink=0.15, gamma=0.5, ns_iters=12,
        recompute_every=2 if N_g > 40000 else 1, device=device,
    )

    Q_0 = q_init.to(device).float()
    Q_alpha = q_alpha.to(device).float()
    sim_s1_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_s2_z = torch.empty((N_q, N_g), dtype=torch.float16)

    for cursor in range(0, N_g, 64):
        end_c = min(N_g, cursor + 64)
        bt = orig_order_t[cursor:end_c]

        def _hook(z_prev_b, z_curr_b, alpha_b, z0_b):
            pgdu.update(z0_b, z_curr_b, alpha_b)
            return (pgdu.forward_linear, pgdu.inverse_linear)

        step_out = engine.adapt_step(imgs_u8=g_u8[bt], on_paired_update=_hook)
        z_curr = step_out["z_curr"]
        with torch.no_grad():
            q_s1 = pgdu.forward_linear(Q_0)
            q_s2 = pgdu.forward_full(Q_0, Q_alpha)
            sim_s1_z[:, cursor:end_c] = causal_column_znorm(q_s1 @ z_curr.t()).to(torch.float16).cpu()
            sim_s2_z[:, cursor:end_c] = causal_column_znorm(q_s2 @ z_curr.t()).to(torch.float16).cpu()

    g_pids_s, g_cams_s = g_pids[orig_order_t], g_cams[orig_order_t]
    pa_s1 = evaluate_from_sim_matrix(sim_s1_z, q_pids, q_cams, g_pids_s, g_cams_s, device=device)
    pa_s2 = evaluate_from_sim_matrix(sim_s2_z, q_pids, q_cams, g_pids_s, g_cams_s, device=device)
    del sim_s1_z, sim_s2_z
    gc.collect()

    q_eos = extract_adaptable_from_u8(model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(model, g_u8, batch_size=256)["reid"].to(device).float()
    q_s1_end = pgdu.forward_linear(Q_0)
    q_s2_end = pgdu.forward_full(Q_0, Q_alpha)

    eos_ora = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_eos, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_s1 = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_s1_end, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_s2 = evaluate_from_sim_matrix(_eos_sim_cpu_fp16(q_s2_end, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)

    denom = max(eos_ora["mAP"] - eos_nc["mAP"], 1e-6)
    cos_s1 = float((q_s1_end * q_eos).sum(dim=-1).mean().item())
    cos_s2 = float((q_s2_end * q_eos).sum(dim=-1).mean().item())
    return {
        "dataset": dataset_name,
        "steps": (N_g + 63) // 64,
        "eos_oracle_map": eos_ora["mAP"],
        "eos_nocomp_map": eos_nc["mAP"],
        "stage1_eos_pgdu": eos_s1["mAP"],
        "stage2_eos_pgdu": eos_s2["mAP"],
        "delta_eos_pgdu": round(eos_s2["mAP"] - eos_s1["mAP"], 2),
        "stage1_drr": round(100.0 * (eos_s1["mAP"] - eos_nc["mAP"]) / denom, 1),
        "stage2_drr": round(100.0 * (eos_s2["mAP"] - eos_nc["mAP"]) / denom, 1),
        "stage1_pa_z": pa_s1["mAP"],
        "stage2_pa_z": pa_s2["mAP"],
        "delta_pa_z": round(pa_s2["mAP"] - pa_s1["mAP"], 2),
        "stage1_cos": round(cos_s1, 4),
        "stage2_cos": round(cos_s2, 4),
        "delta_cos": round(cos_s2 - cos_s1, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def measure_r50_frozen_cohesion(data_root: str, device: str = "cuda") -> Dict:
    """Measure frozen-phi_0 Top-1 2nd-order reciprocal cohesion rho_0 on 120ep ResNet-50-IBN-a."""
    out = {}
    pairs = [
        ("msmt17_to_market_stride", "market1501", "auto:msmt17_resnet50_ibn_a", "stride_cam_seq"),
        ("market_to_msmt17_stride", "msmt17", "auto:market1501_resnet50_ibn_a", "stride_cam_seq"),
        ("market_to_msmt17_iid", "msmt17", "auto:market1501_resnet50_ibn_a", "iid"),
    ]
    for tag, ds_name, ckpt_spec, smode in pairs:
        ds = load_reid_dataset(ds_name, data_root)
        g_u8, _, _ = preload_u8_tensor(ds.gallery, mode="resize_256x128")
        model = AdaptableResNet50(resolve_checkpoint(ckpt_spec), arch="resnet50_ibn_a", device=device)
        model.configure("frozen")
        Z0 = _extract_r50(model, g_u8, batch_size=256).to(device).float()
        _, orig_order = build_stream_order(ds.gallery, stream_mode=smode, seed=42)
        ord_t = torch.tensor(orig_order, dtype=torch.long, device=device)
        Z0 = Z0[ord_t]

        # Exact Eq. (7) frozen-phi_0 FIFO ring cohesion sensing
        Q_cap = 2048
        ring = torch.zeros((Q_cap, Z0.shape[1]), dtype=torch.float16, device=device)
        ptr, sz = 0, 0
        ema_rho = None
        readings = []
        for step_i, cursor in enumerate(range(0, Z0.shape[0], 64), 1):
            zb = Z0[cursor : cursor + 64]
            B = zb.shape[0]
            if sz >= 128 and (step_i % 4 == 0):
                pool = torch.cat([zb, ring[:sz].float()], dim=0)
                M = pool.shape[0]
                sim = pool @ pool.t()
                sim.fill_diagonal_(-1e4)
                k = min(20, M - 1)
                topv, topi = torch.topk(sim, k=k, dim=1)
                W = torch.zeros((M, M), dtype=torch.float32, device=device)
                W.scatter_(1, topi, F.softmax(topv / 0.10, dim=1))
                Wn = F.normalize(W, dim=1)
                S_rec = Wn[:B] @ Wn.t()
                S_rec.fill_diagonal_(-1.0)
                rho = float(S_rec.max(dim=1).values.mean().item())
                ema_rho = rho if ema_rho is None else (0.80 * ema_rho + 0.20 * rho)
                readings.append(ema_rho)
            zb_fp16 = zb.to(torch.float16)
            if ptr + B <= Q_cap:
                ring[ptr : ptr + B] = zb_fp16
            else:
                first = Q_cap - ptr
                ring[ptr:] = zb_fp16[:first]
                ring[: B - first] = zb_fp16[first:]
            ptr = (ptr + B) % Q_cap
            sz = min(sz + B, Q_cap)
        out[tag] = {
            "mean_rho0": round(sum(readings) / max(len(readings), 1), 4),
            "min_rho0": round(min(readings), 4),
            "max_rho0": round(max(readings), 4),
            "n_samples": len(readings),
        }
        del model, Z0, g_u8, ring
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run supplemental sensitivity, fairness, burst-guard, and Stage-2 audits on GPU.")
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--clip_backbone", type=str, default=os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"))
    parser.add_argument("--out", type=str, default=os.path.join(REPO_ROOT, "results/raw_json/reviewer_defense_checks.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report: Dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cohesion_window_sensitivity": {"market1501_stride": {}, "msmt17_iid": {}},
        "resnet50_ibn_a_frozen_cohesion": {},
        "queue_fairness_reservoir": {},
        "synthetic_burst_stress": {},
        "paired_stage1_vs_stage2": {},
        "orps_dual_color_slot_retention": {},
    }

    def _save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # Load Market-1501 (Source: MSMT17 CLIP-ReID) matching test/run_benchmark.py 1:1
    print("\n=== Loading Market-1501 (Source: MSMT17 CLIP-ReID) ===", flush=True)
    ds_m = load_reid_dataset("market1501", args.data_root)
    q_m, q_pids_m, q_cams_m = preload_u8_tensor(ds_m.query, mode="resize_256x128")
    g_m, g_pids_m, g_cams_m = preload_u8_tensor(ds_m.gallery, mode="resize_256x128")
    ckpt_ms = resolve_checkpoint("auto:msmt17_clipreid")
    clip_m = CLIPReIDWrapper(ckpt_ms, clip_hf_id=args.clip_backbone, device=device)
    basis_self = build_orps_basis(clip_m.encode_texts, clip_m.logit_scale, None, is_siglip=False)
    clip_m.offload_text_encoder()
    referee_self = ORPSStreamingReferee(basis=basis_self, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)

    # Check 0: Verify ORPS rho_color == 1.000 on both protected color slots (upper_color & lower_color)
    W_soft, _ = build_projection_operator(basis_self, method="orps_soft", strength=10.0)
    for idx, sname in enumerate(basis_self.slot_names):
        if sname in COLOR_SLOT_NAMES:
            s, e = basis_self.slot_slices[idx]
            tc = basis_self.raw_attr_embeds[s:e]
            tc_w = tc @ W_soft.t()
            d0 = torch.cdist(tc, tc)
            dw = torch.cdist(tc_w, tc_w)
            m = ~torch.eye(tc.shape[0], dtype=torch.bool, device=tc.device)
            report["orps_dual_color_slot_retention"][f"self_vl_{sname}"] = round(float((dw[m].min() / (d0[m].min() + 1e-8)).item()), 6)
    _save()

    model_m = AdaptableCLIPReID(clip_m, use_frozen_bn=True, device=device)
    model_m.configure("frozen")
    q_m_ext = extract_adaptable_from_u8(model_m, q_m, batch_size=256)
    q_init_m = q_m_ext["reid"].cpu()
    q_alpha_m = referee_self.encode_semantic_state(q_m_ext["vl"], q_m_ext["part"])["alpha_simplex"].cpu()
    del q_m_ext

    # Check 1a: Broad [rho_lo, rho_hi] sweep on Market-1501 STRIDE
    windows = [(0.28, 0.38), (0.30, 0.40), (0.32, 0.42)]
    for lo, hi in windows:
        key = f"win_{lo:.2f}_{hi:.2f}"
        print(f"\n[Check 1a] Market STRIDE window [{lo:.2f}, {hi:.2f}]", flush=True)
        res = run_ours_stream(
            tag=f"market_{key}", model=model_m, referee=referee_self,
            cfg=_unified_cfg(lo, hi, seed=args.seed), gallery_samples=ds_m.gallery,
            q_u8=q_m, q_pids=q_pids_m, q_cams=q_cams_m, g_u8=g_m, g_pids=g_pids_m, g_cams=g_cams_m,
            stream_mode="stride_cam_seq", q_init_reid=q_init_m, q_alpha_simplex=q_alpha_m,
            ext_gallery_cache=None, src_thr_raw=None, src_thr_z=None, device=device,
        )
        report["cohesion_window_sensitivity"]["market1501_stride"][key] = _extract_summary(res)
        _save()

    # Check 2: Queue-fairness control (TEMP* + Reservoir & SAR + Reservoir on Market STRIDE)
    for eng_t in ("temp_reservoir", "sar_reservoir"):
        print(f"\n[Check 2] Queue-fairness Market STRIDE: {eng_t}", flush=True)
        report["queue_fairness_reservoir"][f"market_stride_{eng_t}"] = run_competitor_with_reservoir(
            eng_t, model_m, ds_m.gallery, q_m, q_pids_m, q_cams_m, g_m, g_pids_m, g_cams_m, q_init_m,
            stream_mode="stride_cam_seq", seed=args.seed, device=device,
        )
        _save()

    # Check 3: Synthetic burst stress test (guard ON vs OFF) on Market STRIDE
    for guard in (True, False):
        tag = "burst_guard_on" if guard else "burst_guard_off"
        print(f"\n[Check 3] Synthetic burst stress test: {tag}", flush=True)
        report["synthetic_burst_stress"][tag] = run_synthetic_burst_test(
            model_m, referee_self, ds_m.gallery, q_m, q_pids_m, q_cams_m, g_m, g_pids_m, g_cams_m,
            q_init_m, q_alpha_m, enable_burst_guard=guard, n_burst_batches=12, seed=args.seed, device=device,
        )
        _save()

    # Check 4a: Paired Stage 1 vs Stage 2 on Market-1501 STRIDE
    print("\n[Check 4a] Paired Stage 1 vs Stage 2 on Market-1501 STRIDE", flush=True)
    report["paired_stage1_vs_stage2"]["market1501_stride"] = run_paired_stage1_vs_stage2(
        "market1501", model_m, referee_self, ds_m.gallery, q_m, q_pids_m, q_cams_m, g_m, g_pids_m, g_cams_m,
        q_init_m, q_alpha_m, seed=args.seed, device=device,
    )
    _save()

    # Check 4b: Paired Stage 1 vs Stage 2 on PersonX STRIDE (shared MSMT17 source ckpt)
    print("\n[Check 4b] Paired Stage 1 vs Stage 2 on PersonX STRIDE", flush=True)
    ds_px = load_reid_dataset("personx", args.data_root)
    q_px, q_pids_px, q_cams_px = preload_u8_tensor(ds_px.query, mode="resize_256x128")
    g_px, g_pids_px, g_cams_px = preload_u8_tensor(ds_px.gallery, mode="resize_256x128")
    model_m.configure("frozen")
    q_px_ext = extract_adaptable_from_u8(model_m, q_px, batch_size=256)
    q_init_px = q_px_ext["reid"].cpu()
    q_alpha_px = referee_self.encode_semantic_state(q_px_ext["vl"], q_px_ext["part"])["alpha_simplex"].cpu()
    del q_px_ext
    report["paired_stage1_vs_stage2"]["personx_stride"] = run_paired_stage1_vs_stage2(
        "personx", model_m, referee_self, ds_px.gallery, q_px, q_pids_px, q_cams_px, g_px, g_pids_px, g_cams_px,
        q_init_px, q_alpha_px, seed=args.seed, device=device,
    )
    _save()
    del model_m, clip_m, q_m, g_m, q_px, g_px
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Load MSMT17 (Market source ckpt)
    print("\n=== Loading MSMT17 (Source: Market-1501 CLIP-ReID) ===", flush=True)
    ds_ms = load_reid_dataset("msmt17", args.data_root)
    q_ms, q_pids_ms, q_cams_ms = preload_u8_tensor(ds_ms.query, mode="resize_256x128")
    g_ms, g_pids_ms, g_cams_ms = preload_u8_tensor(ds_ms.gallery, mode="resize_256x128")
    ckpt_mk = resolve_checkpoint("auto:market1501_clipreid")
    clip_ms = CLIPReIDWrapper(ckpt_mk, clip_hf_id=args.clip_backbone, device=device)
    basis_ms = build_orps_basis(clip_ms.encode_texts, clip_ms.logit_scale, None, is_siglip=False)
    clip_ms.offload_text_encoder()
    referee_ms = ORPSStreamingReferee(basis=basis_ms, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
    model_ms = AdaptableCLIPReID(clip_ms, use_frozen_bn=True, device=device)
    model_ms.configure("frozen")
    q_ms_ext = extract_adaptable_from_u8(model_ms, q_ms, batch_size=256)
    q_init_ms = q_ms_ext["reid"].cpu()
    q_alpha_ms = referee_ms.encode_semantic_state(q_ms_ext["vl"], q_ms_ext["part"])["alpha_simplex"].cpu()
    del q_ms_ext

    # Check 1b: Broad [rho_lo, rho_hi] sweep on MSMT17 i.i.d.
    for lo, hi in windows:
        key = f"win_{lo:.2f}_{hi:.2f}"
        print(f"\n[Check 1b] MSMT17 i.i.d. window [{lo:.2f}, {hi:.2f}]", flush=True)
        res = run_ours_stream(
            tag=f"msmt17_iid_{key}", model=model_ms, referee=referee_ms,
            cfg=_unified_cfg(lo, hi, seed=args.seed), gallery_samples=ds_ms.gallery,
            q_u8=q_ms, q_pids=q_pids_ms, q_cams=q_cams_ms, g_u8=g_ms, g_pids=g_pids_ms, g_cams=g_cams_ms,
            stream_mode="iid", q_init_reid=q_init_ms, q_alpha_simplex=q_alpha_ms,
            ext_gallery_cache=None, src_thr_raw=None, src_thr_z=None, oracle_refresh_interval=100, device=device,
        )
        report["cohesion_window_sensitivity"]["msmt17_iid"][key] = _extract_summary(res)
        _save()

    # Check 4c: Paired Stage 1 vs Stage 2 on MSMT17 STRIDE (1,284 steps)
    print("\n[Check 4c] Paired Stage 1 vs Stage 2 on MSMT17 STRIDE (1,284 steps)", flush=True)
    report["paired_stage1_vs_stage2"]["msmt17_stride"] = run_paired_stage1_vs_stage2(
        "msmt17", model_ms, referee_ms, ds_ms.gallery, q_ms, q_pids_ms, q_cams_ms, g_ms, g_pids_ms, g_cams_ms,
        q_init_ms, q_alpha_ms, seed=args.seed, device=device,
    )
    _save()
    del model_ms, clip_ms, q_ms, g_ms, referee_self, referee_ms
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Check 1c: Frozen-phi_0 cohesion readout on pure-visual ResNet-50-IBN-a
    print("\n[Check 1c] ResNet-50-IBN-a frozen-phi_0 cohesion readout", flush=True)
    report["resnet50_ibn_a_frozen_cohesion"] = measure_r50_frozen_cohesion(args.data_root, device=device)
    report["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _save()
    print(f"\n=== Supplemental audit checks complete ({report['total_elapsed_sec']}s) -> {args.out} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
