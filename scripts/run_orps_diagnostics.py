"""Standalone Zero-Shot ORPS & Stream-Density Diagnostic Suite for POLAR-ReID.

Reproduces the mechanistic diagnostics reported in Sec. III-C, Sec. III-D, Sec. IV-C & Supplement Sec. S-VI-A:
  1. Color-Margin Retention Audit (rho_color): verifies ORPS symmetric soft whitening
     preserves rho_color == 1.000 across both CLIP-ReID and SigLIP 2-NaFlex vs. naive rank-5 SVD
     color erosion (0.866 on SigLIP 2-NaFlex; 0.992 on CLIP-ReID).
  2. Zero-Shot Top-10% High-Semantic-Conflict FP Purity (Supplement Sec. S-VI-A): evaluates
     calibrated raw-space no-null slot JS divergence (79.33% Self-VL, 82.94% SigLIP 2-NaFlex 3-strip)
     and thin-QR orthogonal subspace separation (W_raw vs. W_orps) on visual Top-10 neighbors.
  3. Online Pure-FIFO Stream Top-24 TP Density, Hard-Negative FP Purity & Frozen-phi_0 Cohesion
     (Sec. III-D Eq. (7) & Sec. IV-C): runs the exact pure-FIFO Q=2048 candidate pool + softmax
     2nd-order reciprocal cohesion rho_0(t) (temperature 0.10, EMA 0.80) and Top-12% ORPS hard-negative
     FP purity along STRIDE vs. shuffled i.i.d. streams.

Usage:
    python scripts/run_orps_diagnostics.py --dataset msmt17 --ckpt auto:market1501_clipreid --data_root ./data
    python scripts/run_orps_diagnostics.py --dataset personx --ckpt auto:msmt17_clipreid --data_root ./data --skip_siglip2
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.datasets import build_eval_loader, build_stream_order, load_reid_dataset
from core.gpu_metrics import compute_pair_discriminability, extract_visual_top_k_pairs
from core.hub import resolve_checkpoint
from core.orps import (
    ORPSBasis,
    ORPSStreamingReferee,
    build_orps_basis,
    build_projection_operator,
    compute_slot_distributions,
    pairwise_js_distance,
    pairwise_praise_qr_distance,
)
from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import ImageFreeFeatureQueue, gpu_reid_weak_aug
from core.utils import preload_u8_tensor
from core.vlm_wrappers import CLIPReIDWrapper, SigLIP2Wrapper


def _top_fp_purity(sem_dist: np.ndarray, is_tp: np.ndarray, frac: float = 0.10) -> float:
    valid = np.isfinite(sem_dist)
    d = sem_dist[valid]
    tp = is_tp[valid].astype(bool)
    if d.size == 0:
        return 0.0
    thr = float(np.quantile(d, 1.0 - frac))
    mask = d >= thr
    return float((~tp[mask]).mean()) if mask.any() else 0.0


def run_color_retention_audit(basis: ORPSBasis) -> Dict[str, float]:
    """Compare color pairwise-margin retention rho_color across projection operators."""
    out: Dict[str, float] = {}
    for label, method, strength in [
        ("raw_identity", "raw", 0.0),
        ("naive_svd_r5", "naive_svd", 5.0),
        ("diff_svd_r5", "diff_svd", 5.0),
        ("orps_soft_lam10", "orps_soft", 10.0),
    ]:
        _, rho = build_projection_operator(basis, method=method, strength=strength)
        out[label] = round(float(rho), 6)
    return out


@torch.no_grad()
def run_zeroshot_referee_audit(
    q_vl: torch.Tensor,
    g_vl: torch.Tensor,
    q_idx: torch.Tensor,
    g_idx: torch.Tensor,
    is_tp_np: np.ndarray,
    is_sc_np: np.ndarray,
    basis: ORPSBasis,
    q_part: torch.Tensor | None = None,
    g_part: torch.Tensor | None = None,
    device: str = "cuda",
) -> Dict:
    """Exact zero-shot referee audit matching Supplement Sec. S-VI-A (raw no-null plain JS + QR raw vs. ORPS-10)."""
    W_raw, _ = build_projection_operator(basis, method="raw", strength=0.0)
    W_orps, rho_color = build_projection_operator(basis, method="orps_soft", strength=10.0)
    cal_temp = None if basis.is_siglip else 35.0

    qp, _, _ = compute_slot_distributions(
        q_vl, basis, W_raw, part_feats=q_part, cal_temp=cal_temp, use_null_class=False,
    )
    gp, _, _ = compute_slot_distributions(
        g_vl, basis, W_raw, part_feats=g_part, cal_temp=cal_temp, use_null_class=False,
    )
    d_js = pairwise_js_distance(qp, gp, q_idx, g_idx, uncertainty_weighted=False)
    d_qr_raw = pairwise_praise_qr_distance(q_vl, g_vl, basis, W_raw, q_idx, g_idx, top_r=12, device=device)
    d_qr_orps = pairwise_praise_qr_distance(q_vl, g_vl, basis, W_orps, q_idx, g_idx, top_r=12, device=device)

    js_key = "part_noNull_plain" if (q_part is not None and g_part is not None) else "raw_noNull_plain"

    def _pack(dist: np.ndarray) -> Dict[str, float]:
        disc = compute_pair_discriminability(dist, is_tp_np, is_sc_np)
        return {
            "AUROC_all": round(float(disc["AUROC_all"]), 4),
            "AUROC_hard_ccTP_vs_scFP": round(float(disc["AUROC_hard_ccTP_vs_scFP"]), 4),
            "rho_scFP_over_ccTP": round(float(disc["rho_scFP_over_ccTP"]), 4) if np.isfinite(disc["rho_scFP_over_ccTP"]) else 0.0,
            "top10pct_FP_purity": round(_top_fp_purity(dist, is_tp_np, frac=0.10), 4),
            "top10pct_FP_purity_pct": round(_top_fp_purity(dist, is_tp_np, frac=0.10) * 100.0, 2),
        }

    return {
        "rho_color": round(float(rho_color), 6),
        js_key: _pack(d_js),
        "praise_qr_raw": _pack(d_qr_raw),
        "praise_qr_orps10": _pack(d_qr_orps),
    }


@torch.no_grad()
def compute_frozen_phi0_cohesion_rho0(z0_batch: torch.Tensor, z0_ring: torch.Tensor, k_g: int = 20) -> float:
    """Exact Eq. (7) / core/ug_ssa.py frozen-phi_0 Top-1 2nd-order reciprocal cohesion rho_0(t)."""
    B = z0_batch.shape[0]
    pool0 = torch.cat([z0_batch, z0_ring], dim=0)  # [B + Q_cur, D]
    M0 = pool0.shape[0]
    k_eff = min(k_g, M0 - 1)
    if k_eff < 1:
        return 0.0
    P0 = pool0 @ pool0.t()
    P0.fill_diagonal_(-1e9)
    tv0, ti0 = torch.topk(P0, k=k_eff, dim=1)
    W0 = torch.zeros((M0, M0), dtype=torch.float32, device=pool0.device)
    W0.scatter_(1, ti0, F.softmax(tv0 / 0.10, dim=1))
    W0n = F.normalize(W0, dim=-1)
    S_rec0 = W0n[:B] @ W0n.t()
    top1_idx = ti0[:B, 0]
    return float(S_rec0[torch.arange(B, device=pool0.device), top1_idx].mean().item())


@torch.no_grad()
def run_stream_density_and_purity_diagnostic(
    dataset_name: str,
    model: AdaptableCLIPReID,
    referee: ORPSStreamingReferee,
    g_u8: torch.Tensor,
    g_pids: torch.Tensor,
    gallery_samples,
    stream_mode: str,
    queue_size: int = 2048,
    batch_size: int = 64,
    max_steps: int = 80,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, float]:
    """Exact pure-FIFO Q=2048 stream diagnostic matching core/ug_ssa.py Eq. (7) and Sec. III-D / IV-C.

    Measures:
      - mean_top24_tp_density_pct: Top-24 candidate true-positive density in [z0; Q_fifo]
      - hneg_fp_purity_pct: online Top-12% ORPS hard-negative false-positive purity (e.g., MS->PX 99.58%)
      - mean_rho0_cohesion: exact Eq. (7) frozen-phi_0 2nd-order reciprocal cohesion (EMA 0.80, every 4 steps)
    """
    _, order = build_stream_order(gallery_samples, stream_mode=stream_mode, seed=seed)
    ord_t = torch.tensor(order, dtype=torch.long)
    limit = len(ord_t) if max_steps <= 0 else min(len(ord_t), max_steps * batch_size)

    # Market-1501 uses pid == 0 for 2,793 unrelated distractor crops; MSMT17/CUHK03/PersonX real IDs start at 0
    min_valid_pid = 1 if dataset_name == "market1501" else 0
    reid_dim = int(getattr(model, "reid_dim", 1280))
    vl_dim = int(referee.basis.raw_attr_embeds.shape[1])

    q_fifo = ImageFreeFeatureQueue(
        capacity=queue_size, reid_dim=reid_dim, vl_dim=vl_dim,
        num_attrs=32, num_slots=8, use_reservoir=False, seed=seed, device=device,
    )
    q_pids = torch.full((queue_size,), -999, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)

    cand_tp_rates, hneg_fp_purities, rho0_ema_vals = [], [], []
    rho0_ema = None
    step = 0

    for cursor in range(0, limit, batch_size):
        bt = ord_t[cursor : min(limit, cursor + batch_size)]
        B = int(bt.numel())
        if B < 2:
            break
        step += 1
        imgs = g_u8[bt]
        pb = g_pids[bt].to(device)

        x1 = model.normalize_u8(imgs)
        r0, vl0, p0 = model.forward_source_frozen(x1)
        z0 = F.normalize(r0, dim=-1)
        x2 = (gpu_reid_weak_aug(imgs.to(device), gen=gen) - model.mean) / model.std
        _, vl2, p2 = model.forward_source_frozen(x2)
        sem = referee.encode_semantic_state(vl0, p0, vl2, p2)

        if q_fifo.size >= 256 and (step % 4 == 0 or rho0_ema is None):
            qr_only, _, _, _, _ = q_fifo.get_active()
            rho_cur = compute_frozen_phi0_cohesion_rho0(z0, qr_only, k_g=20)
            rho0_ema = rho_cur if rho0_ema is None else (0.80 * rho0_ema + 0.20 * rho_cur)
            rho0_ema_vals.append(rho0_ema)

        if q_fifo.size >= 512:
            qr, qv, qp, qs, _ = q_fifo.get_active()
            n_q = q_fifo.size
            pool_r = torch.cat([z0, qr], dim=0)
            pool_v = torch.cat([sem["vl_feat_w"], qv], dim=0)
            pool_p = torch.cat([sem["slot_probs"], qp], dim=0)
            pool_s = torch.cat([sem["slot_stab"], qs], dim=0)
            pool_pid = torch.cat([pb, q_pids[:n_q]], dim=0)
            M = pool_r.shape[0]

            S = z0 @ pool_r.t()
            self_m = torch.zeros((B, M), dtype=torch.bool, device=device)
            self_m[torch.arange(B, device=device), torch.arange(B, device=device)] = True
            off = S[~self_m]
            mu_p, sd_p = float(off.mean().item()), float(off.std().item()) + 1e-6
            S_det = S.masked_fill(self_m, -1e9)
            cand_sim, cand_idx = torch.topk(S_det, k=min(24, M - 1), dim=1)

            sem_o = referee.compute_candidate_conflict(
                sem["slot_probs"], sem["slot_stab"], sem["vl_feat_w"],
                pool_p, pool_s, pool_v, cand_idx,
            )
            sem_d, jrel = sem_o["sem_dist"], sem_o["joint_rel"]
            hard_thr = mu_p + 0.9 * sd_p
            valid_vis = cand_sim > hard_thr
            vs = sem_d[valid_vis] if int(valid_vis.sum().item()) >= 16 else sem_d.reshape(-1)
            q_high = torch.quantile(vs, 0.88)
            hneg = (cand_sim > hard_thr) & (sem_d >= q_high) & (jrel >= 0.42)

            q_p = pb.unsqueeze(1).expand_as(cand_idx)
            c_p = pool_pid[cand_idx]
            valid_gt = (q_p >= min_valid_pid) & (c_p >= min_valid_pid)
            is_tp = (q_p == c_p) & valid_gt
            is_fp = (q_p != c_p) & valid_gt

            if valid_gt.any():
                cand_tp_rates.append(float(is_tp[valid_gt].float().mean().item()))
            if (hneg & valid_gt).any():
                hneg_fp_purities.append(float(is_fp[hneg & valid_gt].float().mean().item()))

        idx = (torch.arange(B, device=device) + q_fifo.fifo_ptr) % queue_size
        q_pids[idx] = pb
        q_fifo.enqueue(z0, sem["vl_feat_w"], sem["slot_probs"], sem["slot_stab"], step)

    return {
        "stream_mode": stream_mode,
        "steps": step,
        "mean_top24_tp_density_pct": round(float(np.mean(cand_tp_rates) * 100.0), 2) if cand_tp_rates else 0.0,
        "hneg_fp_purity_pct": round(float(np.mean(hneg_fp_purities) * 100.0), 2) if hneg_fp_purities else 0.0,
        "mean_rho0_cohesion": round(float(np.mean(rho0_ema_vals)), 4) if rho0_ema_vals else 0.0,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Standalone Zero-Shot ORPS & Stream-Density Diagnostics")
    parser.add_argument("--dataset", type=str, default="msmt17", choices=["market1501", "msmt17", "cuhk03_detected", "cuhk03_labeled", "personx"])
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--ckpt", type=str, default="auto:market1501_clipreid", help="Source CLIP-ReID checkpoint path or auto:<preset>")
    parser.add_argument("--clip_backbone", type=str, default=os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"))
    parser.add_argument("--siglip2_backbone", type=str, default=os.environ.get("SIGLIP2_BACKBONE", "google/siglip2-base-patch16-naflex"))
    parser.add_argument("--skip_siglip2", action="store_true", help="Skip decoupled SigLIP 2-NaFlex color & 3-strip FP purity audit")
    parser.add_argument("--max_stream_steps", type=int, default=80, help="Steps for stream TP-density/hard-neg audit (80 matches paper; 0 = full stream)")
    parser.add_argument("--out", type=str, default="results/orps_diagnostics_out.json")
    parser.add_argument("--resume", action="store_true", help="Skip execution if --out already exists")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.resume and os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if args.skip_siglip2 or prev.get("siglip2_naflex_audit") is not None:
            print(f"[RESUME] ORPS diagnostics already present -> {args.out}", flush=True)
            return

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_cuda = str(device).startswith("cuda")
    ckpt_path = resolve_checkpoint(args.ckpt)

    print(f"=== ORPS ZERO-SHOT & STREAM DIAGNOSTICS | dataset={args.dataset} | ckpt={os.path.basename(ckpt_path)} | device={device} ===", flush=True)
    ds = load_reid_dataset(args.dataset, args.data_root)
    q_loader = build_eval_loader(ds.query, mode="resize_256x128", batch_size=256, num_workers=4)
    g_loader = build_eval_loader(ds.gallery, mode="resize_256x128", batch_size=256, num_workers=4)

    clip_base = CLIPReIDWrapper(ckpt_path, clip_hf_id=args.clip_backbone, device=device)
    self_basis = build_orps_basis(clip_base.encode_texts, clip_base.logit_scale, None, is_siglip=False)
    clip_base.offload_text_encoder()

    q_cr = clip_base.extract_loader(q_loader)
    g_cr = clip_base.extract_loader(g_loader)

    q_idx, g_idx, is_tp_t, is_sc_t = extract_visual_top_k_pairs(
        q_cr["reid_feat_bn"], q_cr["pids"], q_cr["camids"],
        g_cr["reid_feat_bn"], g_cr["pids"], g_cr["camids"],
        top_k=10, chunk_size=512, device=device,
    )
    is_tp_np = is_tp_t.numpy().astype(bool)
    is_sc_np = is_sc_t.numpy().astype(bool)
    base_fp_pct = round(float((~is_tp_np).mean() * 100.0), 2)

    color_audit = {"clip_reid": run_color_retention_audit(self_basis)}
    self_vl_audit = run_zeroshot_referee_audit(
        q_cr["vl_feat"], g_cr["vl_feat"], q_idx, g_idx, is_tp_np, is_sc_np,
        basis=self_basis, device=device,
    )
    del q_cr, g_cr
    gc.collect()

    # Exact Eq. (7) + Sec. III-D / IV-C pure-FIFO stream density & online hard-neg purity audit
    g_u8, g_pids, _ = preload_u8_tensor(ds.gallery, mode="resize_256x128")
    adapt_model = AdaptableCLIPReID(clip_base, use_frozen_bn=True, device=device)
    adapt_model.configure("frozen")
    self_referee = ORPSStreamingReferee(
        basis=self_basis, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12,
        top_r=12, use_part_level=False, device=device,
    )
    stride_diag = run_stream_density_and_purity_diagnostic(
        args.dataset, adapt_model, self_referee, g_u8, g_pids, ds.gallery,
        "stride_cam_seq", max_steps=args.max_stream_steps, seed=args.seed, device=device,
    )
    iid_diag = run_stream_density_and_purity_diagnostic(
        args.dataset, adapt_model, self_referee, g_u8, g_pids, ds.gallery,
        "iid", max_steps=args.max_stream_steps, seed=args.seed, device=device,
    )
    del g_u8, adapt_model, self_referee, clip_base
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    siglip2_audit = None
    if not args.skip_siglip2:
        sig = SigLIP2Wrapper(args.siglip2_backbone, device=device)
        sig_basis = build_orps_basis(sig.encode_texts, sig.logit_scale, sig.logit_bias, is_siglip=True)
        color_audit["siglip2_naflex"] = run_color_retention_audit(sig_basis)
        q_pil = build_eval_loader(ds.query, mode="native_256x128", batch_size=128, num_workers=4, return_pil=True)
        g_pil = build_eval_loader(ds.gallery, mode="native_256x128", batch_size=128, num_workers=4, return_pil=True)
        q_sig = sig.extract_loader(q_pil, max_num_patches=128)
        g_sig = sig.extract_loader(g_pil, max_num_patches=128)
        siglip2_audit = run_zeroshot_referee_audit(
            q_sig["vl_feat"], g_sig["vl_feat"], q_idx, g_idx, is_tp_np, is_sc_np,
            basis=sig_basis, q_part=q_sig["part_vl_feat"], g_part=g_sig["part_vl_feat"], device=device,
        )
        del sig, q_sig, g_sig
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "ckpt": os.path.basename(ckpt_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "num_visual_top10_pairs": int(q_idx.shape[0]),
        "base_fp_rate_top10_pct": base_fp_pct,
        "color_margin_retention": color_audit,
        "self_vl_audit": self_vl_audit,
        "siglip2_naflex_audit": siglip2_audit,
        "stream_density_and_purity": {
            "stride_cam_seq": stride_diag,
            "iid": iid_diag,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[COLOR RETENTION] {json.dumps(color_audit)}", flush=True)
    print(f"[SELF-VL ZERO-SHOT] {json.dumps(self_vl_audit)}", flush=True)
    if siglip2_audit is not None:
        print(f"[SIGLIP2 ZERO-SHOT] {json.dumps(siglip2_audit)}", flush=True)
    print(f"[STREAM DIAGNOSTIC] STRIDE={stride_diag} | i.i.d.={iid_diag}", flush=True)
    print(f"[SAVED] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
