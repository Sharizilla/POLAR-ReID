"""Strict causal dual-protocol ReID-TTA evaluator (Protocol A: STRIDE Causal Stream + NQR;
Protocol B: Zero-Image Retroactive Unified Space; plus Long-Horizon FIFO & DRR diagnostics).
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch


@torch.no_grad()
def causal_column_znorm(sim_batch: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strictly causal scalar batch-level z-score calibration (zero future leakage, preserves relative ranking).

    Normalizes incoming batch similarity matrix [N_q, B] at step t using ONLY the single scalar
    mean and std of that batch's scores (mu_t, sigma_t), removing temporal cosine-offset drift
    without distorting per-column distractor variances.
    """
    s = sim_batch.float()
    mu = s.mean()
    sd = s.std().clamp_min(eps)
    return (s - mu) / sd


@torch.no_grad()
def evaluate_from_sim_matrix(
    sim_qg: torch.Tensor,          # [N_q, N_g] fp16 or fp32 cosine similarity matrix (kept on CPU)
    q_pids: torch.Tensor,          # [N_q]
    q_camids: torch.Tensor,        # [N_q]
    g_pids: torch.Tensor,          # [N_g]
    g_camids: torch.Tensor,        # [N_g]
    src_nqr_threshold: Optional[float] = None,
    chunk_size: int = 512,
    max_rank: int = 10,
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate exact mAP, Rank-1/5/10, SC-FPR@5, and STRIDE-style Non-Query Rejection (NQR)
    directly from a precomputed [N_q, N_g] similarity matrix (supports MSMT17 11.6K x 82.1K).
    """
    qp = q_pids.long().to(device)
    qc = q_camids.long().to(device)
    gp = g_pids.long().to(device)
    gc = g_camids.long().to(device)

    num_q, num_g = sim_qg.shape
    junk_g = gp == -1

    all_ap = []
    cmc_hits = torch.zeros(max_rank, dtype=torch.float64, device=device)
    num_valid_q = 0
    sc_fp5_num = 0
    sc_fp5_den = 0
    fp5_num = 0

    # Track per-gallery max similarity to any valid (non same-id-same-cam) query for NQR
    max_sim_per_g = torch.full((num_g,), -1e9, dtype=torch.float32, device=device)

    for start in range(0, num_q, chunk_size):
        end = min(num_q, start + chunk_size)
        sim = sim_qg[start:end].to(device, non_blocking=True).float()  # [C, N_g] chunked for low VRAM
        q_p = qp[start:end].unsqueeze(1)
        q_c = qc[start:end].unsqueeze(1)

        remove = ((gp.unsqueeze(0) == q_p) & (gc.unsqueeze(0) == q_c)) | junk_g.unsqueeze(0)
        sim_masked = sim.masked_fill(remove, -1e9)

        # Update max_sim_per_g across queries
        chunk_max = sim_masked.max(dim=0).values
        max_sim_per_g = torch.maximum(max_sim_per_g, chunk_max)

        order = torch.argsort(sim_masked, dim=1, descending=True)
        sorted_gp = gp[order]
        sorted_gc = gc[order]
        sorted_valid = ~torch.gather(remove, 1, order)
        matches = (sorted_gp == q_p) & sorted_valid

        top5_m = matches[:, :5]
        top5_sc = (sorted_gc[:, :5] == q_c) & sorted_valid[:, :5]
        top5_fp = (~top5_m) & sorted_valid[:, :5]
        sc_fp5_num += (top5_fp & top5_sc).sum().item()
        fp5_num += top5_fp.sum().item()
        sc_fp5_den += sorted_valid[:, :5].sum().item()

        num_rel = matches.sum(dim=1)
        valid_q_mask = num_rel > 0
        if valid_q_mask.any():
            m_v = matches[valid_q_mask].float()
            nr_v = num_rel[valid_q_mask].float()
            cumsum = torch.cumsum(m_v, dim=1)
            ranks = torch.arange(1, m_v.shape[1] + 1, device=device, dtype=torch.float32).unsqueeze(0)
            ap = ((cumsum / ranks) * m_v).sum(dim=1) / nr_v
            all_ap.append(ap.cpu())
            cmc_hits += (cumsum[:, :max_rank] >= 1.0).to(torch.float64).sum(dim=0)
            num_valid_q += int(valid_q_mask.sum().item())

    mAP = float(torch.cat(all_ap, dim=0).mean().item()) * 100.0
    cmc = (cmc_hits / max(1, num_valid_q)).cpu().numpy() * 100.0

    # STRIDE-style Non-Query Rejection (NQR):
    # On Market-1501, pid==0 provides natural non-query distractors.
    # On MSMT17 (where all gallery pids appear in query), fall back to STRIDE's 50% open-set query holdout protocol
    # strictly at evaluation time (first 50% unique query pids registered, remaining 50% gallery pids as passersby).
    q_pid_set = torch.unique(qp)
    is_query_id = torch.isin(gp, q_pid_set) & (~junk_g)
    is_non_query = (~is_query_id) & (~junk_g)

    nqr_auroc = float("nan")
    nqr_eer = float("nan")
    eer_thresh = float("nan")
    nqr_at_src = float("nan")
    if is_query_id.any() and is_non_query.any():
        valid_nqr = is_query_id | is_non_query
        y_true = is_query_id[valid_nqr].long().cpu().numpy()
        y_score = max_sim_per_g[valid_nqr].cpu().numpy()
        nqr_auroc = float(roc_auc_score(y_true, y_score)) * 100.0
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        eer_idx = int(np.argmin(np.abs(fpr - fnr)))
        eer_thresh = float(thresholds[eer_idx])
        nqr_eer = float(1.0 - fpr[eer_idx]) * 100.0
        if src_nqr_threshold is not None and np.isfinite(src_nqr_threshold):
            neg_scores = max_sim_per_g[is_non_query].cpu().numpy()
            nqr_at_src = float((neg_scores < src_nqr_threshold).mean()) * 100.0
        else:
            nqr_at_src = nqr_eer
    elif q_pid_set.numel() >= 20:
        # Open-set 50% query holdout NQR (for MSMT17, matching STRIDE BMVC 2026)
        half = q_pid_set.numel() // 2
        active_pids = q_pid_set[:half]
        active_q_mask = torch.isin(qp, active_pids)
        active_q_idx = torch.nonzero(active_q_mask, as_tuple=False).squeeze(1)
        max_sim_open = torch.full((num_g,), -1e9, dtype=torch.float32, device=device)
        for s_i in range(0, active_q_idx.numel(), chunk_size):
            q_sub = active_q_idx[s_i : s_i + chunk_size]
            sim_sub = sim_qg[q_sub.cpu()].to(device, non_blocking=True).float()
            q_p = qp[q_sub].unsqueeze(1)
            q_c = qc[q_sub].unsqueeze(1)
            rem = ((gp.unsqueeze(0) == q_p) & (gc.unsqueeze(0) == q_c)) | junk_g.unsqueeze(0)
            sim_sub = sim_sub.masked_fill(rem, -1e9)
            max_sim_open = torch.maximum(max_sim_open, sim_sub.max(dim=0).values)
        is_open_pos = torch.isin(gp, active_pids) & (~junk_g)
        is_open_neg = (~is_open_pos) & (~junk_g)
        if is_open_pos.any() and is_open_neg.any():
            valid_nqr = is_open_pos | is_open_neg
            y_true = is_open_pos[valid_nqr].long().cpu().numpy()
            y_score = max_sim_open[valid_nqr].cpu().numpy()
            nqr_auroc = float(roc_auc_score(y_true, y_score)) * 100.0
            fpr, tpr, thresholds = roc_curve(y_true, y_score)
            fnr = 1.0 - tpr
            eer_idx = int(np.argmin(np.abs(fpr - fnr)))
            eer_thresh = float(thresholds[eer_idx])
            nqr_eer = float(1.0 - fpr[eer_idx]) * 100.0
            if src_nqr_threshold is not None and np.isfinite(src_nqr_threshold):
                neg_scores = max_sim_open[is_open_neg].cpu().numpy()
                nqr_at_src = float((neg_scores < src_nqr_threshold).mean()) * 100.0
            else:
                nqr_at_src = nqr_eer

    return {
        "mAP": round(mAP, 2),
        "Rank-1": round(float(cmc[0]), 2),
        "Rank-5": round(float(cmc[min(4, max_rank - 1)]), 2),
        "Rank-10": round(float(cmc[min(9, max_rank - 1)]), 2),
        "SC-FPR@5": round((sc_fp5_num / max(1, sc_fp5_den)) * 100.0, 2),
        "SC-share-of-FP@5": round((sc_fp5_num / max(1, fp5_num)) * 100.0, 2),
        "NQR-AUROC": round(nqr_auroc, 2),
        "NQR@EER": round(nqr_eer, 2),
        "NQR@SrcThr": round(nqr_at_src, 2),
        "eer_thresh": round(eer_thresh, 5),
        "num_valid_q": num_valid_q,
    }


@torch.no_grad()
def evaluate_per_camera_stage(
    sim_qg: torch.Tensor,
    q_pids: torch.Tensor,
    q_camids: torch.Tensor,
    g_pids: torch.Tensor,
    g_camids: torch.Tensor,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """Measure per-camera gallery retrieval accuracy (tracking Cam 0 retention through final camera)."""
    out: Dict[str, Dict[str, float]] = {}
    unique_cams = sorted(torch.unique(g_camids).tolist())
    for cid in unique_cams:
        mask = g_camids == cid
        if int(mask.sum().item()) < 50:
            continue
        res = evaluate_from_sim_matrix(
            sim_qg[:, mask],
            q_pids,
            q_camids,
            g_pids[mask],
            g_camids[mask],
            device=device,
        )
        out[f"cam_{cid}"] = {
            "mAP": res["mAP"],
            "Rank-1": res["Rank-1"],
            "n_gallery": int(mask.sum().item()),
        }
    return out


def compute_drr(map_method: float, map_nocomp: float, map_oracle: float) -> float:
    """Drift Recovery Rate (DRR %): fraction of Oracle-vs-NoComp drift gap recovered without raw images."""
    gap = map_oracle - map_nocomp
    if abs(gap) < 1e-6:
        return 0.0
    return round(((map_method - map_nocomp) / gap) * 100.0, 2)
