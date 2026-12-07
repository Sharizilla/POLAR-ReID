"""Fast chunked GPU ReID evaluator (<1s on MSMT17) + false-positive & AUROC diagnostics."""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_reid_gpu(
    q_feats: torch.Tensor,
    q_pids: torch.Tensor,
    q_camids: torch.Tensor,
    g_feats: torch.Tensor,
    g_pids: torch.Tensor,
    g_camids: torch.Tensor,
    extra_sim_fn=None,
    chunk_size: int = 1024,
    max_rank: int = 10,
    device: str = "cuda",
) -> Dict[str, float]:
    """Exact standard Market-1501 / MSMT17 mAP and CMC computation on GPU.

    - All features are cast to fp32 and L2-normalized before cosine similarity.
    - Removes gallery entries with (g_pid == q_pid & g_cam == q_cam) or g_pid == -1.
    - Also computes Top-5 / Top-10 Same-Camera False Positive Rate (SC-FPR@k) on unfiltered gallery
      (excluding exact same-id same-cam and junk pid==-1) to quantify camera-bias motivation.
    """
    qf = F.normalize(q_feats.float().to(device), dim=-1)
    gf = F.normalize(g_feats.float().to(device), dim=-1)
    qp = q_pids.long().to(device)
    qc = q_camids.long().to(device)
    gp = g_pids.long().to(device)
    gc = g_camids.long().to(device)

    num_q = qf.shape[0]
    junk_mask_g = gp == -1  # [N_g]

    all_ap = []
    cmc_hits = torch.zeros(max_rank, dtype=torch.float64, device=device)
    num_valid_q = 0

    sc_fp_at5_num = 0
    sc_fp_at5_den = 0
    fp_at5_num = 0
    sc_fp_at10_num = 0
    sc_fp_at10_den = 0

    for start in range(0, num_q, chunk_size):
        end = min(num_q, start + chunk_size)
        sim = qf[start:end] @ gf.t()  # [C, N_g]
        if extra_sim_fn is not None:
            sim = sim + extra_sim_fn(start, end)

        q_p = qp[start:end].unsqueeze(1)  # [C, 1]
        q_c = qc[start:end].unsqueeze(1)  # [C, 1]

        # Standard ReID exclusion: same pid & same cam, OR junk pid == -1
        remove = ((gp.unsqueeze(0) == q_p) & (gc.unsqueeze(0) == q_c)) | junk_mask_g.unsqueeze(0)
        # Push removed items to -inf so argsort puts them at the very end
        sim_masked = sim.masked_fill(remove, -1e9)

        # Sort descending
        order = torch.argsort(sim_masked, dim=1, descending=True)
        sorted_gp = gp[order]
        sorted_gc = gc[order]
        sorted_valid = ~torch.gather(remove, 1, order)
        matches = (sorted_gp == q_p) & sorted_valid

        # Camera-bias diagnostic on top-5 and top-10 valid retrieved items
        top5_m = matches[:, :5]
        top5_sc = (sorted_gc[:, :5] == q_c) & sorted_valid[:, :5]
        top5_fp = (~top5_m) & sorted_valid[:, :5]
        sc_fp_at5_num += (top5_fp & top5_sc).sum().item()
        fp_at5_num += top5_fp.sum().item()
        sc_fp_at5_den += sorted_valid[:, :5].sum().item()

        top10_m = matches[:, :10]
        top10_sc = (sorted_gc[:, :10] == q_c) & sorted_valid[:, :10]
        top10_fp = (~top10_m) & sorted_valid[:, :10]
        sc_fp_at10_num += (top10_fp & top10_sc).sum().item()
        sc_fp_at10_den += sorted_valid[:, :10].sum().item()

        # Vectorized AP & CMC per query
        num_rel = matches.sum(dim=1)  # [C]
        valid_q_mask = num_rel > 0
        if valid_q_mask.any():
            m_v = matches[valid_q_mask].float()  # [Cv, N_g]
            nr_v = num_rel[valid_q_mask].float()
            cumsum = torch.cumsum(m_v, dim=1)
            ranks = torch.arange(1, m_v.shape[1] + 1, device=device, dtype=torch.float32).unsqueeze(0)
            prec = (cumsum / ranks) * m_v
            ap = prec.sum(dim=1) / nr_v
            all_ap.append(ap.cpu())

            # CMC up to max_rank
            top_k_cum = cumsum[:, :max_rank]
            cmc_hits += (top_k_cum >= 1.0).to(torch.float64).sum(dim=0)
            num_valid_q += int(valid_q_mask.sum().item())

    all_ap_cat = torch.cat(all_ap, dim=0)
    mAP = float(all_ap_cat.mean().item())
    cmc = (cmc_hits / max(1, num_valid_q)).cpu().numpy()

    return {
        "mAP": mAP * 100.0,
        "Rank-1": float(cmc[0]) * 100.0,
        "Rank-5": float(cmc[min(4, max_rank - 1)]) * 100.0,
        "Rank-10": float(cmc[min(9, max_rank - 1)]) * 100.0,
        "SC-FPR@5": (sc_fp_at5_num / max(1, sc_fp_at5_den)) * 100.0,
        "SC-share-of-FP@5": (sc_fp_at5_num / max(1, fp_at5_num)) * 100.0,
        "SC-FPR@10": (sc_fp_at10_num / max(1, sc_fp_at10_den)) * 100.0,
        "num_valid_q": num_valid_q,
    }


@torch.no_grad()
def extract_visual_top_k_pairs(
    q_feats: torch.Tensor,
    q_pids: torch.Tensor,
    q_camids: torch.Tensor,
    g_feats: torch.Tensor,
    g_pids: torch.Tensor,
    g_camids: torch.Tensor,
    top_k: int = 10,
    chunk_size: int = 1024,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract Top-k visual neighbors (excluding junk & same-id-same-cam) for every query.

    Returns:
        q_idx: [N_pairs]
        g_idx: [N_pairs]
        is_tp: [N_pairs] bool (True if same pid)
        is_same_cam: [N_pairs] bool (True if same camid)
    """
    qf = F.normalize(q_feats.float().to(device), dim=-1)
    gf = F.normalize(g_feats.float().to(device), dim=-1)
    qp = q_pids.long().to(device)
    qc = q_camids.long().to(device)
    gp = g_pids.long().to(device)
    gc = g_camids.long().to(device)
    junk_g = gp == -1

    q_idxs, g_idxs, tps, scs = [], [], [], []
    num_q = qf.shape[0]
    for start in range(0, num_q, chunk_size):
        end = min(num_q, start + chunk_size)
        sim = qf[start:end] @ gf.t()
        q_p = qp[start:end].unsqueeze(1)
        q_c = qc[start:end].unsqueeze(1)
        remove = ((gp.unsqueeze(0) == q_p) & (gc.unsqueeze(0) == q_c)) | junk_g.unsqueeze(0)
        sim = sim.masked_fill(remove, -1e9)

        _, top_g = torch.topk(sim, k=top_k, dim=1)  # [C, k]
        c_len = end - start
        qi = torch.arange(start, end, device=device).unsqueeze(1).expand(c_len, top_k)
        tp = gp[top_g] == q_p
        sc = gc[top_g] == q_c

        q_idxs.append(qi.reshape(-1).cpu())
        g_idxs.append(top_g.reshape(-1).cpu())
        tps.append(tp.reshape(-1).cpu())
        scs.append(sc.reshape(-1).cpu())

    return torch.cat(q_idxs), torch.cat(g_idxs), torch.cat(tps), torch.cat(scs)


def compute_pair_discriminability(
    semantic_dist: np.ndarray,
    is_tp: np.ndarray,
    is_same_cam: np.ndarray,
) -> Dict[str, float]:
    """Compute zero-shot AUROC (V-TP vs V-FP) and cross-camera consistency ratio rho.

    Note: Lower semantic_dist should indicate same identity (V-TP), so score = -semantic_dist.
    """
    valid = np.isfinite(semantic_dist)
    d = semantic_dist[valid]
    tp = is_tp[valid].astype(bool)
    sc = is_same_cam[valid].astype(bool)

    auroc_all = float(roc_auc_score(tp.astype(int), -d)) if (tp.any() and (~tp).any()) else 0.5

    # Specifically test hardest case: cross-cam TP vs same-cam FP
    hard_mask = (tp & (~sc)) | ((~tp) & sc)
    if hard_mask.any() and (tp & (~sc)).any() and ((~tp) & sc).any():
        auroc_hard = float(roc_auc_score(tp[hard_mask].astype(int), -d[hard_mask]))
        mean_cc_tp = float(d[tp & (~sc)].mean())
        mean_sc_fp = float(d[(~tp) & sc].mean())
        rho = mean_sc_fp / max(1e-8, mean_cc_tp)
    else:
        auroc_hard = 0.5
        mean_cc_tp = float("nan")
        mean_sc_fp = float("nan")
        rho = float("nan")

    return {
        "AUROC_all": auroc_all,
        "AUROC_hard_ccTP_vs_scFP": auroc_hard,
        "mean_dist_ccTP": mean_cc_tp,
        "mean_dist_scFP": mean_sc_fp,
        "rho_scFP_over_ccTP": rho,
        "mean_dist_TP": float(d[tp].mean()) if tp.any() else float("nan"),
        "mean_dist_FP": float(d[~tp].mean()) if (~tp).any() else float("nan"),
    }
