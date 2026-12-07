"""Unified Adaptive Telemetry Collector for Fig. 3 (Drift Curve), Fig. 2 (Per-Cam), Tables S-II/S-III & Fig. 5.

Upgraded to exact Unified Adaptive POLAR-ReID (Self-VL) + SAR-Stream per-camera telemetry + sanitized `./data/...` paths.

Usage:
    python test/run_telemetry.py --data_root ./data --datasets market1501,msmt17 \
        --ckpt_msmt auto:msmt17_clipreid --ckpt_market auto:market1501_clipreid \
        --out results/raw_json/paper_telemetry.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.baselines import PRAISEAttributeBank, PRAISEStreamingEngine, SARStreamingEngine, TEMPStreamingEngine
from core.datasets import build_stream_order, load_reid_dataset
from core.gpu_metrics import evaluate_reid_gpu
from core.hub import resolve_checkpoint
from core.orps import ORPSStreamingReferee, build_orps_basis
from core.pg_du import DirectOneHopPGDU, PGDUUnifier, UnpairedMeanShiftUnifier
from core.streaming_eval import compute_drr, evaluate_from_sim_matrix
from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import UGSSAConfig, UGSSAEngine
from core.utils import extract_adaptable_from_u8, make_progress, preload_u8_tensor
from core.vlm_wrappers import CLIPReIDWrapper


@torch.no_grad()
def _eos_sim_fp16(Q_gpu: torch.Tensor, G_gpu: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    out = torch.empty((Q_gpu.shape[0], G_gpu.shape[0]), dtype=torch.float16)
    Gt = G_gpu.t()
    for s in range(0, Q_gpu.shape[0], chunk):
        e = min(Q_gpu.shape[0], s + chunk)
        out[s:e] = (Q_gpu[s:e] @ Gt).to(torch.float16).cpu()
    return out


@torch.no_grad()
def eval_per_camera_eos(q_feats, q_pids, q_cams, g_feats, g_pids, g_cams, device="cuda") -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for cid in sorted(torch.unique(g_cams).tolist()):
        mask = g_cams == cid
        if int(mask.sum().item()) < 20:
            continue
        res = evaluate_reid_gpu(q_feats, q_pids, q_cams, g_feats[mask], g_pids[mask], g_cams[mask], device=device)
        out[str(int(cid))] = {
            "mAP": round(res["mAP"], 2),
            "Rank-1": round(res["Rank-1"], 2),
            "SC-FPR@5": round(res["SC-FPR@5"], 2),
            "n_gallery": int(mask.sum().item()),
        }
    return out


def _rel_data_path(abs_path: str, data_root: str) -> str:
    try:
        rel = os.path.relpath(abs_path, data_root)
        if not rel.startswith(".."):
            return "./data/" + rel.replace("\\", "/")
    except ValueError:
        pass
    return abs_path


@torch.no_grad()
def find_qualitative_cases(q_samples, g_samples, q_src, g_src, q_ours, g_ours, q_pids, q_cams, g_pids, g_cams, data_root: str, max_cases: int = 8, device: str = "cuda") -> List[Dict]:
    qf_s = F.normalize(q_src.to(device).float(), dim=-1)
    gf_s = F.normalize(g_src.to(device).float(), dim=-1)
    qf_o = F.normalize(q_ours.to(device).float(), dim=-1)
    gf_o = F.normalize(g_ours.to(device).float(), dim=-1)
    gp = g_pids.to(device)
    gc_t = g_cams.to(device)
    junk = gp == -1

    candidates = []
    n_q = qf_s.shape[0]
    step_q = max(1, n_q // 2000)
    for qi in range(0, n_q, step_q):
        qp_i, qc_i = int(q_pids[qi].item()), int(q_cams[qi].item())
        remove = ((gp == qp_i) & (gc_t == qc_i)) | junk
        sim_s = (qf_s[qi : qi + 1] @ gf_s.t()).squeeze(0).masked_fill(remove, -1e9)
        sim_o = (qf_o[qi : qi + 1] @ gf_o.t()).squeeze(0).masked_fill(remove, -1e9)
        top5_s_val, top5_s_idx = torch.topk(sim_s, k=5)
        top5_o_val, top5_o_idx = torch.topk(sim_o, k=5)
        s_idx, o_idx = top5_s_idx.cpu().tolist(), top5_o_idx.cpu().tolist()
        s_tp = [int(g_pids[j].item() == qp_i) for j in s_idx]
        s_scfp = [int(g_pids[j].item() != qp_i and g_cams[j].item() == qc_i) for j in s_idx]
        o_tp = [int(g_pids[j].item() == qp_i) for j in o_idx]
        o_scfp = [int(g_pids[j].item() != qp_i and g_cams[j].item() == qc_i) for j in o_idx]
        if s_tp[0] == 0 and sum(s_scfp) >= 2 and o_tp[0] == 1 and sum(o_tp) >= 3 and sum(o_scfp) <= 1:
            score = sum(s_scfp) * 2 + sum(o_tp) - sum(s_tp) - sum(o_scfp)
            candidates.append((score, qc_i, qp_i, qi, s_idx, top5_s_val.cpu().tolist(), o_idx, top5_o_val.cpu().tolist()))

    candidates.sort(key=lambda x: -x[0])
    chosen, seen_pids, used_cams = [], set(), {}
    for score, qc_i, qp_i, qi, s_idx, s_vals, o_idx, o_vals in candidates:
        if qp_i in seen_pids or (used_cams.get(qc_i, 0) >= 2 and len(chosen) < max_cases - 1):
            continue
        seen_pids.add(qp_i)
        used_cams[qc_i] = used_cams.get(qc_i, 0) + 1
        chosen.append({
            "query": {"path": _rel_data_path(q_samples[qi].path, data_root), "pid": qp_i, "camid": qc_i},
            "source_top5": [
                {
                    "path": _rel_data_path(g_samples[j].path, data_root),
                    "pid": int(g_pids[j].item()), "camid": int(g_cams[j].item()),
                    "sim": round(float(v), 4),
                    "is_tp": bool(g_pids[j].item() == qp_i),
                    "is_same_cam_fp": bool(g_pids[j].item() != qp_i and g_cams[j].item() == qc_i),
                }
                for j, v in zip(s_idx, s_vals)
            ],
            "ours_top5": [
                {
                    "path": _rel_data_path(g_samples[j].path, data_root),
                    "pid": int(g_pids[j].item()), "camid": int(g_cams[j].item()),
                    "sim": round(float(v), 4),
                    "is_tp": bool(g_pids[j].item() == qp_i),
                    "is_same_cam_fp": bool(g_pids[j].item() != qp_i and g_cams[j].item() == qc_i),
                }
                for j, v in zip(o_idx, o_vals)
            ],
        })
        if len(chosen) >= max_cases:
            break
    return chosen


def collect_for_dataset(dataset_name: str, data_root: str, ckpt_path: str, clip_backbone: str, log_every: int, device: str = "cuda") -> Dict:
    t0 = time.time()
    print(f"\n=== UNIFIED ADAPTIVE TELEMETRY: {dataset_name} ===", flush=True)
    ds = load_reid_dataset(dataset_name, data_root)
    q_u8, q_pids, q_cams = preload_u8_tensor(ds.query, mode="resize_256x128")
    g_u8, g_pids, g_cams = preload_u8_tensor(ds.gallery, mode="resize_256x128")

    clip_base = CLIPReIDWrapper(ckpt_path, clip_hf_id=clip_backbone, device=device)
    self_basis = build_orps_basis(clip_base.encode_texts, clip_base.logit_scale, None, is_siglip=False)
    praise_bank = PRAISEAttributeBank(clip_base.encode_texts, device=device)
    clip_base.offload_text_encoder()

    adapt_model = AdaptableCLIPReID(clip_base, use_frozen_bn=True, device=device)
    adapt_model.configure("frozen")
    q_src = extract_adaptable_from_u8(adapt_model, q_u8, batch_size=256)
    g_src = extract_adaptable_from_u8(adapt_model, g_u8, batch_size=256)
    self_referee = ORPSStreamingReferee(basis=self_basis, orps_lambda=10.0, cal_temp=35.0, sigma_stab=0.12, top_r=12, use_part_level=False, device=device)
    q_alpha = self_referee.encode_semantic_state(q_src["vl"], q_src["part"])["alpha_simplex"].to(device).float()

    per_cam: Dict[str, Dict] = {"source_only": eval_per_camera_eos(q_src["reid"], q_pids, q_cams, g_src["reid"], g_pids, g_cams, device=device)}
    _, orig_order = build_stream_order(ds.gallery, stream_mode="stride_cam_seq", seed=42)
    ord_t = torch.tensor(orig_order, dtype=torch.long)
    N_g, D, K_attr, batch_size = g_u8.shape[0], q_src["reid"].shape[1], q_alpha.shape[1], 64
    total_steps = (N_g + batch_size - 1) // batch_size

    # 1) Exact Unified Adaptive POLAR-ReID (Self-VL)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    cfg_ours = UGSSAConfig(
        method="ug_ssa_self", adapt_mode="lora_last6", lr=2.5e-4, w_view=0.4, w_pos=1.0,
        w_distill=2.0, w_hard_neg=0.6, w_l2sp=0.3, w_feat_anchor=0.15, max_pos_per_row=4,
        use_reservoir=True, use_full_ugssa=True, use_abstention_nce=True, use_recip_distill=True,
        require_mnn_pos=True, adaptive_thresholds=True, alpha_recip=0.45, eta_sem=0.14,
        use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37, anc_max=0.38,
        l2sp_max=0.90, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80, seed=42,
    )
    engine = UGSSAEngine(model=adapt_model, referee=self_referee, cfg=cfg_ours, device=device)
    onehop = DirectOneHopPGDU(feat_dim=D, num_attrs=K_attr, ema_beta=0.97, lambda_r=0.002, lambda_s=0.05, n0_shrink=0.15, gamma=0.5, ns_iters=12, recompute_every=(2 if N_g > 40000 else 1), device=device)
    chained = PGDUUnifier(feat_dim=D, num_attrs=K_attr, mode="umeyama_full", lambda_r=1.0, lambda_s=1.0, n0_shrink=5.0, gamma=0.7, device=device)
    unpaired = UnpairedMeanShiftUnifier(feat_dim=D, momentum=0.1, device=device)

    Q_0 = q_src["reid"].to(device).float()
    Q_onehop, Q_chained, Q_unpaired = Q_0.clone(), Q_0.clone(), Q_0.clone()
    G_canon_s = torch.empty((N_g, D), dtype=torch.float32, device=device)
    trajectory, cam_boundaries = [], []
    prev_cam, step_idx = -1, 0

    cursors = range(0, N_g, batch_size)
    pbar = make_progress(cursors, total=len(cursors), desc=f"Telemetry {dataset_name}", unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + batch_size)
        bt = ord_t[cursor:end_c]
        step_idx += 1
        cur_cam = int(g_cams[bt[0]].item())
        if cur_cam != prev_cam:
            cam_boundaries.append({"step": step_idx, "camid": cur_cam})
            prev_cam = cur_cam

        def _hook(zp, zc, al, z0):
            onehop.update(z0, zc, al)
            _, full_fn_ch = chained.fit_step(zp, zc, al)
            nonlocal Q_chained
            Q_chained = full_fn_ch(Q_chained, q_alpha)
            return (onehop.forward_linear, onehop.inverse_linear)

        so = engine.adapt_step(imgs_u8=g_u8[bt], on_paired_update=_hook)
        z_curr = so["z_curr"]
        with torch.no_grad():
            Q_onehop = onehop.forward_full(Q_0, q_alpha)
            G_canon_s[cursor:end_c] = onehop.inverse_linear(z_curr)
            Q_unpaired = unpaired.fit_step(z_curr)(Q_unpaired)
            if step_idx == 1 or (step_idx % log_every == 0) or step_idx == total_steps:
                q_ora = extract_adaptable_from_u8(adapt_model, q_u8, batch_size=256)["reid"].to(device).float()
                q_fifo = Q_0.clone()
                q_fifo[-64:] = q_ora[-64:]
                trajectory.append({
                    "step": step_idx, "frac": round(step_idx / total_steps, 4), "camid": cur_cam,
                    "cos_nocomp": round(float((F.normalize(Q_0, dim=-1) * F.normalize(q_ora, dim=-1)).sum(-1).mean().item()), 5),
                    "cos_fifo64": round(float((F.normalize(q_fifo, dim=-1) * F.normalize(q_ora, dim=-1)).sum(-1).mean().item()), 5),
                    "cos_unpaired": round(float((F.normalize(Q_unpaired, dim=-1) * F.normalize(q_ora, dim=-1)).sum(-1).mean().item()), 5),
                    "cos_chained": round(float((F.normalize(Q_chained, dim=-1) * F.normalize(q_ora, dim=-1)).sum(-1).mean().item()), 5),
                    "cos_onehop": round(float((F.normalize(Q_onehop, dim=-1) * F.normalize(q_ora, dim=-1)).sum(-1).mean().item()), 5),
                    "erank": round(float(engine.stats["erank_history"][-1]["erank"]) if engine.stats.get("erank_history") else 0.0, 2),
                })
        eff_anc = getattr(engine, "_eff_anc", cfg_ours.w_feat_anchor)
        pbar.set_postfix_str(f"cam=C{cur_cam} anc={eff_anc:.2f}")
    pbar.close()

    q_eos = extract_adaptable_from_u8(adapt_model, q_u8, batch_size=256)["reid"].to(device).float()
    g_eos = extract_adaptable_from_u8(adapt_model, g_u8, batch_size=256)["reid"].to(device).float()
    per_cam_ours = eval_per_camera_eos(q_eos.cpu(), q_pids, q_cams, g_eos.cpu(), g_pids, g_cams, device=device)
    per_cam["polar_adaptive_self"] = per_cam_ours
    per_cam["ours_self_a015"] = per_cam_ours

    eos_ora = evaluate_from_sim_matrix(_eos_sim_fp16(q_eos, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_oh = evaluate_from_sim_matrix(_eos_sim_fp16(Q_onehop, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_ch = evaluate_from_sim_matrix(_eos_sim_fp16(Q_chained, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    eos_un = evaluate_from_sim_matrix(_eos_sim_fp16(Q_unpaired, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    q_f64 = Q_0.clone(); q_f64[-64:] = q_eos[-64:]
    eos_f64 = evaluate_from_sim_matrix(_eos_sim_fp16(q_f64, g_eos), q_pids, q_cams, g_pids, g_cams, device=device)
    pb_oh = evaluate_from_sim_matrix(_eos_sim_fp16(Q_onehop, onehop.forward_linear(G_canon_s)), q_pids, q_cams, g_pids[ord_t], g_cams[ord_t], device=device)
    del G_canon_s

    cos_oh_end = float((F.normalize(Q_onehop, dim=-1) * F.normalize(q_eos, dim=-1)).sum(-1).mean().item())
    cos_ch_end = float((F.normalize(Q_chained, dim=-1) * F.normalize(q_eos, dim=-1)).sum(-1).mean().item())
    eos_summary = {
        "oracle_mAP": eos_ora["mAP"], "no_comp_mAP": eos_nc["mAP"], "fifo64_mAP": eos_f64["mAP"],
        "unpaired_mAP": eos_un["mAP"], "onehop_mAP": eos_oh["mAP"], "onehop_protoB_mAP": pb_oh["mAP"],
        "chained_mAP": eos_ch["mAP"],
        "drr_onehop_pct": round(compute_drr(eos_oh["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
        "drr_chained_pct": round(compute_drr(eos_ch["mAP"], eos_nc["mAP"], eos_ora["mAP"]), 2),
        "cos_onehop_end": round(cos_oh_end, 4), "cos_chained_end": round(cos_ch_end, 4),
    }
    qual_cases = find_qualitative_cases(ds.query, ds.gallery, q_src["reid"], g_src["reid"], q_eos.cpu(), g_eos.cpu(), q_pids, q_cams, g_pids, g_cams, data_root=data_root, max_cases=8, device=device)
    del q_eos, g_eos, engine, onehop, chained, unpaired
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # 2) Competitor per-camera EOS (TEMP*, PRAISE, SAR, Pure-Visual)
    for cname in ("temp_stream", "praise_stream", "sar_stream", "pure_visual"):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        pv_pgdu = None
        if cname == "temp_stream":
            eng_c = TEMPStreamingEngine(adapt_model, device=device)
        elif cname == "praise_stream":
            eng_c = PRAISEStreamingEngine(adapt_model, praise_bank, device=device)
        elif cname == "sar_stream":
            eng_c = SARStreamingEngine(adapt_model, device=device)
        else:
            eng_c = UGSSAEngine(
                adapt_model, None,
                UGSSAConfig(
                    method="pure_visual_tta", adapt_mode="lora_last6", lr=2.5e-4,
                    w_view=0.4, w_pos=1.0, w_distill=2.0, w_hard_neg=0.6, w_l2sp=0.3, w_feat_anchor=0.15,
                    max_pos_per_row=4, use_reservoir=True, use_full_ugssa=True, use_abstention_nce=True,
                    use_recip_distill=True, require_mnn_pos=True, adaptive_thresholds=True,
                    alpha_recip=0.45, eta_sem=0.14, use_adaptive_anchor=False, seed=42,
                ),
                device=device,
            )
            pv_pgdu = DirectOneHopPGDU(
                feat_dim=D, num_attrs=K_attr, ema_beta=0.97, lambda_r=0.002, lambda_s=0.05,
                n0_shrink=0.15, gamma=0.0, ns_iters=12, recompute_every=2 if N_g > 40000 else 1, device=device,
            )
        pbar_c = make_progress(range(0, N_g, batch_size), total=total_steps, desc=f"Telemetry {cname}", unit="step")
        for cursor in pbar_c:
            bt_imgs = g_u8[ord_t[cursor : min(N_g, cursor + batch_size)]]
            if pv_pgdu is not None:
                def _pv_hook(zp, zc, al, z0):
                    pv_pgdu.update(z0, zc, al)
                    return (pv_pgdu.forward_linear, pv_pgdu.inverse_linear)
                eng_c.adapt_step(bt_imgs, on_paired_update=_pv_hook)
            else:
                eng_c.adapt_step(bt_imgs)
        pbar_c.close()
        qc = extract_adaptable_from_u8(adapt_model, q_u8, batch_size=256)["reid"]
        gc_f = extract_adaptable_from_u8(adapt_model, g_u8, batch_size=256)["reid"]
        per_cam[cname] = eval_per_camera_eos(qc, q_pids, q_cams, gc_f, g_pids, g_cams, device=device)
        del eng_c, pv_pgdu, qc, gc_f
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    print(
        f"  [Telemetry {dataset_name}] Done in {time.time()-t0:.1f}s | EOS={eos_ora['mAP']:.2f}% | "
        f"OneHop={eos_oh['mAP']:.2f}% (DRR={eos_summary['drr_onehop_pct']:.1f}%, cos={cos_oh_end:.3f}) | "
        f"Chained={eos_ch['mAP']:.2f}% (DRR={eos_summary['drr_chained_pct']:.1f}%) | "
        f"Cam0 Ours={per_cam_ours['0']['mAP']:.2f}% vs SAR={per_cam['sar_stream']['0']['mAP']:.2f}%",
        flush=True,
    )
    return {
        "dataset": dataset_name,
        "telemetry_version": "POLAR-ReID_Unified_Adaptive_v1",
        "total_steps": total_steps,
        "cam_boundaries": cam_boundaries,
        "drift_trajectory": trajectory,
        "eos_adaptive_summary": eos_summary,
        "per_camera_eos": per_cam,
        "qualitative_cases": qual_cases,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Unified Adaptive Telemetry Collector")
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--datasets", type=str, default="market1501,msmt17", help="Comma-separated: market1501,msmt17")
    parser.add_argument("--ckpt_msmt", type=str, default="auto:msmt17_clipreid")
    parser.add_argument("--ckpt_market", type=str, default="auto:market1501_clipreid")
    parser.add_argument("--clip_backbone", type=str, default=os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"))
    parser.add_argument("--out", type=str, default="results/raw_json/paper_telemetry.json")
    parser.add_argument("--resume", action="store_true", help="Skip datasets already present in --out")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            report: Dict = json.load(f)
        report.setdefault("datasets", {})
    else:
        report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {}}

    updated = False
    if "market1501" in ds_list and not (args.resume and "market1501" in report["datasets"]):
        report["datasets"]["market1501"] = collect_for_dataset(
            "market1501", args.data_root, resolve_checkpoint(args.ckpt_msmt), args.clip_backbone, log_every=15, device=device
        )
        updated = True
    if "msmt17" in ds_list and not (args.resume and "msmt17" in report["datasets"]):
        report["datasets"]["msmt17"] = collect_for_dataset(
            "msmt17", args.data_root, resolve_checkpoint(args.ckpt_market), args.clip_backbone, log_every=60, device=device
        )
        updated = True

    if updated or not os.path.isfile(args.out):
        report["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved telemetry -> {args.out}", flush=True)
    else:
        print(f"[RESUME] Telemetry datasets {ds_list} already cached -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
