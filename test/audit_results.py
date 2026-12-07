"""Comprehensive JSON Auditor & Verbatim Paper Table Generator for POLAR-ReID.

Verifies ALL JSON result files under `--outputs_dir` for:
  1. Zero NaN / Inf values across every metric & telemetry entry.
  2. Exact lr=0 zero-degradation identity for OH-PGDU (DirectOneHopPGDU).
  3. Verbatim printout of all 6 CLIP-ReID transfer pairs (5 competitors + Unified Adaptive POLAR-ReID),
     120-epoch Pure-Visual ResNet-50-IBN-a cross-backbone, Table V ablations + Edge sensitivity,
     Table S-VII plug-and-play results, and full finiteness audit of Table VI/VII efficiency & robustness JSONs.
  4. Optional `--write_markdown results/tables/paper_tables.md` to regenerate the English summary tables
     directly from audited JSONs (zero stale or hardcoded numbers).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


def _load_json(fp: str) -> Dict:
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_finite(obj: Any, path: str, issues: List[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", issues)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_finite(v, f"{path}[{idx}]", issues)
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        issues.append(f"Non-finite value at {path}: {obj}")


def _pick(d: Dict, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in d:
            return c
    return None


def _fmt_clip_row(label: str, r: Dict) -> Tuple[str, List[str]]:
    eos = r["end_of_stream_exact"]["oracle"]
    cam0 = r.get("cam_0_eos", {}).get("mAP", 0.0)
    if "engine_type" in r:
        paz_v = r["protocol_A_causal"]["no_comp_zcal"]["mAP"]
        paz = f"{paz_v:5.2f}   "
        pb = "     —     "
        pg_m = r["end_of_stream_exact"]["no_comp"]["mAP"]
        pg = f"NoC={pg_m:5.2f}      "
        md_cells = [
            label,
            f"{eos['mAP']:.2f} / {eos['Rank-1']:.2f}",
            f"{eos['SC-FPR@5']:.2f}",
            f"{eos['NQR-AUROC']:.2f}",
            f"{cam0:.2f}",
            f"{paz_v:.2f}",
            "—",
            f"{pg_m:.2f} *(NoC)*",
        ]
    else:
        paz_v = r["protocol_A_causal"]["zcal"]["pgdu"]["mAP"]
        paz = f"{paz_v:5.2f}   "
        pb_d = r["protocol_B_retroactive_pgdu"]
        pb = f"{pb_d['mAP']:5.2f}/{pb_d['Rank-1']:5.2f}"
        pg_d = r["end_of_stream_exact"]["pgdu"]
        drr = r["end_of_stream_exact"]["drr_pgdu_pct"]
        pg = f"{pg_d['mAP']:5.2f} ({drr:6.1f}%)"
        md_cells = [
            label,
            f"{eos['mAP']:.2f} / {eos['Rank-1']:.2f}",
            f"{eos['SC-FPR@5']:.2f}",
            f"{eos['NQR-AUROC']:.2f}",
            f"{cam0:.2f}",
            f"{paz_v:.2f}",
            f"{pb_d['mAP']:.2f} / {pb_d['Rank-1']:.2f}",
            f"{pg_d['mAP']:.2f} ({drr:+.1f}%)",
        ]
    line = (
        f"{label:32s} | {eos['mAP']:5.2f}/{eos['Rank-1']:5.2f} | {eos['SC-FPR@5']:5.2f} | "
        f"{eos['NQR-AUROC']:5.2f} | {cam0:5.2f} | {paz} | {pb} | {pg}"
    )
    return line, md_cells


CLIP_ORDER = [
    ("Source-Only (lr=0)", ["source_only_lr0"]),
    ("STRIDE TEMP*-Stream", ["stride_cam_seq_temp_stream"]),
    ("STRIDE PRAISE-Stream", ["stride_cam_seq_praise_stream"]),
    ("STRIDE S2P-Stream", ["stride_cam_seq_s2p_stream"]),
    ("STRIDE CoTTA-Stream", ["stride_cam_seq_cotta_stream"]),
    ("STRIDE SAR-Stream", ["stride_cam_seq_sar_stream"]),
    ("STRIDE Pure-Visual", ["stride_cam_seq_pure_visual"]),
    ("STRIDE POLAR (Self-VL Adaptive)", ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_adaptive"]),
    ("STRIDE POLAR (SigLIP2 Adaptive)", ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_adaptive"]),
    ("i.i.d. TEMP*-Stream", ["iid_temp_stream"]),
    ("i.i.d. PRAISE-Stream", ["iid_praise_stream"]),
    ("i.i.d. S2P-Stream", ["iid_s2p_stream"]),
    ("i.i.d. CoTTA-Stream", ["iid_cotta_stream"]),
    ("i.i.d. SAR-Stream", ["iid_sar_stream"]),
    ("i.i.d. Pure-Visual (Fixed a=0.15)", ["iid_pure_visual"]),
    ("i.i.d. Pure-Visual (Adaptive)", ["iid_pure_visual_adaptive"]),
    ("i.i.d. POLAR (Self-VL Adaptive)", ["iid_polar_adaptive_self", "iid_ours_self_adaptive"]),
    ("i.i.d. POLAR (SigLIP2 Adaptive)", ["iid_polar_adaptive_siglip2", "iid_ours_siglip2_adaptive"]),
]

CLIP_BENCH_FILES = [
    ("market_competitor_pk.json", "MSMT17 → Market-1501 (6 Cams, 309 Steps)"),
    ("msmt17_competitor_pk.json", "Market-1501 → MSMT17 (15 Cams, 1,284 Steps)"),
    ("cuhk03_detected_competitor_pk.json", "MSMT17 → CUHK03-NP Detected (2 Cams)"),
    ("cuhk03_labeled_competitor_pk.json", "MSMT17 → CUHK03-NP Labeled (2 Cams)"),
    ("personx_competitor_pk.json", "MSMT17 → PersonX (Real-to-Synthetic, 6 Cams)"),
    ("personx_to_market_pk.json", "PersonX → Market-1501 (Synthetic-to-Real, 6 Cams)"),
]


def audit_all(outputs_dir: str, write_markdown: Optional[str] = None) -> int:
    all_json = sorted(glob.glob(os.path.join(outputs_dir, "*.json")))
    if not all_json:
        print(f"[ERROR] No JSON files found under {outputs_dir}")
        return 1

    total_issues = 0
    print(f"=== POLAR-ReID JSON INTEGRITY AUDIT ({len(all_json)} files under {outputs_dir}) ===")
    for fp in all_json:
        name = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        issues: List[str] = []
        _check_finite(d, name, issues)
        if "streaming_experiments" in d and "source_only_lr0" in d["streaming_experiments"]:
            src = d["streaming_experiments"]["source_only_lr0"]
            eos0 = src["end_of_stream_exact"]["oracle"]["mAP"]
            pg0 = src["end_of_stream_exact"]["pgdu"]["mAP"]
            if abs(eos0 - pg0) > 0.05:
                issues.append(f"lr=0 PG-DU identity mismatch: oracle={eos0} vs pgdu={pg0}")
        total_issues += len(issues)
        status = "PASS" if not issues else f"FAIL ({len(issues)})"
        print(f"  [{status}] {name}")
        for iss in issues:
            print(f"      [ISSUE] {iss}")

    md_lines: List[str] = [
        "# POLAR-ReID Benchmark & Ablation Summary Tables",
        "",
        "> Auto-generated from the experimental JSON logs under [`results/raw_json/`](../raw_json/) via `python test/audit_results.py --write_markdown results/tables/paper_tables.md`.",
        "> Hardware: Single NVIDIA RTX 3090 (24 GB) · 1-Pass Causal Streaming · Zero Raw-Image Retention · DukeMTMC-reID Excluded.",
        "",
        "---",
        "",
        "## 1. CLIP-ReID ViT-B/16 Six-Benchmark Causal Streaming Results (Tables I & II)",
        "",
    ]

    # Print & record all 6 CLIP-ReID benchmarks
    for fname, title in CLIP_BENCH_FILES:
        fp = os.path.join(outputs_dir, fname)
        if not os.path.isfile(fp):
            continue
        d = _load_json(fp)
        se = d.get("streaming_experiments", {})
        print(f"\n[CLIP-ReID] {title} ({fname} | Q={d.get('num_query')} G={d.get('num_gallery')})")
        print(f"{'Method':32s} | {'EOS mAP/R1':12s} | {'SC5':5s} | {'NQR':5s} | {'Cam0':5s} | {'ProtoA_Z':8s} | {'ProtoB':11s} | {'EOS_PGDU (DRR)':16s}")
        print("-" * 114)
        md_lines.append(f"### {title} (`{fname}`)")
        md_lines.append("")
        md_lines.append("| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, cands in CLIP_ORDER:
            k = _pick(se, cands)
            if k is None:
                continue
            line, cells = _fmt_clip_row(label, se[k])
            print(line)
            md_lines.append("| " + " | ".join(cells) + " |")
        md_lines.append("")

    # Pure-Visual CNN (ResNet-50-IBN-a 120ep, Table III) — prefers fresh per-target JSONs over archived merged JSON
    ibn_dirs: Dict[str, Dict] = {}
    for dkey, fresh_fn in [
        ("msmt17_to_market1501", "resnet50_ibn_a_market1501_pk.json"),
        ("market1501_to_msmt17", "resnet50_ibn_a_msmt17_pk.json"),
    ]:
        fresh_fp = os.path.join(outputs_dir, fresh_fn)
        if os.path.isfile(fresh_fp):
            se = _load_json(fresh_fp).get("streaming_experiments", {})
            if se:
                ibn_dirs[dkey] = se
    ibn_fp = os.path.join(outputs_dir, "resnet50_ibna_cross_backbone_pk.json")
    if os.path.isfile(ibn_fp):
        d_ibn = _load_json(ibn_fp)
        for dkey in ("msmt17_to_market1501", "market1501_to_msmt17"):
            if dkey not in ibn_dirs:
                se = d_ibn.get("directions", {}).get(dkey, {}).get("streaming_experiments", {})
                if se:
                    ibn_dirs[dkey] = se

    if ibn_dirs:
        print("\n[Pure-Visual CNN] 120-Epoch ResNet-50-IBN-a (2048-D, Layer3+4 Conv-LoRA, Table III)")
        md_lines.extend([
            "---", "", "## 2. Pure-Visual CNN Cross-Backbone: 120-Epoch ResNet-50-IBN-a (Table III)", "",
            "| Direction | Method | EOS mAP / R-1 (%) | PA_Z (%) | ProtoB (%) | EOS_PGDU (DRR) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for dkey, dlabel in [("msmt17_to_market1501", "MSMT17 → Market-1501"), ("market1501_to_msmt17", "Market-1501 → MSMT17")]:
            se = ibn_dirs.get(dkey, {})
            for rlabel, cands in [
                ("Source-Only (lr=0)", ["source_only_lr0"]),
                ("STRIDE TEMP (Official BN Affine)", ["stride_cam_seq_temp_native_bn", "stride_cam_seq_temp_2dbn"]),
                ("STRIDE TEMP (Live 2D BN Stats)", ["stride_cam_seq_temp_2dbn_stats"]),
                ("STRIDE Pure-Visual (L3+4)", ["stride_cam_seq_pure_visual_l34"]),
                ("STRIDE Chained 2048-D", ["stride_cam_seq_chained_2048_l34"]),
                ("STRIDE POLAR-ReID (SigLIP2)", ["stride_cam_seq_polar_adaptive_siglip2_l34"]),
                ("i.i.d. TEMP (Official BN Affine)", ["iid_temp_native_bn", "iid_temp_2dbn"]),
                ("i.i.d. TEMP (Live 2D BN Stats)", ["iid_temp_2dbn_stats"]),
                ("i.i.d. Pure-Visual (L3+4)", ["iid_pure_visual_l34"]),
                ("i.i.d. POLAR-ReID (SigLIP2)", ["iid_polar_adaptive_siglip2_l34"]),
            ]:
                rkey = _pick(se, cands)
                if rkey is None:
                    continue
                r = se[rkey]
                eos = r["end_of_stream_exact"]["oracle"]
                if "temp" in rkey:
                    pa_block = r["protocol_A_causal"]
                    paz = pa_block["zcal"]["no_comp"]["mAP"] if "zcal" in pa_block else pa_block["no_comp_zcal"]["mAP"]
                    pb_s, pg_s = "—", "—"
                else:
                    paz = r["protocol_A_causal"]["zcal"]["pgdu"]["mAP"]
                    pb_s = f"{r['protocol_B_retroactive_pgdu']['mAP']:.2f}"
                    pg_s = f"{r['end_of_stream_exact']['pgdu']['mAP']:.2f} ({r['end_of_stream_exact']['drr_pgdu_pct']:+.1f}%)"
                print(f"  {dlabel:22s} | {rlabel:28s} | EOS={eos['mAP']:5.2f}/{eos['Rank-1']:5.2f} | PA_Z={paz:5.2f} | PB={pb_s:>5s} | EOS_PG={pg_s}")
                md_lines.append(f"| {dlabel} | {rlabel} | {eos['mAP']:.2f} / {eos['Rank-1']:.2f} | {paz:.2f} | {pb_s} | {pg_s} |")
        md_lines.append("")

    # Unified Ablations & Edge Sensitivity (Table V & Table S-VI)
    abl_fp = os.path.join(outputs_dir, "planb_unified_ablations.json")
    if os.path.isfile(abl_fp):
        d_abl = _load_json(abl_fp)
        print("\n[Ablations & Edge Sensitivity] Market-1501 STRIDE (Table V & Table S-VI)")
        md_lines.extend([
            "---", "", "## 3. Unified Ablations, Sensitivity & Edge Budgets (Table V & Table S-VI)", "",
            "| Group | Variant | EOS mAP / R-1 (%) | PA_Z (%) | ProtoB (%) | EOS_PGDU (DRR) | Cam-0 (%) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for grp in ("ablations", "sensitivity", "edge_sensitivity"):
            for k, r in d_abl.get(grp, {}).items():
                eos = r["end_of_stream_exact"]["oracle"]
                paz = r["protocol_A_zcal_pgdu"]["mAP"]
                pb = r["protocol_B_retroactive_pgdu"]["mAP"]
                pg = r["end_of_stream_exact"]["pgdu"]["mAP"]
                drr = r["end_of_stream_exact"]["drr_pgdu_pct"]
                cam0 = r.get("cam_0_eos", {}).get("mAP", 0.0)
                print(f"  {grp:16s} | {k:24s} | EOS={eos['mAP']:5.2f}/{eos['Rank-1']:5.2f} | PA_Z={paz:5.2f} | PB={pb:5.2f} | EOS_PG={pg:5.2f} ({drr:5.1f}%) | Cam0={cam0:5.2f}")
                md_lines.append(f"| `{grp}` | `{k}` | {eos['mAP']:.2f} / {eos['Rank-1']:.2f} | {paz:.2f} | {pb:.2f} | {pg:.2f} ({drr:+.1f}%) | {cam0:.2f} |")
        md_lines.extend([
            "",
            "> **Note on Fixed Anchor Presets**: `anchor_fixed_015`, `anchor_fixed_035`, and `anchor_fixed_060` mirror Eq. (7)'s coupled 3-parameter schedule `(λ_anc, λ_sp, η) ∈ {(0.15, 0.30, 2.5e-4), (0.35, 0.80, 2.0e-4), (0.60, 1.50, 1.5e-4)}`.",
            "",
        ])
    pnp_fp = os.path.join(outputs_dir, "pgdu_plugandplay_audit.json")
    if os.path.isfile(pnp_fp):
        d_pnp = _load_json(pnp_fp)
        print("\n[Plug-and-Play Module 3] VLM-Free Stage-1 OH-PGDU on External Baselines (Table S-VII)")
        md_lines.extend([
            "---", "", "## 4. Plug-and-Play OH-PGDU on External Baselines (Table S-VII)", "",
            "| Case | EOS Oracle (%) | EOS NoComp → PGDU (DRR) | Causal PA_Z NoComp → PGDU (Gain) | ProtoB (%) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for k, r in d_pnp.get("experiments", {}).items():
            eos = r["end_of_stream_exact"]
            paz = r["protocol_A_zcal"]
            pb = r["protocol_B_retroactive_pgdu"]["mAP"]
            print(
                f"  {k:28s} | EOS={eos['oracle']['mAP']:5.2f} | NoC={eos['no_comp']['mAP']:5.2f} -> PG={eos['pgdu']['mAP']:5.2f} (DRR={eos['drr_pgdu_pct']:5.1f}%) | "
                f"PA_Z={paz['no_comp']['mAP']:5.2f} -> {paz['pgdu']['mAP']:5.2f} ({paz['gain_mAP']:+.2f}%) | PB={pb:5.2f}"
            )
            md_lines.append(
                f"| `{k}` | {eos['oracle']['mAP']:.2f} | {eos['no_comp']['mAP']:.2f} → **{eos['pgdu']['mAP']:.2f}** ({eos['drr_pgdu_pct']:+.1f}%) | "
                f"{paz['no_comp']['mAP']:.2f} → **{paz['pgdu']['mAP']:.2f}** (**{paz['gain_mAP']:+.2f}%**) | {pb:.2f} |"
            )
        md_lines.append("")

    def_fp = os.path.join(outputs_dir, "reviewer_defense_checks.json")
    if os.path.isfile(def_fp):
        d_def = _load_json(def_fp)
        print("\n[Supplemental Audits] Wide Window, Queue Fairness, Burst Guard & Paired Stage-1/2 (Table S-VIII)")
        md_lines.extend([
            "---", "", "## 5. Supplemental Cohesion-Window, Queue-Fairness, Burst-Guard & Paired Stage-2 Audits (Table S-VIII)", "",
            "| Group | Variant | EOS Ora. (%) | PA_Z (%) | PB (%) | EOS_PG (DRR) | SC@5↓ / Cos↑ | Cam-0 / Note |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ds_k, g_lbl in [("market1501_stride", "Wide Window (Market STRIDE)"), ("msmt17_iid", "Wide Window (MSMT17 i.i.d.)")]:
            for wk, r in d_def.get("cohesion_window_sensitivity", {}).get(ds_k, {}).items():
                drr_s = f" ({r['eos_drr']:+.1f}%)" if r.get("eos_drr") is not None else ""
                pg_s = f"{r['eos_pgdu_map']:.2f}{drr_s}" if r.get("eos_pgdu_map") is not None else "—"
                paz_s = f"{r['pa_z_map']:.2f}" if r.get("pa_z_map") is not None else "—"
                print(f"  {g_lbl:28s} | {wk:16s} | EOS={r['eos_map']:5.2f} | PA_Z={paz_s:>5s} | PB={r['pb_map']:5.2f} | EOS_PG={pg_s}")
                md_lines.append(f"| {g_lbl} | `{wk}` | {r['eos_map']:.2f} | {paz_s} | {r['pb_map']:.2f} | {pg_s} | {r['sc_fpr5']:.2f} | {r['cam0_map']:.2f} |")
        for qk, r in d_def.get("queue_fairness_reservoir", {}).items():
            print(f"  {'Queue Fairness':28s} | {qk:16s} | EOS={r['eos_map']:5.2f} | PA_Z={r['pa_z_map']:5.2f} | SC5={r['sc_fpr5']:5.2f} | Cam0={r['cam0_map']:5.2f}")
            md_lines.append(f"| Queue Fairness (Market STRIDE) | `{qk}` | {r['eos_map']:.2f} | {r['pa_z_map']:.2f} | — | {r['eos_nocomp_map']:.2f} *(NoC)* | {r['sc_fpr5']:.2f} | {r['cam0_map']:.2f} |")
        for bk, r in d_def.get("synthetic_burst_stress", {}).items():
            sk_s = f"{r['burst_skips']}/{r['injected_burst_batches']} skips"
            print(f"  {'Synthetic 12-Burst':28s} | {bk:16s} | EOS={r['eos_map']:5.2f} | EOS_PG={r['eos_pgdu_map']:5.2f} | {sk_s}")
            md_lines.append(f"| Synthetic 12-Burst Stress | `{bk}` | {r['eos_map']:.2f} | — | — | {r['eos_pgdu_map']:.2f} | {r['sc_fpr5']:.2f} | {sk_s} |")
        for sk, r in d_def.get("paired_stage1_vs_stage2", {}).items():
            print(f"  {'Paired Stage-1 vs 1+2':28s} | {sk:16s} | EOS={r['eos_oracle_map']:5.2f} | PA_Z={r['stage1_pa_z']:.2f}->{r['stage2_pa_z']:.2f} | PG={r['stage1_eos_pgdu']:.2f}->{r['stage2_eos_pgdu']:.2f}")
            md_lines.append(
                f"| Paired Stage-1 vs 1+2 | `{sk}` ({r['steps']} st) | {r['eos_oracle_map']:.2f} | {r['stage1_pa_z']:.2f} → {r['stage2_pa_z']:.2f} | — | "
                f"{r['stage1_eos_pgdu']:.2f} → {r['stage2_eos_pgdu']:.2f} | cos {r['stage1_cos']:.3f} → {r['stage2_cos']:.3f} | ΔPG {r['delta_eos_pgdu']:+.2f} |"
            )
        md_lines.append("")

    if write_markdown:
        os.makedirs(os.path.dirname(os.path.abspath(write_markdown)), exist_ok=True)
        with open(write_markdown, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"\n[WRITTEN] Verbatim English summary tables -> {write_markdown}")

    print(f"\n=== AUDIT COMPLETE: total_issues={total_issues} ===")
    return 0 if total_issues == 0 else 1


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Comprehensive JSON Auditor & Table Generator")
    parser.add_argument("--outputs_dir", type=str, default="results/raw_json")
    parser.add_argument("--write_markdown", type=str, default="", help="Optional output path to regenerate results/tables/paper_tables.md")
    args = parser.parse_args(argv)
    sys.exit(audit_all(args.outputs_dir, write_markdown=(args.write_markdown or None)))


if __name__ == "__main__":
    main()
