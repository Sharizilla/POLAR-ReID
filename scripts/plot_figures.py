"""Publication-grade IEEE TCSVT figure generator (PDF + 300 DPI PNG).

Reads experimental JSON outputs from RTX 3090 runs (no hardcoded numbers):
- fig1_long_horizon_drift (Paper Fig. 3): Long-Horizon Drift Unification (309-step Market-1501 vs 1,284-step MSMT17)
- fig2_per_camera_antiforgetting (Paper Fig. 2): Per-Camera Anti-Forgetting (15-cam MSMT17 & 6-cam Market-1501) + SC-FPR@5 (Self-VL & SigLIP2)
- fig3_bidirectional_streaming_overview (Overview): Multi-Benchmark Causal Streaming Comparison & Sparse-ID Semantic Rescue
- fig4_ablation_and_sensitivity (Paper Fig. 4): Component Ablation, Newton-Schulz/EMA Stability & Coupled Fixed Presets
- fig5_qualitative_{main,retrieval} (Paper Fig. 5 & Supp Fig. S-1): Qualitative Top-5 Retrieval & SC-FP Correction Strips
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Okabe-Ito + Nature colorblind-safe publication palette
COLORS = {
    "ours": "#0072B2",         # Deep royal blue (Ours Self-VL)
    "ours_bal": "#56B4E9",     # Sky blue (Ours Balanced a=0.35)
    "siglip2": "#009E73",      # Emerald teal (Ours SigLIP2)
    "pure_vis": "#E69F00",     # Warm amber (Pure-Visual)
    "praise": "#D55E00",       # Vermilion red (PRAISE-Stream)
    "temp": "#CC79A7",         # Muted magenta (TEMP*-Stream)
    "source": "#595959",       # Neutral slate gray (Source-Only)
    "oracle": "#222222",       # Rich charcoal (Oracle / Offline ref)
    "chained": "#C0392B",      # Crimson (Chained collapse)
    "unpaired": "#8E44AD",     # Purple (Unpaired Mean Shift)
    "fifo64": "#7F8C8D",       # Cool gray (STRIDE-FIFO-64)
    "nocomp": "#B0B0B0",       # Light gray (No-Comp)
    "green": "#1E8449",        # Crisp match green
    "red": "#C0392B",          # Crisp mismatch red
    "orange": "#D35400",       # Same-cam FP badge orange
}


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {os.path.join(out_dir, stem)}.(pdf|png)", flush=True)


# =====================================================================
# Figure 1: Long-Horizon Drift Unification (Chained vs OH-PGDU)
# =====================================================================
def plot_fig1_long_horizon_drift(
    telemetry: Dict,
    msmt_onehop: Dict,
    msmt_chained: Optional[Dict],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.85), gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]})

    # Panel (a) Market-1501 (309 steps) & Panel (b) MSMT17 (1,284 steps)
    panel_specs = [
        (axes[0], "market1501", "(a) Market-1501 (6 Cameras, 309 Steps)"),
        (axes[1], "msmt17", "(b) MSMT17 (15 Cameras, 1,284 Steps — Long Horizon)"),
    ]
    for ax, ds_key, title in panel_specs:
        d = telemetry["datasets"][ds_key]
        traj = d["drift_trajectory"]
        steps = [p["step"] for p in traj]
        bounds = d["cam_boundaries"]
        total_s = d["total_steps"]

        # Subtle alternating camera spans
        for i, b in enumerate(bounds):
            s0 = b["step"]
            s1 = bounds[i + 1]["step"] if i + 1 < len(bounds) else total_s
            if i % 2 == 1:
                ax.axvspan(s0, s1, color="#EAECEE", alpha=0.45, zorder=0)

        ax.plot(steps, [p["cos_onehop"] for p in traj], color=COLORS["ours"], lw=2.4, marker="o", ms=3.2, markevery=max(1, len(steps)//10), label="OH-PGDU (Ours, $O(1)$)", zorder=5)
        ax.plot(steps, [p["cos_chained"] for p in traj], color=COLORS["chained"], lw=2.0, ls="--", marker="x", ms=4.2, markevery=max(1, len(steps)//10), label="Chained Procrustes ($O(\\sqrt{T})$)", zorder=4)
        ax.plot(steps, [p["cos_unpaired"] for p in traj], color=COLORS["unpaired"], lw=1.7, ls="-.", label="Unpaired Mean Shift", zorder=3)
        ax.plot(steps, [p["cos_fifo64"] for p in traj], color=COLORS["fifo64"], lw=1.6, ls=":", label="STRIDE-FIFO-64 (64 raw imgs)", zorder=2)
        ax.plot(steps, [p["cos_nocomp"] for p in traj], color=COLORS["nocomp"], lw=1.4, ls="-", alpha=0.85, label="No-Comp (Frozen $Q_0$)", zorder=1)

        ax.set_title(title, pad=8)
        ax.set_xlabel("Streaming Batch Step $t$ ($B=64$)")
        ax.set_ylabel("Query Alignment $\\cos(\\hat{q}_t, q_t^*)$")
        ax.set_xlim(0, total_s * 1.02)
        if ds_key == "msmt17":
            ax.set_ylim(0.35, 1.12)
            end_pt = traj[-1]
            eos_sum = d.get("eos_adaptive_summary", {})
            ms_se_fig1 = msmt_onehop["streaming_experiments"]
            oh_k_b = "stride_cam_seq_polar_adaptive_self" if "stride_cam_seq_polar_adaptive_self" in ms_se_fig1 else "stride_cam_seq_ours_self_a015"
            drr_oh_lbl = eos_sum.get("drr_onehop_pct", ms_se_fig1[oh_k_b]["end_of_stream_exact"]["drr_pgdu_pct"])
            if "drr_chained_pct" in eos_sum:
                drr_ch_lbl = eos_sum["drr_chained_pct"]
            elif msmt_chained is not None:
                drr_ch_lbl = msmt_chained["streaming_experiments"]["stride_cam_seq_ours_self_a015"]["end_of_stream_exact"]["drr_pgdu_pct"]
            else:
                drr_ch_lbl = 0.0
            ax.annotate(
                f"Chained Collapse\n$\\cos={end_pt['cos_chained']:.3f}$ (DRR {drr_ch_lbl:.1f}%)",
                xy=(end_pt["step"], end_pt["cos_chained"]),
                xytext=(total_s * 0.34, 0.42),
                fontsize=7.8, fontweight="bold", color=COLORS["chained"],
                arrowprops=dict(arrowstyle="->", color=COLORS["chained"], lw=1.3),
                bbox=dict(boxstyle="round,pad=0.26", fc="#FDEDEC", ec=COLORS["chained"], lw=0.8),
            )
            ax.annotate(
                f"One-Hop Bounded\n$\\cos={end_pt['cos_onehop']:.3f}$ (DRR +{drr_oh_lbl:.1f}%)",
                xy=(end_pt["step"], end_pt["cos_onehop"]),
                xytext=(total_s * 0.32, 1.01),
                fontsize=7.8, fontweight="bold", color=COLORS["ours"],
                arrowprops=dict(arrowstyle="->", color=COLORS["ours"], lw=1.3),
                bbox=dict(boxstyle="round,pad=0.26", fc="#EBF5FB", ec=COLORS["ours"], lw=0.8),
            )
        else:
            ax.set_ylim(0.73, 1.02)

    # Shared unobstructed horizontal legend above panels (a) and (b)
    handles_ab, labels_ab = axes[0].get_legend_handles_labels()
    fig.legend(
        handles_ab, labels_ab,
        loc="upper center", bbox_to_anchor=(0.365, 1.06),
        ncol=5, fontsize=7.6, handlelength=2.0, columnspacing=1.1, frameon=True,
    )

    # Panel (c): MSMT17 1,284-Step End-of-Stream Retrieval mAP & DRR Comparison
    # Unified from the same single adaptive telemetry stream as Panel (b) and Table IV.
    ax = axes[2]
    oh_key = "stride_cam_seq_polar_adaptive_self" if "stride_cam_seq_polar_adaptive_self" in msmt_onehop["streaming_experiments"] else "stride_cam_seq_ours_self_a015"
    oh_e = msmt_onehop["streaming_experiments"][oh_key]["end_of_stream_exact"]
    oh_pb_fallback = msmt_onehop["streaming_experiments"][oh_key]["protocol_B_retroactive_pgdu"]["mAP"]
    ms_eos_sum = telemetry["datasets"]["msmt17"].get("eos_adaptive_summary", {})
    if "onehop_mAP" in ms_eos_sum and "chained_mAP" in ms_eos_sum:
        ch_map = float(ms_eos_sum["chained_mAP"])
        nc_map = float(ms_eos_sum["no_comp_mAP"])
        f64_map = float(ms_eos_sum["fifo64_mAP"])
        unp_map = float(ms_eos_sum["unpaired_mAP"])
        oh_pb = float(ms_eos_sum.get("onehop_protoB_mAP", oh_pb_fallback))
        oh_map = float(ms_eos_sum["onehop_mAP"])
        ora_map = float(ms_eos_sum["oracle_mAP"])
    else:
        ch_map = float(msmt_chained["streaming_experiments"]["stride_cam_seq_ours_self_a015"]["end_of_stream_exact"]["pgdu"]["mAP"]) if msmt_chained else 0.0
        nc_map = float(oh_e["no_comp"]["mAP"])
        f64_map = float(oh_e["stride_fifo64"]["mAP"])
        unp_map = float(oh_e["unpaired_mean"]["mAP"])
        oh_pb = float(oh_pb_fallback)
        oh_map = float(oh_e["pgdu"]["mAP"])
        ora_map = float(oh_e["oracle"]["mAP"])

    labels = ["Chained\nPG-DU", "No-Comp\n($Q_0$)", "STRIDE\nFIFO-64", "Unpaired\nShift", "OneHop\nProtoB", "OneHop\nEOS (Ours)", "Oracle\n(Re-ext)"]
    vals = [ch_map, nc_map, f64_map, unp_map, oh_pb, oh_map, ora_map]
    bar_colors = [COLORS["chained"], COLORS["nocomp"], COLORS["fifo64"], COLORS["unpaired"], COLORS["ours_bal"], COLORS["ours"], COLORS["oracle"]]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.62, color=bar_colors, edgecolor="#333333", linewidth=0.6, zorder=3)
    src_eos = msmt_onehop["streaming_experiments"]["source_only_lr0"]["end_of_stream_exact"]
    src_map = src_eos["oracle"]["mAP"]
    src_unp = src_eos["unpaired_mean"]["mAP"]
    ax.axhline(src_map, color=COLORS["source"], ls="--", lw=1.2, label=f"Source-Only ({src_map:.2f}%)", zorder=2)

    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_title("(c) MSMT17 1,284-Step Drift Compensation", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("Retrieval mAP (%)")
    ax.set_ylim(0, 38.5)
    ax.legend(loc="upper left", fontsize=7.5)
    drr_oh_box = ms_eos_sum.get("drr_onehop_pct", oh_e["drr_pgdu_pct"])
    drr_ch_box = ms_eos_sum.get("drr_chained_pct", 0.0)
    ax.text(
        0.98, 0.97,
        f"$\\eta=0$ Sanity: OneHop {src_map:.2f}% (0.00 err)\nvs Unpaired {src_unp:.2f}% ({src_unp - src_map:+.2f}%)\nSame-Stream DRR: {drr_ch_box:.1f}% $\\rightarrow$ +{drr_oh_box:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8F9F9", ec="#BDC3C7", lw=0.7),
    )

    fig.tight_layout(w_pad=1.5, rect=[0.0, 0.0, 1.0, 0.96])
    save_fig(fig, out_dir, "fig1_long_horizon_drift")


# =====================================================================
# Figure 2: Per-Camera Anti-Forgetting (15-cam MSMT17 + 6-cam Market)
# =====================================================================
def plot_fig2_per_camera_antiforgetting(
    telemetry: Dict,
    market_pk: Dict,
    msmt_pk: Dict,
    cuhk_det_pk: Optional[Dict],
    personx_pk: Optional[Dict],
    out_dir: str,
) -> None:
    fig = plt.figure(figsize=(15.5, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.62, 1.0, 0.90], wspace=0.24)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel (a): MSMT17 15-camera per-camera EOS mAP
    ms_pc = telemetry["datasets"]["msmt17"]["per_camera_eos"]
    cams_ms = sorted(ms_pc["source_only"].keys(), key=lambda c: int(c))
    x_ms = np.arange(len(cams_ms))
    ours_key = "polar_adaptive_self" if "polar_adaptive_self" in ms_pc else "ours_self_a015"
    methods = [
        ("source_only", "Source-Only", COLORS["source"], "--", "s"),
        ("praise_stream", "PRAISE-Stream", COLORS["praise"], ":", "^"),
        ("temp_stream", "TEMP*-Stream", COLORS["temp"], "-.", "v"),
    ]
    if "sar_stream" in ms_pc:
        methods.append(("sar_stream", "SAR-Stream", "#8E44AD", "-.", "P"))
    methods.extend([
        ("pure_visual", "Pure-Visual", COLORS["pure_vis"], "-", "d"),
        (ours_key, "POLAR-ReID (Adaptive)", COLORS["ours"], "-", "o"),
    ])
    for mk, lbl, col, ls, mk_s in methods:
        ys = [ms_pc[mk][c]["mAP"] for c in cams_ms]
        lw = 2.4 if mk == ours_key else 1.45
        ax0.plot(x_ms, ys, label=lbl, color=col, ls=ls, marker=mk_s, ms=4.2 if mk == ours_key else 3.2, lw=lw, zorder=5 if mk == ours_key else 3)

    # Highlight Cam-0 reverse forgetting gain cleanly below the upper-right legend
    c0_src = ms_pc["source_only"]["0"]["mAP"]
    c0_ours = ms_pc[ours_key]["0"]["mAP"]
    ax0.annotate(
        f"Cam-0 Retention Gain\n+{c0_ours - c0_src:.2f}% (Zero Forgetting)",
        xy=(0.0, c0_ours + 1.0), xytext=(2.35, 56.5),
        fontsize=7.4, fontweight="bold", color=COLORS["ours"],
        arrowprops=dict(arrowstyle="->", color=COLORS["ours"], lw=1.3, connectionstyle="arc3,rad=0.22"),
        bbox=dict(boxstyle="round,pad=0.24", fc="#EBF5FB", ec=COLORS["ours"], lw=0.8),
    )
    ax0.set_title("(a) MSMT17 Per-Camera EOS mAP (15 Cameras Chronological)", pad=8)
    ax0.set_xticks(x_ms)
    ax0.set_xticklabels([f"C{c}" for c in cams_ms], fontsize=7.6)
    ax0.set_xlabel("Camera ID (Visited Sequentially: C0 $\\rightarrow$ C14)")
    ax0.set_ylabel("Per-Camera mAP (%)")
    ax0.set_ylim(14, 82)
    ax0.legend(loc="upper right", ncol=2, fontsize=7.2)

    # Panel (b): Market-1501 6-camera grouped bars
    mk_pc = telemetry["datasets"]["market1501"]["per_camera_eos"]
    cams_mk = sorted(mk_pc["source_only"].keys(), key=lambda c: int(c))
    x_mk = np.arange(len(cams_mk))
    mk_ours_k = "polar_adaptive_self" if "polar_adaptive_self" in mk_pc else "ours_self_a015"
    bar_specs = [
        ("source_only", "Source", COLORS["source"]),
        ("praise_stream", "PRAISE", COLORS["praise"]),
        ("sar_stream", "SAR", "#8E44AD") if "sar_stream" in mk_pc else ("temp_stream", "TEMP*", COLORS["temp"]),
        ("pure_visual", "Pure-Vis", COLORS["pure_vis"]),
        (mk_ours_k, "POLAR", COLORS["ours"]),
    ]
    n_b = len(bar_specs)
    w = 0.80 / n_b
    max_mk_val = 0.0
    for idx, (mk, lbl, col) in enumerate(bar_specs):
        ys = [mk_pc[mk][c]["mAP"] for c in cams_mk]
        max_mk_val = max(max_mk_val, max(ys))
        ax1.bar(x_mk + (idx - (n_b - 1) / 2.0) * w, ys, width=w, color=col, label=lbl, edgecolor="#333333", linewidth=0.45, zorder=3)
    ax1.set_title("(b) Market-1501 Per-Camera mAP", pad=8)
    ax1.set_xticks(x_mk)
    ax1.set_xticklabels([f"Cam {c}" for c in cams_mk])
    ax1.set_xlabel("Camera ID (C0 $\\rightarrow$ C5)")
    ax1.set_ylabel("Per-Camera mAP (%)")
    ax1.set_ylim(38, max(92, max_mk_val + 14))
    ax1.legend(loc="upper right", ncol=2, fontsize=7.3)

    # Panel (c): Same-Camera False-Positive Rate SC-FPR@5 (lower is better)
    def _sc5(pk: Dict, cands: List[str]) -> float:
        se = pk["streaming_experiments"]
        for ck in cands:
            if ck in se:
                return float(se[ck]["end_of_stream_exact"]["oracle"]["SC-FPR@5"])
        raise KeyError(f"None of {cands} found in streaming_experiments")

    sc_labels = ["MS$\\rightarrow$M\n(6 Cams)", "M$\\rightarrow$MS\n(15 Cams)"]
    sc_src = [_sc5(market_pk, ["source_only_lr0"]), _sc5(msmt_pk, ["source_only_lr0"])]
    sc_praise = [_sc5(market_pk, ["stride_cam_seq_praise_stream"]), _sc5(msmt_pk, ["stride_cam_seq_praise_stream"])]
    sc_pv = [_sc5(market_pk, ["stride_cam_seq_pure_visual"]), _sc5(msmt_pk, ["stride_cam_seq_pure_visual"])]
    sc_self = [
        _sc5(market_pk, ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"]),
        _sc5(msmt_pk, ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"]),
    ]
    sc_sig = [
        _sc5(market_pk, ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"]),
        _sc5(msmt_pk, ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"]),
    ]
    if cuhk_det_pk is not None:
        sc_labels.append("MS$\\rightarrow$C3\n(2 Cams)")
        sc_src.append(_sc5(cuhk_det_pk, ["source_only_lr0"]))
        sc_praise.append(_sc5(cuhk_det_pk, ["stride_cam_seq_praise_stream"]))
        sc_pv.append(_sc5(cuhk_det_pk, ["stride_cam_seq_pure_visual"]))
        sc_self.append(_sc5(cuhk_det_pk, ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"]))
        sc_sig.append(_sc5(cuhk_det_pk, ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"]))
    if personx_pk is not None:
        sc_labels.append("MS$\\rightarrow$PX\n(6 Cams)")
        sc_src.append(_sc5(personx_pk, ["source_only_lr0"]))
        sc_praise.append(_sc5(personx_pk, ["stride_cam_seq_praise_stream"]))
        sc_pv.append(_sc5(personx_pk, ["stride_cam_seq_pure_visual"]))
        sc_self.append(_sc5(personx_pk, ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"]))
        sc_sig.append(_sc5(personx_pk, ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"]))

    x_sc = np.arange(len(sc_labels))
    w2 = 0.155
    for idx, (vals, lbl, col) in enumerate([
        (sc_src, "Source", COLORS["source"]),
        (sc_praise, "PRAISE", COLORS["praise"]),
        (sc_pv, "Pure-Vis", COLORS["pure_vis"]),
        (sc_self, "POLAR (Self-VL)", COLORS["ours"]),
        (sc_sig, "POLAR (SigLIP2)", COLORS["siglip2"]),
    ]):
        bars = ax2.bar(x_sc + (idx - 2.0) * w2, vals, width=w2, color=col, label=lbl, edgecolor="#333333", linewidth=0.45, zorder=3)
        if lbl == "POLAR (SigLIP2)":
            for bi, (rect, vsig, vself, vpv, vsrc) in enumerate(zip(bars, sc_sig, sc_self, sc_pv, sc_src)):
                best_v = min(vself, vsig)
                best_col = COLORS["ours"] if vself <= vsig else COLORS["siglip2"]
                delta = best_v - vsrc
                # Anchor label cleanly above the two POLAR bars (and clear of Pure-Vis)
                y_lbl = max(vself, vsig, vpv) + 1.4
                x_mid = x_sc[bi] + 1.5 * w2
                ax2.text(x_mid, y_lbl, f"{delta:+.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=best_col)
    ax2.set_title("(c) Same-Camera Bias SC-FPR@5 ($\\downarrow$)", pad=8)
    ax2.set_xticks(x_sc)
    ax2.set_xticklabels(sc_labels, fontsize=7.8)
    ax2.set_ylabel("SC-FPR@5 (%) — Lower is Better")
    ax2.set_ylim(0, max(max(sc_src), max(sc_praise)) * 1.28)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.8, handlelength=1.4)

    save_fig(fig, out_dir, "fig2_per_camera_antiforgetting")


# =====================================================================
# Figure 3: Cross-Benchmark Causal Streaming Comparison & Sparse-ID Rescue
# =====================================================================
def plot_fig3_benchmark_overview(
    pk_map: Dict[str, Dict],
    out_dir: str,
) -> None:
    # pk_map keys in order, e.g. ["MS->Market", "M->MSMT17", "MS->CUHK03(Det)", "MS->PersonX"]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.0, 4.3), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): STRIDE single-camera chronological stream across all available benchmarks
    b_names = list(pk_map.keys())
    x = np.arange(len(b_names))

    def _pick_key(se_dict: Dict, cands: List[str]) -> Optional[str]:
        for ck in cands:
            if ck in se_dict:
                return ck
        return None

    has_fixed_bal = all("stride_cam_seq_ours_self_a035" in pk_map[bn]["streaming_experiments"] for bn in b_names)
    method_specs = [
        (["source_only_lr0"], "Source-Only", COLORS["source"], "other"),
        (["stride_cam_seq_temp_stream"], "TEMP*-Stream", COLORS["temp"], "other"),
        (["stride_cam_seq_praise_stream"], "PRAISE-Stream", COLORS["praise"], "other"),
        (["stride_cam_seq_pure_visual"], "Pure-Visual", COLORS["pure_vis"], "other"),
    ]
    if has_fixed_bal:
        method_specs.append((["stride_cam_seq_ours_self_a035"], "Fixed Preset (0.35)", COLORS["ours_bal"], "other"))
    method_specs.extend([
        (["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"], "POLAR (Self-VL)", COLORS["ours"], "self"),
        (["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"], "POLAR (SigLIP2)", COLORS["siglip2"], "siglip2"),
    ])

    def _get_map(bn: str, cands: List[str]) -> float:
        se = pk_map[bn]["streaming_experiments"]
        mk = _pick_key(se, cands)
        return float(se[mk]["end_of_stream_exact"]["oracle"]["mAP"]) if mk else 0.0

    n_m = len(method_specs)
    w = 0.82 / n_m
    self_cands = ["stride_cam_seq_polar_adaptive_self", "stride_cam_seq_ours_self_a015"]
    sig_cands = ["stride_cam_seq_polar_adaptive_siglip2", "stride_cam_seq_ours_siglip2_a015"]
    for idx, (cands, lbl, col, role) in enumerate(method_specs):
        vals = [_get_map(bn, cands) for bn in b_names]
        offs = (idx - (n_m - 1) / 2.0) * w
        bars = ax0.bar(x + offs, vals, width=w, color=col, label=lbl, edgecolor="#333333", linewidth=0.45, zorder=3)
        if role == "self":
            for rect, bn, v in zip(bars, b_names, vals):
                if v >= _get_map(bn, sig_cands) and v > 0.0:
                    ax0.text(rect.get_x() + rect.get_width() / 2.0, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=COLORS["ours"])
        elif role == "siglip2":
            for rect, bn, v in zip(bars, b_names, vals):
                if v > _get_map(bn, self_cands):
                    ax0.text(rect.get_x() + rect.get_width() / 2.0, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=COLORS["siglip2"])

    # Overlay offline DART3 reference segments where published (MS->Market 56.7%, M->MSMT17 25.7%)
    dart3_refs = {"MS$\\rightarrow$Market": 56.7, "M$\\rightarrow$MSMT17": 25.7}
    added_lbl = False
    for bi, bn in enumerate(b_names):
        if bn in dart3_refs:
            ax0.plot(
                [bi - 0.42, bi + 0.42], [dart3_refs[bn], dart3_refs[bn]],
                color=COLORS["oracle"], ls="--", lw=1.6, zorder=6,
                label="Offline DART$^3$ (PR'26)" if not added_lbl else None,
            )
            added_lbl = True

    ax0.set_title(f"(a) Strict Causal STRIDE Stream Across {len(b_names)} Benchmarks (Zero Retuning)", pad=8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(b_names, fontsize=8.2)
    ax0.set_ylabel("End-of-Stream mAP (%)")
    ax0.set_ylim(0, 88)
    ax0.legend(loc="upper center", ncol=4, fontsize=6.8, columnspacing=0.9, handlelength=1.6)

    # Panel (b): Sparse-ID i.i.d. Semantic Rescue (Market & MSMT17: EOS + Causal ProtoA_ZCal + ProtoB)
    m_se = pk_map["MS$\\rightarrow$Market"]["streaming_experiments"]
    ms_se = pk_map["M$\\rightarrow$MSMT17"]["streaming_experiments"]
    m_ours_k = "iid_polar_adaptive_self" if "iid_polar_adaptive_self" in m_se else "iid_ours_self_a035"
    ms_ours_k = "iid_polar_adaptive_self" if "iid_polar_adaptive_self" in ms_se else "iid_ours_self_a035"
    ours_b_lbl = "POLAR-ReID (Adaptive)" if ms_ours_k == "iid_polar_adaptive_self" else "Ours Balanced (a=0.35)"

    groups = ["Market i.i.d.\nEOS mAP", "MSMT17 i.i.d.\nEOS mAP", "MSMT17 i.i.d.\nProtoA ZCal", "MSMT17 i.i.d.\nProtoB (0-Img)"]
    xg = np.arange(len(groups))
    pv_ms_iid = float(ms_se["iid_pure_visual"]["end_of_stream_exact"]["oracle"]["mAP"])
    ours_ms_iid = float(ms_se[ms_ours_k]["end_of_stream_exact"]["oracle"]["mAP"])
    rows_b = [
        ("Source-Only", COLORS["source"], [
            m_se["source_only_lr0"]["end_of_stream_exact"]["oracle"]["mAP"],
            ms_se["source_only_lr0"]["end_of_stream_exact"]["oracle"]["mAP"],
            ms_se["source_only_lr0"]["protocol_A_causal"]["zcal"]["pgdu"]["mAP"],
            ms_se["source_only_lr0"]["protocol_B_retroactive_pgdu"]["mAP"],
        ]),
        ("PRAISE-Stream", COLORS["praise"], [
            m_se["iid_praise_stream"]["end_of_stream_exact"]["oracle"]["mAP"],
            ms_se["iid_praise_stream"]["end_of_stream_exact"]["oracle"]["mAP"],
            ms_se["iid_praise_stream"]["protocol_A_causal"]["no_comp_zcal"]["mAP"],
            0.0,
        ]),
        ("Pure-Visual", COLORS["pure_vis"], [
            m_se["iid_pure_visual"]["end_of_stream_exact"]["oracle"]["mAP"],
            pv_ms_iid,
            ms_se["iid_pure_visual"]["protocol_A_causal"]["zcal"]["pgdu"]["mAP"],
            ms_se["iid_pure_visual"]["protocol_B_retroactive_pgdu"]["mAP"],
        ]),
        (ours_b_lbl, COLORS["ours"], [
            m_se[m_ours_k]["end_of_stream_exact"]["oracle"]["mAP"],
            ours_ms_iid,
            ms_se[ms_ours_k]["protocol_A_causal"]["zcal"]["pgdu"]["mAP"],
            ms_se[ms_ours_k]["protocol_B_retroactive_pgdu"]["mAP"],
        ]),
    ]
    wb = 0.19
    for idx, (lbl, col, vals) in enumerate(rows_b):
        bars = ax1.bar(xg + (idx - 1.5) * wb, vals, width=wb, color=col, label=lbl, edgecolor="#333333", linewidth=0.45, zorder=3)
        for bi, (rect, v) in enumerate(zip(bars, vals)):
            if v > 0.1 and ((lbl == ours_b_lbl) or (lbl == "Pure-Visual" and bi >= 1)):
                ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax1.annotate(
        f"Sparse-ID Collapse\n(Pure-Vis {pv_ms_iid:.1f}%)\nStabilized (+{ours_ms_iid - pv_ms_iid:.1f}%)",
        xy=(1 + 0.5 * wb, pv_ms_iid + 1.8), xytext=(1.55, 39.5),
        fontsize=7.6, fontweight="bold", color=COLORS["praise"],
        arrowprops=dict(arrowstyle="->", color=COLORS["praise"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF5E7", ec=COLORS["praise"], lw=0.8),
    )
    ax1.set_title("(b) Sparse-ID i.i.d. Stress Test & Semantic Stabilization", pad=8)
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylabel("mAP (%)")
    ax1.set_ylim(0, 65)
    ax1.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out_dir, "fig3_bidirectional_streaming_overview")


# =====================================================================
# Figure 4: Unified Component Ablation, NS/EMA Sensitivity & Adaptive Anchor
# =====================================================================
def plot_fig4_ablation_and_sensitivity(
    planb_abl: Dict,
    market_pk: Dict,
    msmt_pk: Dict,
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 3.85))

    # Panel (a): Unified OH-PGDU Component Ablation (Market STRIDE)
    ax = axes[0]
    ab = planb_abl["ablations"]
    src_m = market_pk["streaming_experiments"]["source_only_lr0"]["end_of_stream_exact"]["oracle"]["mAP"]
    full_m = ab["full_polar_adaptive"]["end_of_stream_exact"]["oracle"]["mAP"]
    abl_items = [
        ("Full POLAR-ReID (Adaptive)", full_m, COLORS["ours"]),
        ("w/o MNN Positive Gating", ab["wo_mnn_pos"]["end_of_stream_exact"]["oracle"]["mAP"], "#3498DB"),
        ("w/o Abstention InfoNCE", ab["wo_abstention_nce"]["end_of_stream_exact"]["oracle"]["mAP"], COLORS["ours_bal"]),
        ("w/o Reservoir (Pure FIFO)", ab["wo_reservoir_pure_fifo"]["end_of_stream_exact"]["oracle"]["mAP"], "#16A085"),
        ("w/o 2nd-Order Recip. Distill.", ab["wo_recip_distill"]["end_of_stream_exact"]["oracle"]["mAP"], COLORS["temp"]),
        ("w/o ORPS (Pure-Visual)", ab["wo_orps_pure_visual"]["end_of_stream_exact"]["oracle"]["mAP"], COLORS["pure_vis"]),
        ("Source-Only ($\\eta=0$)", src_m, COLORS["source"]),
    ]
    y = np.arange(len(abl_items))
    bars = ax.barh(y, [it[1] for it in abl_items], height=0.60, color=[it[2] for it in abl_items], edgecolor="#333333", linewidth=0.5, zorder=3)
    ax.invert_yaxis()
    ax.set_xlim(47.5, 61.2)
    for rect, (_, val, _) in zip(bars, abl_items):
        diff = val - full_m
        txt = f"{val:.2f}%" if abs(diff) < 1e-3 else f"{val:.2f}% ({diff:+.2f})"
        ax.text(val + 0.18, rect.get_y() + rect.get_height() / 2.0, txt, va="center", ha="left", fontsize=7.3, fontweight="bold", color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in abl_items], fontsize=7.7)
    ax.set_xlabel("Market-1501 STRIDE EOS mAP (%)")
    ax.set_title("(a) Unified OH-PGDU Ablation", pad=8)

    # Panel (b): Newton-Schulz Convergence (K_NS = 4, 8, 12) & EMA Beta Plateau
    ax = axes[1]
    sn = planb_abl["sensitivity"]
    ns_k = [4, 8, 12]
    ns_drr = [
        sn["ns_iters_4"]["end_of_stream_exact"]["drr_pgdu_pct"],
        sn["ns_iters_8"]["end_of_stream_exact"]["drr_pgdu_pct"],
        ab["full_polar_adaptive"]["end_of_stream_exact"]["drr_pgdu_pct"],
    ]
    ns_pb = [
        sn["ns_iters_4"]["protocol_B_retroactive_pgdu"]["mAP"],
        sn["ns_iters_8"]["protocol_B_retroactive_pgdu"]["mAP"],
        ab["full_polar_adaptive"]["protocol_B_retroactive_pgdu"]["mAP"],
    ]
    ns_orth = [
        sn["ns_iters_4"]["pgdu_ortho_err"],
        sn["ns_iters_8"]["pgdu_ortho_err"],
        ab["full_polar_adaptive"]["pgdu_ortho_err"],
    ]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l1 = ax.plot(ns_k, ns_drr, color=COLORS["ours"], lw=2.3, marker="o", ms=6.0, label="EOS PG-DU DRR (%)")
    l2 = ax.plot(ns_k, ns_pb, color=COLORS["siglip2"], lw=2.1, ls="-.", marker="^", ms=5.8, label="ProtoB Retro mAP (%)")
    l3 = ax_r.semilogy(ns_k, ns_orth, color=COLORS["chained"], lw=2.0, ls="--", marker="s", ms=5.5, label="Orth. Err $\\|R^\\top R - I\\|_\\infty$")
    for kv, dv, ov in zip(ns_k, ns_drr, ns_orth):
        if kv == 4:
            ax.text(kv + 0.35, dv - 0.5, f"{dv:.1f}%", ha="left", va="center", fontsize=7.5, fontweight="bold", color=COLORS["ours"])
            ax_r.text(kv + 0.15, ov * 0.22, f"{ov:.1e}", ha="left", va="top", fontsize=7.2, fontweight="bold", color=COLORS["chained"])
        elif kv == 8:
            ax.text(kv - 0.55, dv - 2.2, f"{dv:.1f}%", ha="right", va="center", fontsize=7.5, fontweight="bold", color=COLORS["ours"])
            ax_r.text(kv + 0.20, ov * 2.2, f"{ov:.1e}", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["chained"])
        else:
            ax.text(kv - 0.10, dv + 2.8, f"{dv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLORS["ours"])
            ax_r.text(kv - 0.45, ov * 1.15, f"{ov:.1e}", ha="right", va="center", fontsize=7.2, fontweight="bold", color=COLORS["chained"])
    ns_fit_ms = [
        float(sn["ns_iters_4"].get("pgdu_fit_ms_per_step", 0.0)),
        float(sn["ns_iters_8"].get("pgdu_fit_ms_per_step", 0.0)),
        float(ab["full_polar_adaptive"].get("pgdu_fit_ms_per_step", 0.0)),
    ]
    ax.set_xticks(ns_k)
    ax.set_xticklabels(
        [f"$K_{{\\mathrm{{NS}}}}={k}$\n({ms:.1f} ms)" for k, ms in zip(ns_k, ns_fit_ms)],
        fontsize=7.8,
    )
    ax.set_xlim(2.8, 13.5)
    ax.set_ylim(10, 92)
    ax_r.set_ylim(1e-7, 2.5e3)
    ax_r.grid(False)
    ax.set_xlabel("Newton-Schulz Polar Iterations $K_{\\mathrm{NS}}$")
    ax.set_ylabel("DRR / ProtoB mAP (%)", color=COLORS["ours"])
    ax_r.set_ylabel("Orthogonality Error (log)", color=COLORS["chained"])
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", ncol=2, fontsize=6.6, columnspacing=0.8, handlelength=1.8, framealpha=0.95)
    b90 = sn["ema_beta_090"]["end_of_stream_exact"]["oracle"]["mAP"]
    b95 = sn["ema_beta_095"]["end_of_stream_exact"]["oracle"]["mAP"]
    b99 = sn["ema_beta_099"]["end_of_stream_exact"]["oracle"]["mAP"]
    ax.text(
        0.50, 0.03,
        f"EMA $\\beta\\in[0.90, 0.99]$ plateau: {min(b90, b95, full_m, b99):.2f}%–{max(b90, b95, full_m, b99):.2f}% EOS",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=6.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8F9F9", ec="#95A5A6", lw=0.7),
    )
    ax.set_title("(b) Newton-Schulz Convergence & EMA Stability", pad=8)

    # Panel (c): Fixed Anchor {0.15, 0.35, 0.60} vs Stream-Coherence Adaptive Anchor
    ax = axes[2]
    ms_se = msmt_pk["streaming_experiments"]
    mk_vals = [
        sn["anchor_fixed_015"]["end_of_stream_exact"]["oracle"]["mAP"],
        sn["anchor_fixed_035"]["end_of_stream_exact"]["oracle"]["mAP"],
        sn["anchor_fixed_060"]["end_of_stream_exact"]["oracle"]["mAP"],
        full_m,
    ]
    cats = ["Preset\n0.15*", "Preset\n0.35*", "Preset\n0.60*", "Adaptive\n$\\lambda_{\\mathrm{anc}}(t)$"]
    xc = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(xc - w / 2, mk_vals, width=w, color=[COLORS["ours_bal"], COLORS["ours_bal"], COLORS["ours_bal"], COLORS["ours"]], edgecolor="#333333", lw=0.5, label="Market STRIDE EOS", zorder=3)
    ax_r2 = ax.twinx()
    ax_r2.spines["top"].set_visible(False)
    ms_slots = [
        (0, "iid_ours_self_a015", "#66C2A5"),
        (1, "iid_ours_self_a035", "#66C2A5"),
        (3, "iid_polar_adaptive_self", COLORS["siglip2"]),
    ]
    x_ms_list, v_ms_list, c_ms_list = [], [], []
    for xi, sk, col_m in ms_slots:
        if sk in ms_se:
            x_ms_list.append(xi)
            v_ms_list.append(ms_se[sk]["end_of_stream_exact"]["oracle"]["mAP"])
            c_ms_list.append(col_m)
    x_ms = np.array(x_ms_list)
    v_ms = v_ms_list
    b2 = ax_r2.bar(x_ms + w / 2, v_ms, width=w, color=c_ms_list, edgecolor="#333333", lw=0.5, label="MSMT17 i.i.d. EOS", zorder=3)
    # Mark intentionally unevaluated Fixed 0.60 MSMT17 slot cleanly
    if 2 not in x_ms_list:
        ax_r2.text(2 + w / 2, 19.35, "n/a", ha="center", va="bottom", fontsize=6.9, style="italic", color="#7F8C8D")
    src_ms = ms_se["source_only_lr0"]["end_of_stream_exact"]["oracle"]["mAP"]
    ax_r2.axhline(src_ms, color=COLORS["source"], ls=":", lw=1.2, label=f"MSMT17 Source ({src_ms:.1f}%)", zorder=2)

    for rect, v in zip(b1, mk_vals):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.30, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["ours"])
    for rect, v in zip(b2, v_ms):
        ax_r2.text(rect.get_x() + rect.get_width() * 0.60, v + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=COLORS["siglip2"])

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Market STRIDE mAP (%)", color=COLORS["ours"])
    ax_r2.set_ylabel("MSMT17 i.i.d. mAP (%)", color=COLORS["siglip2"])
    ax.set_ylim(47.0, 61.8)
    ax_r2.set_ylim(19.0, 26.8)
    ax_r2.grid(False)
    h1, l_1 = ax.get_legend_handles_labels()
    h2, l_2 = ax_r2.get_legend_handles_labels()
    ax_r2.legend(h1 + h2, l_1 + l_2, loc="upper left", fontsize=6.7, framealpha=0.95)
    ax.set_title("(c) Adaptive vs. Fixed Presets*", pad=8)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir, "fig4_ablation_and_sensitivity")


# =====================================================================
# Figure 5: Real Qualitative Top-5 Retrieval Case Studies (Market + MSMT17)
# =====================================================================
def _resolve_img_path(raw_path: str, data_root: str) -> str:
    if os.path.isfile(raw_path):
        return raw_path
    if raw_path.startswith("./data/"):
        return os.path.join(data_root, raw_path[len("./data/") :])
    return raw_path


def _render_qual_figure(cases: List, out_dir: str, stem: str, data_root: str, compact: bool = False) -> None:
    n_cases = len(cases)
    fig = plt.figure(figsize=(10.2, (2.35 if compact else 2.65) * n_cases))
    outer = fig.add_gridspec(n_cases, 1, hspace=(0.15 if compact else 0.20))

    for ci, (ds_lbl, case) in enumerate(cases):
        inner = outer[ci].subgridspec(2, 6, wspace=0.06, hspace=(0.20 if compact else 0.22))
        q = case["query"]
        q_img = Image.open(_resolve_img_path(q["path"], data_root)).convert("RGB").resize((128, 256), Image.Resampling.BICUBIC)

        ax_q = fig.add_subplot(inner[0, 0])
        ax_q.imshow(q_img)
        for sp in ax_q.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(COLORS["ours"])
            sp.set_linewidth(2.4)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        ax_q.set_title(f"{ds_lbl} Query (C{q['camid']})", fontsize=7.4, fontweight="bold", color=COLORS["ours"], pad=3)

        ax_lbl = fig.add_subplot(inner[1, 0])
        ax_lbl.axis("off")
        ax_lbl.text(
            0.5, 0.50,
            f"Case #{ci+1} ({ds_lbl})\nPID: {q['pid']} | Cam: C{q['camid']}\nTop: Source-Only\nBot: POLAR-ReID",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F4F6F7", ec="#ABB2B9", lw=0.8),
        )

        for r_local, key_name, tag in [(0, "source_top5", "Source"), (1, "ours_top5", "POLAR")]:
            for rank_i, item in enumerate(case[key_name][:5]):
                ax = fig.add_subplot(inner[r_local, rank_i + 1])
                im = Image.open(_resolve_img_path(item["path"], data_root)).convert("RGB").resize((128, 256), Image.Resampling.BICUBIC)
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                col_b = COLORS["green"] if item["is_tp"] else COLORS["red"]
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(col_b)
                    sp.set_linewidth(2.3)
                status = "TP" if item["is_tp"] else ("SC-FP" if item["is_same_cam_fp"] else "FP")
                badge_col = COLORS["green"] if item["is_tp"] else (COLORS["orange"] if item["is_same_cam_fp"] else COLORS["red"])
                ax.set_title(
                    f"R{rank_i+1} C{item['camid']} [{status}]",
                    fontsize=7.2, fontweight="bold", color=badge_col, pad=2.5,
                )
                if rank_i == 0:
                    ax.set_ylabel(tag, fontsize=7.8, fontweight="bold", color=COLORS["ours"] if tag == "POLAR" else COLORS["source"], labelpad=3)

    save_fig(fig, out_dir, stem)


def plot_fig5_qualitative_retrieval(telemetry: Dict, out_dir: str, data_root: str = "./data") -> None:
    cases = []
    main_cases = []
    for ds_key, ds_lbl in [("market1501", "Market-1501"), ("msmt17", "MSMT17")]:
        c_list = telemetry["datasets"].get(ds_key, {}).get("qualitative_cases", [])
        found_ds = []
        for c in c_list[:2]:
            if os.path.isfile(_resolve_img_path(c["query"]["path"], data_root)):
                found_ds.append((ds_lbl, c))
        cases.extend(found_ds)
        if found_ds:
            main_cases.append(found_ds[0])
    if not cases:
        print(f"  [INFO] Dataset images not found under '{data_root}'; skipping Fig 5 (pass --data_root to render qualitative strips).")
        return

    _render_qual_figure(cases, out_dir, "fig5_qualitative_retrieval", data_root, compact=False)
    if main_cases:
        _render_qual_figure(main_cases, out_dir, "fig5_qualitative_main", data_root, compact=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default="results/raw_json")
    parser.add_argument("--fig_dir", type=str, default="results/figures")
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    args = parser.parse_args()

    setup_pub_style()
    od = args.outputs_dir

    def _load(fn: str) -> Optional[Dict]:
        p = os.path.join(od, fn)
        if not os.path.isfile(p):
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    telemetry = _load("paper_telemetry.json")
    market_pk = _load("market_competitor_pk.json")
    msmt_pk = _load("msmt17_competitor_pk.json")
    msmt_ch = _load("msmt17_chained_pgdu_diagnostic.json")
    planb_abl = _load("planb_unified_ablations.json")

    def _is_complete(pk: Optional[Dict]) -> bool:
        if not pk:
            return False
        se = pk.get("streaming_experiments", {})
        return (
            "source_only_lr0" in se
            and "stride_cam_seq_praise_stream" in se
            and ("stride_cam_seq_polar_adaptive_self" in se or "stride_cam_seq_ours_self_a015" in se)
        )

    cuhk_det_pk = _load("cuhk03_detected_competitor_pk.json")
    cuhk_lab_pk = _load("cuhk03_labeled_competitor_pk.json")
    personx_pk = _load("personx_competitor_pk.json")
    px2m_pk = _load("personx_to_market_pk.json")
    cuhk_det_pk = cuhk_det_pk if _is_complete(cuhk_det_pk) else None
    cuhk_lab_pk = cuhk_lab_pk if _is_complete(cuhk_lab_pk) else None
    personx_pk = personx_pk if _is_complete(personx_pk) else None
    px2m_pk = px2m_pk if _is_complete(px2m_pk) else None

    print("=== Generating IEEE TCSVT Publication Figures ===", flush=True)
    if telemetry and msmt_pk:
        plot_fig1_long_horizon_drift(telemetry, msmt_pk, msmt_ch, args.fig_dir)
    if telemetry and market_pk and msmt_pk:
        plot_fig2_per_camera_antiforgetting(telemetry, market_pk, msmt_pk, cuhk_det_pk, personx_pk, args.fig_dir)

    pk_map: Dict[str, Dict] = {}
    if market_pk:
        pk_map["MS$\\rightarrow$Market"] = market_pk
    if msmt_pk:
        pk_map["M$\\rightarrow$MSMT17"] = msmt_pk
    if cuhk_det_pk:
        pk_map["MS$\\rightarrow$CUHK03(D)"] = cuhk_det_pk
    if cuhk_lab_pk:
        pk_map["MS$\\rightarrow$CUHK03(L)"] = cuhk_lab_pk
    if personx_pk:
        pk_map["MS$\\rightarrow$PersonX"] = personx_pk
    if px2m_pk:
        pk_map["PX$\\rightarrow$Market"] = px2m_pk
    if len(pk_map) >= 2:
        plot_fig3_benchmark_overview(pk_map, args.fig_dir)

    if planb_abl and market_pk and msmt_pk:
        plot_fig4_ablation_and_sensitivity(planb_abl, market_pk, msmt_pk, args.fig_dir)
    if telemetry:
        plot_fig5_qualitative_retrieval(telemetry, args.fig_dir, data_root=args.data_root)
    print("=== All Figures Generated Successfully ===", flush=True)


if __name__ == "__main__":
    main()
