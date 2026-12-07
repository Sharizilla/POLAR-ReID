"""Generate the POLAR-ReID IEEE TCSVT vector architecture schematic (fig0_architecture.pdf/.png)
with orthogonal gutter routing (zero crossing arrows over boxes or pills)."""
from __future__ import annotations

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#2C3E50", title_col="#1B2631", lw=1.25, radius=0.012, title_size=8.3, body_size=7.1):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.005,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_col, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_size, color="#2C3E50", linespacing=1.26, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_col, linespacing=1.25, zorder=4)


def draw_arrow(ax, x0, y0, x1, y1, col="#34495E", lw=1.4, ls="-", rad=0.0, label="", lx=None, ly=None):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.0",
        connectionstyle=f"arc3,rad={rad}",
        color=col, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = (x0 + x1) / 2 if lx is None else lx
        ty = (y0 + y1) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=7.0, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.5, alpha=0.96), zorder=6)


def draw_ortho_arrow(ax, pts, col="#34495E", lw=1.5, ls="-", label="", lx=None, ly=None):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls, solid_joinstyle="round", zorder=5)
    draw_arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col=col, lw=lw, ls=ls)
    if label and lx is not None and ly is not None:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=7.0, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.6, alpha=0.98), zorder=6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="./results/figures")
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(13.8, 5.75))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.65)
    ax.axis("off")

    stages = [
        (0.012, 0.068, 0.228, 0.495, "Input & Dual-State Backbone", "#F8F9F9", "#5D6D7E"),
        (0.265, 0.342, 0.355, 0.221, "Module 1 (ORPS): Color-Protected Semantic Referee", "#EAFAF1", "#1E8449"),
        (0.265, 0.068, 0.355, 0.222, "Module 2 (UG-SSA): Uncertainty-Gated Streaming TTA", "#EBF5FB", "#0072B2"),
        (0.648, 0.068, 0.340, 0.495, "Module 3 (OH-PGDU): O(1) Polar Unification", "#FEF5E7", "#D35400"),
    ]
    for sx, sy, sw, sh, stitle, sfc, sec in stages:
        p = FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.004,rounding_size=0.014", facecolor=sfc, edgecolor=sec, linewidth=1.25, linestyle="--", zorder=1)
        ax.add_patch(p)
        tx = sx + sw * 0.475 if "Module 3" in stitle else sx + sw / 2
        ax.text(tx, sy + sh - 0.002, stitle, ha="center", va="center", fontsize=7.55, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.20", fc=sec, ec="none"), zorder=6)

    draw_box(ax, 0.028, 0.430, 0.196, 0.100, "Causal Video Stream $\\mathcal{B}_t$", "Single-Cam STRIDE / i.i.d.\n(incl. junk $\\mathrm{pid}=-1$; 0 raw imgs kept)", fc="#FFFFFF", ec="#566573")
    draw_box(ax, 0.028, 0.262, 0.196, 0.125, "Dual-State Visual Backbone", "LoRA-Last6 (ViT) / Conv-LoRA (R50)\nSwitch $\\alpha\\in\\{0,1\\}$: free $\\phi_0$ & $\\phi_t$\n221K params (0.84 MB, 0 extra VRAM)", fc="#FFFFFF", ec="#2874A6", title_col="#1B4F72")
    draw_box(ax, 0.028, 0.092, 0.196, 0.115, "Frozen eval() BNNeck", "Centered isotropic hypersphere\nBlocks single-cam BN bias\nOutputs paired $(z_0, z_t)$", fc="#F2F4F4", ec="#5D6D7E")
    draw_arrow(ax, 0.126, 0.430, 0.126, 0.387, col="#34495E")
    draw_arrow(ax, 0.126, 0.262, 0.126, 0.207, col="#34495E")

    draw_box(ax, 0.280, 0.436, 0.155, 0.096, "Frozen VL Readout", "Self-VL (0 ms, VLM)\nor SigLIP2-NaFlex\n(3-Strip Part, CNN)", fc="#FFFFFF", ec="#1E8449", title_col="#145A32")
    draw_box(ax, 0.452, 0.436, 0.153, 0.096, "Color-Protected $W_{\\mathrm{orth}}$", "$(I-V_c V_c^\\top)\\Sigma_{\\mathrm{dom}}(I-V_c V_c^\\top)$\nColor ret. $\\rho_{\\mathrm{color}}=1.000$", fc="#FFFFFF", ec="#1E8449", title_col="#145A32")
    draw_box(ax, 0.280, 0.356, 0.325, 0.058, "Dual-View Stability & Attribute Simplex $\\alpha^{(0)}(x_i)$", "8 slots (32 attrs); rejects blurry pairs; flags Top-12% SC-FPs", fc="#FFFFFF", ec="#1E8449", title_col="#145A32", title_size=7.6, body_size=6.8)
    draw_ortho_arrow(ax, [(0.224, 0.340), (0.250, 0.340), (0.250, 0.484), (0.280, 0.484)], col="#1E8449", label="pre-BN VL", lx=0.250, ly=0.412)
    draw_arrow(ax, 0.435, 0.484, 0.452, 0.484, col="#1E8449")
    draw_arrow(ax, 0.357, 0.436, 0.357, 0.414, col="#1E8449")
    draw_arrow(ax, 0.528, 0.436, 0.528, 0.414, col="#1E8449")

    draw_box(ax, 0.280, 0.174, 0.155, 0.090, "Image-Free Dual Queue", "FIFO + Vitter Reservoir\n($Q=2048$, 29.3 MiB*, 0 imgs)\nCanonical $z_\\tau^{\\mathrm{canon}}$", fc="#FFFFFF", ec="#0072B2", title_col="#154360")
    draw_box(ax, 0.452, 0.174, 0.153, 0.090, "2nd-Order k-Recip.", "MNN + ORPS Semantic\nSoft-Target Distill.\n+ EMA Teacher (0.84 MB)", fc="#FFFFFF", ec="#0072B2", title_col="#154360")
    draw_box(ax, 0.280, 0.082, 0.325, 0.068, "Abstention InfoNCE + Adaptive Anchor $\\lambda_{\\mathrm{anc}}(t)$", "Masks non-hard Top-$K_c$; $\\phi_0$-cohesion $\\bar{\\rho}_0(t)$ auto-scales anchor & L2-SP", fc="#FFFFFF", ec="#0072B2", title_col="#154360", title_size=7.4, body_size=6.65)
    draw_ortho_arrow(ax, [(0.224, 0.150), (0.252, 0.150), (0.252, 0.219), (0.280, 0.219)], col="#0072B2", label="$z_t$", lx=0.252, ly=0.186)
    draw_arrow(ax, 0.528, 0.356, 0.528, 0.264, col="#1E8449", label="Gate / Conf.", lx=0.528, ly=0.317)
    draw_arrow(ax, 0.435, 0.219, 0.452, 0.219, col="#0072B2")
    draw_arrow(ax, 0.357, 0.174, 0.357, 0.150, col="#0072B2")
    draw_arrow(ax, 0.528, 0.174, 0.528, 0.150, col="#0072B2")
    draw_ortho_arrow(ax, [(0.280, 0.105), (0.248, 0.105), (0.248, 0.042), (0.005, 0.042), (0.005, 0.325), (0.028, 0.325)], col="#C0392B", ls="--", label="$\\nabla_\\phi$ (LoRA only)", lx=0.125, ly=0.042)

    draw_box(ax, 0.663, 0.422, 0.302, 0.110, "Exact Paired EMA Moments ($0 \\rightarrow t$)", "Reads paired $(Z_0, Z_t)$ on same batch $\\mathcal{B}_t$ ($\\delta_{\\mathrm{pop}}\\equiv 0$)\nUpdates $\\mu_0, \\mu_t, s_{0\\to t}, C_{0\\to t}=\\mathrm{EMA}(\\frac{1}{B}Z_t^\\top Z_0)-\\mu_t\\mu_0^\\top$", fc="#FFFFFF", ec="#D35400", title_col="#873600", body_size=6.55)
    draw_box(ax, 0.663, 0.275, 0.302, 0.110, "12-Step Newton-Schulz Polar Decomp.", "$R_{0\\to t} = \\mathrm{Polar}(C_{0\\to t} + \\lambda_r I) \\in O(d)$ (6.4 ms; 7.7 ms total)\nOne-Hop $O(1)$ error (vs. Chained $O(\\sqrt{T})$ divergence)", fc="#FFFFFF", ec="#D35400", title_col="#873600", body_size=6.65)
    draw_box(ax, 0.663, 0.088, 0.144, 0.146, "Proto A: Causal\nQuery Transport", "Single-hop $Q_0 \\mapsto \\hat{Q}_t$\n+ Bayesian tangent\nresidual ($\\alpha^{(0)}$)\nMatches live $\\mathcal{B}_t$", fc="#FFFFFF", ec="#BA4A00", title_col="#873600", title_size=7.6, body_size=6.7)
    draw_box(ax, 0.821, 0.088, 0.144, 0.146, "Proto B & Queue\nCanonical Pullback", "Pull $z_\\tau \\mapsto z_\\tau^{\\mathrm{canon}}$\nvia $T_{0\\to\\tau}^{-1}$; map\nforward once at $t$\n(0 raw images)", fc="#FFFFFF", ec="#BA4A00", title_col="#873600", title_size=7.6, body_size=6.7)

    draw_ortho_arrow(ax, [(0.126, 0.092), (0.126, 0.076), (0.005, 0.076), (0.005, 0.610), (0.980, 0.610), (0.980, 0.477), (0.965, 0.477)], col="#D35400", label="Paired Anchor Stream $(z_0, z_t)$: Zero Population Shift ($\\delta_{\\mathrm{pop}}\\equiv 0$)", lx=0.48, ly=0.610)
    draw_ortho_arrow(ax, [(0.605, 0.385), (0.634, 0.385), (0.634, 0.477), (0.663, 0.477)], col="#1E8449", ls=":", label="$\\alpha^{(0)}$", lx=0.634, ly=0.430)
    draw_arrow(ax, 0.814, 0.422, 0.814, 0.385, col="#D35400")
    draw_arrow(ax, 0.735, 0.275, 0.735, 0.234, col="#D35400")
    draw_arrow(ax, 0.893, 0.275, 0.893, 0.234, col="#D35400")
    draw_ortho_arrow(ax, [(0.893, 0.088), (0.893, 0.025), (0.357, 0.025), (0.357, 0.082)], col="#0072B2", ls=":", label="1-Hop Canonical Queue Sync ($T_{0\\to t}^{\\mathrm{lin}}$ / $T_{0\\to t}^{-1}$, Zero Raw Images)", lx=0.635, ly=0.025)

    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig0_architecture.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved fig0_architecture.(pdf|png) -> {args.out_dir}")


if __name__ == "__main__":
    main()
