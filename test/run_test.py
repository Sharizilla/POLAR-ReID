"""Unified Evaluation & Paper Reproduction Entry Point for POLAR-ReID (Tables I–VII, S-I–S-VIII & Figs. 1–5).

Reviewer Quickstart (Two Ways to Run):
    1. Edit `USER_CONFIG` below in your IDE and click Run (`python test/run_test.py`).
    2. Or override any parameter from the terminal:
       python test/run_test.py --task quick_verify --data_root ./data
       python test/run_test.py --task table1_clip --dataset market1501 --data_root ./data
       python test/run_test.py --task table3_cnn --dataset market1501 --data_root ./data
       python test/run_test.py --task table5_ablations --data_root ./data
       python test/run_test.py --task table6_robustness --dataset market1501 --data_root ./data
       python test/run_test.py --task table7_efficiency --data_root ./data
       python test/run_test.py --task supp_plugandplay --dataset market1501 --data_root ./data
       python test/run_test.py --task telemetry --dataset market1501 --data_root ./data
       python test/run_test.py --task all --data_root ./data

Pretrained source checkpoints are downloaded automatically from Hugging Face Hub (`Sanicee/POLAR-ReID`)
via `--ckpt auto:<preset>` (or loaded locally from `./checkpoints` / `REID_CKPT_DIR`).
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# =============================================================================
# USER CONFIG — Edit here and run `python test/run_test.py` directly.
# =============================================================================
USER_CONFIG = {
    # Available tasks:
    #   "quick_verify"     : Zero-GPU instant check (verify datasets + audit 19 JSONs + render Figs. 1-5)
    #   "table1_clip"      : CLIP-ReID ViT-B/16 benchmarks (all 5 competitors + Unified Adaptive POLAR-ReID)
    #   "table3_cnn"       : Pure-Visual CNN 120-epoch ResNet-50-IBN-a (or resnet50_bot) cross-backbone
    #   "table5_ablations" : Unified OH-PGDU 19-run (7 ablations + 8 sensitivity + 4 edge B/Q)
    #   "table6_robustness": Reverse camera order (Market/MSMT17) + 3-Seed Market i.i.d.
    #   "table7_efficiency": Exact CUDA peak VRAM, ms/img & FPS across all methods
    #   "supp_plugandplay" : Table S-VII VLM-free Stage-1 OH-PGDU on external TEMP*/SAR baselines
    #   "telemetry"        : Drift trajectories, per-camera EOS (incl. SAR) & qualitative cases
    #   "orps_diag"        : Zero-shot ORPS color-retention, Top-10% FP purity & STRIDE/i.i.d. TP density
    #   "figures"          : Regenerate Fig. 1 (architecture) + Figs. 2-5 & Fig. S-1 from JSONs
    #   "audit"            : Verify all JSONs (0 NaN, lr=0 identity) and print tables
    #   "all"              : Full end-to-end reproduction of every paper table & figure
    "task": "quick_verify",
    "dataset": "market1501",          # "market1501" | "msmt17" | "cuhk03_detected" | "cuhk03_labeled" | "personx" | "personx_to_market" | "all"
    "arch": "resnet50_ibn_a",         # Used by table3_cnn: "resnet50_ibn_a" | "resnet50_bot"
    "data_root": os.environ.get("REID_DATA_ROOT", "./data"),
    "ckpt": "",                       # Empty -> auto-select matched source checkpoint from HF Hub
    "method": "all",                  # Passed to table1_clip / table3_cnn ("all" or comma-separated)
    "stream": "both",                 # "stride_cam_seq" | "iid" | "both"
    "out_dir": "results/raw_json",
    "fig_dir": "results/figures",
    "seed": 42,
    "skip_siglip2": False,
    "run_chained": False,             # Used by table1_clip (PersonX Table IV) & table3_cnn (MSMT17 2048-D)
    "resume": True,
}

# Default (target_dataset, source_ckpt_preset, output_json_filename) for all 6 CLIP-ReID transfer pairs
CLIP_TRANSFER_PRESETS: Dict[str, Tuple[str, str, str]] = {
    "market1501": ("market1501", "auto:msmt17_clipreid", "market_competitor_pk.json"),
    "msmt17": ("msmt17", "auto:market1501_clipreid", "msmt17_competitor_pk.json"),
    "cuhk03_detected": ("cuhk03_detected", "auto:msmt17_clipreid", "cuhk03_detected_competitor_pk.json"),
    "cuhk03_labeled": ("cuhk03_labeled", "auto:msmt17_clipreid", "cuhk03_labeled_competitor_pk.json"),
    "personx": ("personx", "auto:msmt17_clipreid", "personx_competitor_pk.json"),
    "personx_to_market": ("market1501", "auto:personx_clipreid", "personx_to_market_pk.json"),
}


def _run_py(rel_script: str, cli_args: List[str]) -> None:
    cmd = [sys.executable, os.path.join(REPO_ROOT, rel_script)] + cli_args
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_table1_clip(args) -> None:
    keys = list(CLIP_TRANSFER_PRESETS.keys()) if args.dataset == "all" else [args.dataset]
    for k in keys:
        if k not in CLIP_TRANSFER_PRESETS:
            raise ValueError(f"Unknown CLIP transfer preset '{k}'. Choices: {list(CLIP_TRANSFER_PRESETS.keys()) + ['all']}")
        ds_name, default_ckpt, out_fn = CLIP_TRANSFER_PRESETS[k]
        ckpt = args.ckpt if (args.ckpt and args.dataset != "all") else default_ckpt
        # Include fixed-anchor presets (Fig. 4c) & adaptive Pure-Visual decoupling on MSMT17 during full reproduction
        method_arg = (
            "all,ours_self_a015,ours_self_a035,pure_visual_adaptive"
            if (args.dataset == "all" and k == "msmt17" and args.method == "all")
            else args.method
        )
        cli = [
            "--dataset", ds_name, "--data_root", args.data_root, "--ckpt", ckpt,
            "--method", method_arg, "--stream", args.stream, "--seed", str(args.seed),
            "--out", os.path.join(args.out_dir, out_fn),
        ]
        if args.run_chained or (args.dataset == "all" and k == "personx"):
            cli.append("--run_chained")
        if args.skip_siglip2:
            cli.append("--skip_siglip2")
        if args.resume:
            cli.append("--resume")
        _run_py("test/run_benchmark.py", cli)


def run_table3_cnn(args) -> None:
    targets = ["market1501", "msmt17"] if args.dataset == "all" else [args.dataset]
    for t in targets:
        if t not in ("market1501", "msmt17"):
            raise ValueError("table3_cnn supports --dataset market1501 | msmt17 | all")
        if args.ckpt and args.dataset != "all":
            ckpt = args.ckpt
        else:
            src = "msmt17" if t == "market1501" else "market1501"
            ckpt = f"auto:{src}_{args.arch}"
        cli = [
            "--dataset", t, "--arch", args.arch, "--data_root", args.data_root,
            "--ckpt", ckpt, "--method", args.method, "--stream", args.stream,
            "--seed", str(args.seed), "--out", os.path.join(args.out_dir, f"{args.arch}_{t}_pk.json"),
        ]
        if args.run_chained or (args.dataset == "all" and t == "msmt17"):
            cli.append("--run_chained")
        if args.resume:
            cli.append("--resume")
        _run_py("test/run_resnet50_pk.py", cli)


def run_aux_suite(suite_str: str, args) -> None:
    ds_arg = "market1501,msmt17" if args.dataset == "all" else args.dataset
    cli = ["--suite", suite_str, "--datasets", ds_arg, "--data_root", args.data_root, "--out_dir", args.out_dir]
    if args.skip_siglip2:
        cli.append("--skip_siglip2")
    if args.resume:
        cli.append("--resume")
    _run_py("test/run_ablations_and_robustness.py", cli)


def _is_default_raw_json_dir(out_dir: str) -> bool:
    return os.path.abspath(out_dir) == os.path.abspath(os.path.join(REPO_ROOT, "results/raw_json"))


def run_telemetry(args) -> None:
    ds_arg = "market1501,msmt17" if args.dataset == "all" else args.dataset
    cli = [
        "--data_root", args.data_root, "--datasets", ds_arg,
        "--out", os.path.join(args.out_dir, "paper_telemetry.json"),
    ]
    if args.resume:
        cli.append("--resume")
    _run_py("test/run_telemetry.py", cli)


def run_orps_diag(args) -> None:
    preset_key = "msmt17" if args.dataset == "all" else args.dataset
    ds_name, default_ckpt, _ = CLIP_TRANSFER_PRESETS.get(preset_key, (preset_key, "auto:market1501_clipreid", ""))
    ckpt = args.ckpt if (args.ckpt and args.dataset != "all") else default_ckpt
    out_path = (
        os.path.join(os.path.dirname(os.path.abspath(args.out_dir)), "orps_diagnostics_out.json")
        if _is_default_raw_json_dir(args.out_dir)
        else os.path.join(args.out_dir, "orps_diagnostics_out.json")
    )
    cli = [
        "--dataset", ds_name, "--data_root", args.data_root, "--ckpt", ckpt,
        "--seed", str(args.seed), "--out", out_path,
    ]
    if args.skip_siglip2:
        cli.append("--skip_siglip2")
    if args.resume:
        cli.append("--resume")
    _run_py("scripts/run_orps_diagnostics.py", cli)


def run_figures(args) -> None:
    _run_py("scripts/draw_architecture_fig.py", ["--out_dir", args.fig_dir])
    _run_py("scripts/plot_figures.py", [
        "--outputs_dir", args.out_dir, "--fig_dir", args.fig_dir, "--data_root", args.data_root,
    ])


def run_audit(args, write_markdown: Optional[str] = None) -> None:
    cli = ["--outputs_dir", args.out_dir]
    if write_markdown:
        cli.extend(["--write_markdown", write_markdown])
    _run_py("test/audit_results.py", cli)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Unified Evaluation & Reproduction Entry Point")
    parser.add_argument(
        "--task", type=str, default=USER_CONFIG["task"],
        choices=[
            "quick_verify", "table1_clip", "table3_cnn", "table5_ablations",
            "table6_robustness", "table7_efficiency", "supp_plugandplay",
            "telemetry", "orps_diag", "figures", "audit", "all",
        ],
    )
    parser.add_argument("--dataset", type=str, default=USER_CONFIG["dataset"])
    parser.add_argument("--arch", type=str, default=USER_CONFIG["arch"], choices=["resnet50_ibn_a", "resnet50_bot"])
    parser.add_argument("--data_root", type=str, default=USER_CONFIG["data_root"])
    parser.add_argument("--ckpt", type=str, default=USER_CONFIG["ckpt"])
    parser.add_argument("--method", type=str, default=USER_CONFIG["method"])
    parser.add_argument("--stream", type=str, default=USER_CONFIG["stream"], choices=["stride_cam_seq", "iid", "both"])
    parser.add_argument(
        "--out_dir",
        type=str,
        default=USER_CONFIG["out_dir"],
        help="JSON output directory for GPU tasks (for quick_verify/audit/figures, input JSON dir; falls back to bundled results/raw_json if empty)",
    )
    parser.add_argument(
        "--fig_dir",
        type=str,
        default=USER_CONFIG["fig_dir"],
        help="Output directory for regenerated PDF/PNG figures (pass a custom path to isolate figure outputs during quick_verify)",
    )
    parser.add_argument("--seed", type=int, default=USER_CONFIG["seed"])
    parser.add_argument("--skip_siglip2", action="store_true", default=USER_CONFIG["skip_siglip2"])
    parser.add_argument("--run_chained", action="store_true", default=USER_CONFIG["run_chained"])
    parser.add_argument("--write_markdown", type=str, default="", help="Optional path to write verbatim paper_tables.md during audit/all")
    parser.add_argument("--no_resume", action="store_true", help="Disable resume and overwrite existing JSON entries")
    args = parser.parse_args(argv)
    args.resume = not args.no_resume

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    if args.task == "quick_verify":
        if os.path.isdir(args.data_root):
            try:
                _run_py("scripts/prepare_datasets.py", ["--data_root", args.data_root, "--verify"])
            except subprocess.CalledProcessError:
                print("[WARN] Some datasets are absent under data_root; continuing zero-GPU JSON audit & figure check.", flush=True)
        if not glob.glob(os.path.join(args.out_dir, "*.json")):
            bundled_json = os.path.join(REPO_ROOT, "results/raw_json")
            print(
                f"[INFO] No JSON files found under '{args.out_dir}'; falling back to bundled '{bundled_json}' for quick_verify "
                "(use --fig_dir to isolate regenerated figure outputs).",
                flush=True,
            )
            args.out_dir = bundled_json
        run_audit(args, write_markdown=(args.write_markdown or None))
        run_figures(args)
    elif args.task == "table1_clip":
        run_table1_clip(args)
    elif args.task == "table3_cnn":
        run_table3_cnn(args)
    elif args.task == "table5_ablations":
        run_aux_suite("ablations,edge", args)
    elif args.task == "table6_robustness":
        run_aux_suite("robustness", args)
    elif args.task == "table7_efficiency":
        run_aux_suite("efficiency", args)
    elif args.task == "supp_plugandplay":
        run_aux_suite("plugandplay", args)
    elif args.task == "telemetry":
        run_telemetry(args)
    elif args.task == "orps_diag":
        run_orps_diag(args)
    elif args.task == "figures":
        run_figures(args)
    elif args.task == "audit":
        run_audit(args, write_markdown=(args.write_markdown or None))
    elif args.task == "all":
        args.dataset = "all"
        if not _is_default_raw_json_dir(args.out_dir) and os.path.abspath(args.fig_dir) == os.path.abspath(os.path.join(REPO_ROOT, "results/figures")):
            args.fig_dir = os.path.join(os.path.dirname(os.path.abspath(args.out_dir)), "figures")
            os.makedirs(args.fig_dir, exist_ok=True)
        run_table1_clip(args)
        run_table3_cnn(args)
        run_aux_suite("all", args)
        run_telemetry(args)
        run_orps_diag(args)
        md_out = args.write_markdown or (
            os.path.join(REPO_ROOT, "results/tables/paper_tables.md")
            if _is_default_raw_json_dir(args.out_dir)
            else os.path.join(os.path.dirname(os.path.abspath(args.out_dir)), "paper_tables.md")
        )
        run_audit(args, write_markdown=md_out)
        run_figures(args)


if __name__ == "__main__":
    main()
