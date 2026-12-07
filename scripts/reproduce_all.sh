#!/usr/bin/env bash
# End-to-end one-command reproduction of core POLAR-ReID Paper Tables (I–VII, S-I–S-VII) and Figures (1–5).
# Supplemental Table S-VIII audits are reproduced separately via: python scripts/run_reviewer_defense_checks.py --data_root "${REID_DATA_ROOT:-./data}"
#
# Quick Setup:
#   export REID_DATA_ROOT=/path/to/your/reid_datasets
#   python scripts/prepare_datasets.py --data_root "${REID_DATA_ROOT}" --verify --download_ckpts all
#
# Full Run (resumes cached JSONs under results/raw_json by default):
#   bash scripts/reproduce_all.sh
#
# Fresh From-Scratch Reproduction (auto-isolates JSONs, tables & figures outside results/):
#   POLAR_OUT_DIR=/tmp/polar_fresh/raw_json bash scripts/reproduce_all.sh
set -euo pipefail

DATA_ROOT="${REID_DATA_ROOT:-./data}"
OUT_DIR="${POLAR_OUT_DIR:-results/raw_json}"
OUT_DIR_NORM="${OUT_DIR%/}"
if [[ "${OUT_DIR_NORM}" != "results/raw_json" && "${OUT_DIR_NORM}" != "./results/raw_json" ]]; then
  BASE_OUT="$(dirname "${OUT_DIR}")"
  FIG_DIR="${POLAR_FIG_DIR:-${BASE_OUT}/figures}"
  TABLE_MD="${POLAR_TABLE_MD:-${BASE_OUT}/paper_tables.md}"
else
  FIG_DIR="${POLAR_FIG_DIR:-results/figures}"
  TABLE_MD="${POLAR_TABLE_MD:-results/tables/paper_tables.md}"
fi
mkdir -p "${OUT_DIR}" "${FIG_DIR}" "$(dirname "${TABLE_MD}")"

echo "=== [0/8] Verify Compliant Datasets ==="
python scripts/prepare_datasets.py --data_root "${DATA_ROOT}" --verify

echo "=== [1/8] Tables I, II & Fig. 4(c): All 6 CLIP-ReID Transfer Pairs (+ PersonX Chained & MSMT17 Fixed-Anchor) ==="
python test/run_test.py --task table1_clip --dataset all --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [2/8] Table III: Pure-Visual CNN Cross-Backbone (120ep ResNet-50-IBN-a + 2048-D Chained) ==="
python test/run_test.py --task table3_cnn --dataset all --arch resnet50_ibn_a --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [3/8] Table V & Table S-VI: Unified 19-Run (7 Ablations + 8 Sensitivity + 4 Edge B/Q) ==="
python test/run_test.py --task table5_ablations --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [4/8] Table VI & Table VII: Reverse Camera Order, 3-Seed Robustness & Peak VRAM/FPS ==="
python test/run_test.py --task table6_robustness --dataset all --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"
python test/run_test.py --task table7_efficiency --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [5/8] Table S-VII: Plug-and-Play DirectOneHopPGDU on External TEMP* & SAR Baselines ==="
python test/run_test.py --task supp_plugandplay --dataset all --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [6/8] Unified Adaptive Telemetry (Drift Trajectories, Per-Cam EOS & Qualitative Cases) ==="
python test/run_test.py --task telemetry --dataset all --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [7/8] Zero-Shot ORPS Color Retention, Top-10% FP Purity & Stream TP-Density Diagnostics ==="
python test/run_test.py --task orps_diag --dataset msmt17 --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}"

echo "=== [8/8] Audit All JSONs, Regenerate Verbatim Tables & Render Publication Figures (Figs. 1-5 & Fig. S-1) ==="
python test/audit_results.py --outputs_dir "${OUT_DIR}" --write_markdown "${TABLE_MD}"
python test/run_test.py --task figures --data_root "${DATA_ROOT}" --out_dir "${OUT_DIR}" --fig_dir "${FIG_DIR}"
echo "=== Done. Tables and figures saved under ${OUT_DIR}, ${TABLE_MD}, and ${FIG_DIR} ==="
