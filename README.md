# POLAR-ReID: Polar One-Hop Long-Horizon Anchored Test-Time Adaptation for Streaming Person Re-Identification

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Sanicee%2FPOLAR--ReID-yellow.svg)](https://huggingface.co/Sanicee/POLAR-ReID)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.24911319-007ec6.svg)](https://doi.org/10.5281/zenodo.24911319)
[![Code Archive DOI](https://img.shields.io/badge/Code%20v1.0.0-10.5281%2Fzenodo.24911169-007ec6.svg)](https://doi.org/10.5281/zenodo.24911169)

Official PyTorch implementation, experimental result logs, and figure generation scripts for **POLAR-ReID** (*Polar One-Hop Long-Horizon Anchored Test-Time Adaptation for Streaming Person Re-Identification*, prepared for IEEE TCSVT).

> **Model Checkpoints**: Hosted on Hugging Face Hub at [`Sanicee/POLAR-ReID`](https://huggingface.co/Sanicee/POLAR-ReID) (**5 primary source checkpoints** for CLIP-ReID ViT-B/16 & 120-epoch Pure-Visual ResNet-50-IBN-a, plus 2 optional plain ResNet-50 BoT reference baselines) and downloaded automatically via `--ckpt auto:<preset>`.

---

## Architecture Overview

![POLAR-ReID Architecture](results/figures/fig0_architecture.png)

**POLAR-ReID** addresses three coupled failure modes of single-camera, image-free streaming Re-ID TTA in a single causal pass under one unified configuration per backbone:
1. **ORPS (Module 1: Color-Protected Semantic Referee):** Soft-whitens domain variance orthogonal to clothing-color subspaces (ρ<sub>color</sub> ≡ 1.000) and pairs dual-view stability with thin-QR geometry to flag Top-12% online hard-negative distractors (zero-overhead Self-VL at 178.4 FPS; decoupled SigLIP 2-NaFlex at 122.3 FPS for real↔synthetic shifts and pure-visual CNNs).
2. **UG-SSA (Module 2: Uncertainty-Gated Streaming TTA):** Keeps `BNNeck` and 2D BN running stats frozen in `eval()`, adapts 0.26% LoRA parameters on ViT-B/16 (or 1.83% `layer3+layer4` Conv-LoRA on ResNet-50-IBN-a) via an image-free 29.3 MiB FIFO + Vitter Reservoir queue, 2nd-order *k*-reciprocal distillation, Abstention InfoNCE, and frozen-φ₀ adaptive anchoring λ<sub>anc</sub>(t).
3. **OH-PGDU (Module 3: *O*(1) One-Hop Polar Geometric Drift Unification; implemented as `DirectOneHopPGDU` in `core/pg_du.py`):** Toggles LoRA scale α ∈ {0, 1} on shared backbone weights to read paired embeddings (z₀, zₜ) with zero population shift (δ<sub>pop</sub> ≡ 0), solving single-hop 0 → t polar transport via 12-step Newton-Schulz (7.7 ms/step, exact η = 0 identity) with *O*(1) long-horizon error.

---

## Main Experimental Results (RTX 3090, Unified Configuration)

### 1. Six-Benchmark Causal Streaming (`CLIP-ReID ViT-B/16`, STRIDE mAP %)

| Method | MS→M↑ | M→MS↑ | C3-D↑ | C3-L↑ | MS→PX↑ | PX→M↑ | VRAM&nbsp;(GB)↓ | FPS↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (η = 0) | 49.53 | 23.60 | 36.37 | 37.79 | 54.54 | 31.53 | 1.02 | 1,273.9 |
| DART³ (PR'26, offline) | 56.7 | 25.7 | — | — | — | — | — | — |
| TEMP*-Stream | 49.06 | 22.93 | 36.41 | 37.74 | 59.11 | 30.14 | 4.01 | **302.4** |
| PRAISE-Stream | 48.95 | 15.24* | 36.76 | 38.47 | 63.78 | 31.49 | 4.01 | 273.0 |
| S²P-Stream | 50.35 | 23.60 | — | — | — | — | **2.42** | 225.0 |
| CoTTA-Stream | 50.35 | 23.53 | — | — | — | — | 4.02 | 155.5 |
| SAR-Stream | 50.22 | 25.45 | — | — | — | — | 3.99 | 199.4 |
| Pure-Visual | 53.62 | 25.57 | 39.53 | **41.09** | 68.96 | 36.01 | — | — |
| **POLAR (Self-VL)** | 56.86 | 26.52 | **39.63** | 40.66 | 66.83 | 36.03 | 2.52 | 178.4 |
| **POLAR (SigLIP2)** | **57.30** | **27.20** | 38.02 | 40.72 | **69.11** | **38.85** | 2.52† | 122.3 |

> *Notes & Abbreviations*: Best value among **adapting methods** in **bold** (`Source-Only` is static reference). **M** = Market-1501, **MS** = MSMT17 (15 cams), **C3-D/L** = CUHK03-NP Detected/Labeled, **PX** = PersonX; `*` = representation collapse; `†` = backbone peak VRAM `2,516.4 MB` (**1.47–1.50 GB below** LayerNorm baselines; co-resident SigLIP 2-NaFlex adds `939.0 MB`).  
> *Additional i.i.d. & Robustness Highlights*: On shuffled `M→MSMT17 i.i.d.`, adaptive anchoring (ρ̄₀ = 0.322 ⇒ λ<sub>anc</sub> → 0.361) achieves **23.83% EOS / 23.66% PA_Z / 24.23% ProtoB** (+8.58% PA_Z over SAR-Stream's 15.08%; avoiding Pure-Visual's 2.90% fixed / 8.52% adaptive collapse). Full `MS→PX` / `PX→M` i.i.d., reversed camera streams, and 3-seed metrics are listed in [`results/tables/paper_tables.md`](results/tables/paper_tables.md).

### 2. Pure-Visual CNN Generality (`120-Epoch ResNet-50-IBN-a 2048-D`, Zero CLIP Visual Backbone, %)

**2a. `MSMT17 → Market-1501` (6 Cams, 309 Steps)**

| Stream | Method (ResNet-50-IBN-a) | EOS mAP / R-1↑ | PA_Z↑ | PB↑ | EOS_PGDU↑ (DRR) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| Static | Source-Only (η = 0) | 34.20 / 63.63 | 32.99 | 34.20 | 34.20 (0.0%) |
| STRIDE | TEMP-Stream (Official BN Affine) | 4.86 / 14.40* | 14.72 | — | — |
| | TEMP-Stream (Live 2D BN Stats) | 14.99 / 38.69* | 25.49 | — | — |
| | Pure-Visual (L3+4) | 34.60 / **65.11** | 32.98 | 33.38 | 35.43 (+205.1%) |
| | **POLAR (SigLIP2, One-Hop)** | **36.32** / 65.08 | **34.23** | **34.71** | **35.54** (+70.2%) |
| i.i.d. | TEMP-Stream (Official BN Affine) | 4.57 / 13.36* | 9.69 | — | — |
| | TEMP-Stream (Live 2D BN Stats) | 16.86 / 41.57* | 25.78 | — | — |
| | Pure-Visual (L3+4) | 35.31 / 64.28 | 34.53 | 35.00 | 35.13 (+89.5%) |
| | **POLAR (SigLIP2, One-Hop)** | **36.14 / 64.76** | **34.88** | **35.34** | **35.49** (+74.3%) |

**2b. `Market-1501 → MSMT17` (15 Cams, 1,284 Steps)**

| Stream | Method (ResNet-50-IBN-a) | EOS mAP / R-1↑ | PA_Z↑ | PB↑ | EOS_PGDU↑ (DRR) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| Static | Source-Only (η = 0) | 4.16 / 15.65 | 1.65 | 4.15 | 4.15 (0.0%) |
| STRIDE | TEMP-Stream (Official BN Affine) | 1.98 / 6.94* | 0.39 | — | — |
| | TEMP-Stream (Live 2D BN Stats) | 2.11 / 8.79* | 0.73 | — | — |
| | Pure-Visual (L3+4) | 7.81 / 22.77 | 4.83 | 5.01 | 5.39 (+50.1%) |
| | POLAR + Chained (2048-D) | **9.04 / 25.59** | **6.11** | 2.50 | 2.94 *(-38.3%‡)* |
| | **POLAR (SigLIP2, One-Hop)** | 8.61 / 24.94 | 4.91 | **5.04** | **6.67** (+43.8%) |
| i.i.d. | TEMP-Stream (Official BN Affine) | 0.13 / 0.50* | 0.12 | — | — |
| | TEMP-Stream (Live 2D BN Stats) | 0.74 / 2.44* | 0.43 | — | — |
| | Pure-Visual (L3+4) | 4.02 / 13.46 | 3.49 | 3.81 | 4.20 (+119.8%) |
| | **POLAR (SigLIP2, One-Hop)** | **6.01 / 18.60** | **4.58** | **4.85** | **5.01** (+58.3%) |

> `*` Official unscaled-cosine `TEMP-Stream` (`reid-tta`, `scale=1.0`) collapses across all four CNN regimes under both official `eval()` BN/IN affine adaptation and live `train()` 2D BN stats; `‡` 2048-D Chained PG-DU suffers negative DRR divergence (`-38.3%`, `PB 2.50`); `L3+4` = top-half `layer3+layer4` Conv-LoRA (`466.9K` params = `1.83%` of full ResNet-50). `POLAR (SigLIP2, One-Hop)` beats Source-Only, TEMP, and adaptive Pure-Visual across all four regimes and outperforms 2048-D Chained PG-DU by 2× on `ProtoB` (`5.04`).

### 3. Long-Horizon Drift Unification (`Market` 309 st & `MSMT17` 1,284 st Same-Stream Adaptive; `PersonX` 482 st)

| Drift Unifier | η = 0 (M / PX) | Market EOS↑ (DRR) | PersonX EOS↑ (Cos) | MSMT17 EOS↑ (DRR) | MS Cos↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No Compensation (Q₀) | 49.53 / 54.54 | 43.36 (0.0%) | 54.71 (0.800) | 18.27 (0.0%) | 0.699 |
| STRIDE-FIFO-64 Cache | 49.53 / 54.54 | 43.57 (+1.5%) | 54.84 (—) | 18.31 (+0.5%) | 0.700 |
| Unpaired Mean Shift | 46.68 / 50.85* | 48.37 (+36.5%) | 57.21 (—) | 23.79 (+65.1%) | 0.840 |
| Chained Procrustes (∏ Rₜ) | 49.53 / 54.54 | 51.70 (+60.8%) | 59.99 (0.885) | 14.61 *(-43.2%)* | 0.509 |
| **OH-PGDU (Ours)** | 49.53 / 54.54 | **52.02 (+63.1%)** | **60.70 (0.919)** | **24.36 (+71.8%)** | **0.893** |

> `*` Unpaired Mean Shift degrades `-2.85% / -3.69%` even at zero learning rate (η = 0), whereas **OH-PGDU** satisfies exact `0.00%` identity. Under fixed anchoring `λ_anc=0.15`, MSMT17 Chained diverges further to `13.22%` (`DRR -120.1%`, `cos 0.448`). **Plug-and-Play & Edge Sensitivity:** Attaching VLM-free Stage-1 **OH-PGDU** (γ = 0, `0.15 MB` LN swap) to external LayerNorm baselines boosts `TEMP*-Stream` causal `PA_Z` by **+5.23% / +3.36%** (`DRR 116.7% / 105.2%`) and `SAR-Stream` by **+6.60% / +6.81%** (STRIDE) and **+8.03%** on `MSMT17 i.i.d.` (`15.08% → 23.11%`, `EOS_PG 26.49%`), while full `POLAR-ReID` still leads causal `PA_Z` across all three settings (`49.06%`, `23.24%`, `23.66%`) at `1.47 GB` lower VRAM. Under constrained edge budgets on `Market STRIDE` (without retuning), `B=16` (4× steps) holds **56.96%**, `Q=1024` (`14.7 MiB`) reaches **57.00% / PA_Z 49.87%**, and `Q=512` (`7.3 MiB`) holds **55.18% / PB 52.54%**.

---

## Repository Structure

```text
POLAR-ReID/
├── CITATION.cff              # Machine-readable citation metadata (ORCID + Zenodo compatible)
├── docs/
│   └── REPRODUCE.md          # Table/figure-to-command reproduction matrix and recipes
├── configs/
│   ├── datasets/             # Compliant benchmark registry (DukeMTMC-reID excluded)
│   ├── train/                # Source training YAMLs (clipreid_vit_b16.yaml, resnet50_ibn_a.yaml)
│   └── test/                 # Unified adaptive TTA config (streaming_polar_unified.yaml) & ablation refs
├── core/                     # Core modules (orps.py, ug_ssa.py, pg_du.py, baselines.py, hub.py, ...)
├── train/
│   ├── run_train.py          # Unified training entry point (USER_CONFIG + CLI: CLIP-ReID & ResNet-50-IBN-a)
│   └── train_source.py       # Standalone CLIP-ReID ViT-B/16 YAML trainer
├── test/
│   ├── run_test.py           # Unified evaluation entry point (USER_CONFIG + CLI: Tables I–VII & Figs. 1–5)
│   ├── run_benchmark.py      # CLIP-ReID ViT-B/16 x 5 streaming baselines + Unified Adaptive POLAR-ReID
│   ├── run_resnet50_pk.py    # Pure-Visual CNN (ResNet-50-IBN-a / BoT 2048-D: Source, TEMP-2DBN, Pure-Vis, POLAR, Chained)
│   ├── run_ablations_and_robustness.py  # Tables V, VI, VII, S-VI (Edge B/Q) & S-VII (Plug-and-Play)
│   ├── run_telemetry.py      # Unified adaptive drift curves, per-camera EOS (incl. SAR) & qualitative strips
│   └── audit_results.py      # JSON integrity checker and Markdown summary table generator
├── scripts/
│   ├── prepare_datasets.py   # Dataset layout verifier, official setup guide & HF checkpoint downloader
│   ├── run_orps_diagnostics.py   # Zero-shot ORPS color-retention, Top-10% FP purity & STRIDE/i.i.d. TP-density diagnostics
│   ├── run_reviewer_defense_checks.py  # Table S-VIII wide-window, Reservoir queue-fairness, burst-guard & paired Stage-1/2 audits
│   ├── draw_architecture_fig.py  # Vector architecture figure generator (Fig. 1)
│   ├── plot_figures.py           # Paper figure generator (Figs. 2–5 & Fig. S-1, PDF + 300 DPI PNG; skips Fig. 5 if images are absent)
│   └── reproduce_all.sh          # End-to-end paper reproduction pipeline (set POLAR_OUT_DIR for fresh runs)
└── results/
    ├── figures/              # Generated PDF and 300 DPI PNG figures
    ├── tables/               # Auto-generated summary tables (paper_tables.md)
    └── raw_json/             # Experimental result JSON logs (19 files)
```

---

## Quickstart

> **Reproducibility Guide:** See the table-by-table command matrix and spot-check recipes in **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**, and full numerical tables in **[`results/tables/paper_tables.md`](results/tables/paper_tables.md)**.  
> Both [`train/run_train.py`](train/run_train.py) and [`test/run_test.py`](test/run_test.py) expose a top-level **`USER_CONFIG`** block (for direct IDE execution) as well as CLI overrides.

```bash
# 1. Install environment (install PyTorch 2.5–2.9 matching your CUDA driver first)
conda create -n polar_reid python=3.11 -y && conda activate polar_reid
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. Verify local datasets, pre-download all 7 HF checkpoints & run 10s CPU-only integrity check
python scripts/prepare_datasets.py --data_root ./data --verify --download_ckpts all
python test/run_test.py --task quick_verify --data_root ./data

# 3. Train any source backbone from scratch (clipreid_vit_b16 | resnet50_ibn_a | resnet50_bot)
python train/run_train.py --backbone resnet50_ibn_a --dataset msmt17 --data_root ./data

# 4. Run fresh GPU reproduction into ./fresh_runs (auto-fetches HF checkpoints; pass --no_resume to bypass precomputed logs)
python test/run_test.py --task table1_clip --dataset market1501 --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task table3_cnn --dataset all --arch resnet50_ibn_a --data_root ./data --out_dir ./fresh_runs --no_resume
REID_DATA_ROOT=./data POLAR_OUT_DIR=./fresh_runs/raw_json bash scripts/reproduce_all.sh
```

## Citation

If you find **POLAR-ReID** useful in your research, please cite:

```bibtex
@misc{chen2026polarreid,
  title     = {{POLAR-ReID}: Polar One-Hop Long-Horizon Anchored Test-Time Adaptation for Streaming Person Re-Identification},
  author    = {Chen, Hao},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24911319},
  url       = {https://doi.org/10.5281/zenodo.24911319},
  note      = {Preprint. Code (v1.0.0): \url{https://doi.org/10.5281/zenodo.24911169}}
}
```

## Author & Contact

- **Hao Chen** — Independent Researcher, Suzhou, China ([ORCID: 0009-0003-4621-4944](https://orcid.org/0009-0003-4621-4944) | `saniceech@gmail.com`)

## Compliance & License

Released under the [MIT License](LICENSE). **DukeMTMC-reID is excluded** in accordance with community ethical guidelines.
