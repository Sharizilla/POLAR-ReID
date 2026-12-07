# POLAR-ReID Benchmark & Ablation Summary Tables

> Auto-generated from the experimental JSON logs under [`results/raw_json/`](../raw_json/) via `python test/audit_results.py --write_markdown results/tables/paper_tables.md`.
> Hardware: Single NVIDIA RTX 3090 (24 GB) · 1-Pass Causal Streaming · Zero Raw-Image Retention · DukeMTMC-reID Excluded.

---

## 1. CLIP-ReID ViT-B/16 Six-Benchmark Causal Streaming Results (Tables I & II)

### MSMT17 → Market-1501 (6 Cams, 309 Steps) (`market_competitor_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 49.53 / 74.17 | 16.97 | 90.84 | 61.75 | 44.57 | 49.54 / 74.23 | 49.53 (+0.0%) |
| STRIDE TEMP*-Stream | 49.06 / 72.68 | 17.35 | 89.62 | 61.14 | 37.01 | — | 44.28 *(NoC)* |
| STRIDE PRAISE-Stream | 48.95 / 72.77 | 18.55 | 90.06 | 61.16 | 39.19 | — | 43.45 *(NoC)* |
| STRIDE S2P-Stream | 50.35 / 74.55 | 16.46 | 91.29 | 62.56 | 39.45 | — | 47.15 *(NoC)* |
| STRIDE CoTTA-Stream | 50.35 / 74.58 | 17.51 | 90.81 | 62.73 | 42.54 | — | 46.69 *(NoC)* |
| STRIDE SAR-Stream | 50.22 / 73.25 | 18.43 | 90.25 | 62.03 | 35.85 | — | 40.39 *(NoC)* |
| STRIDE Pure-Visual | 53.62 / 75.42 | 15.10 | 91.47 | 65.03 | 47.51 | 50.31 / 73.10 | 50.81 (+79.7%) |
| STRIDE POLAR (Self-VL Adaptive) | 56.86 / 78.21 | 13.00 | 92.25 | 67.30 | 49.06 | 51.23 / 73.31 | 52.49 (+67.3%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 57.30 / 78.89 | 13.18 | 92.51 | 68.10 | 48.68 | 50.80 / 72.98 | 52.14 (+69.5%) |
| i.i.d. TEMP*-Stream | 49.00 / 72.15 | 19.25 | 90.07 | 61.52 | 39.18 | — | 41.52 *(NoC)* |
| i.i.d. PRAISE-Stream | 50.81 / 73.63 | 18.26 | 90.86 | 62.98 | 40.19 | — | 41.39 *(NoC)* |
| i.i.d. S2P-Stream | 51.01 / 75.33 | 16.32 | 91.30 | 62.96 | 47.21 | — | 49.21 *(NoC)* |
| i.i.d. CoTTA-Stream | 52.75 / 75.74 | 16.81 | 91.41 | 64.62 | 44.17 | — | 45.74 *(NoC)* |
| i.i.d. SAR-Stream | 52.55 / 74.67 | 18.52 | 90.88 | 64.12 | 36.10 | — | 37.67 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 49.66 / 71.94 | 15.56 | 91.34 | 60.65 | 47.14 | 48.90 / 71.59 | 48.52 (+92.1%) |
| i.i.d. Pure-Visual (Adaptive) | 49.90 / 72.18 | 15.64 | 91.84 | 60.94 | 47.04 | 48.81 / 71.53 | 48.70 (+91.4%) |
| i.i.d. POLAR (Self-VL Adaptive) | 55.91 / 76.96 | 13.57 | 92.66 | 65.92 | 50.48 | 52.06 / 74.14 | 52.80 (+70.5%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 56.88 / 76.90 | 13.59 | 93.72 | 66.66 | 49.96 | 51.50 / 73.34 | 52.42 (+73.6%) |

### Market-1501 → MSMT17 (15 Cams, 1,284 Steps) (`msmt17_competitor_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 23.60 / 50.39 | 25.00 | 63.00 | 37.47 | 19.36 | 23.60 / 50.36 | 23.60 (+0.0%) |
| STRIDE TEMP*-Stream | 22.93 / 48.89 | 23.62 | 62.43 | 36.86 | 16.93 | — | 20.02 *(NoC)* |
| STRIDE PRAISE-Stream | 15.24 / 35.71 | 25.61 | 59.20 | 26.36 | 11.25 | — | 8.88 *(NoC)* |
| STRIDE S2P-Stream | 23.60 / 50.76 | 23.78 | 63.05 | 37.67 | 16.47 | — | 22.48 *(NoC)* |
| STRIDE CoTTA-Stream | 23.53 / 49.81 | 24.00 | 63.15 | 37.26 | 17.95 | — | 21.27 *(NoC)* |
| STRIDE SAR-Stream | 25.45 / 51.91 | 20.44 | 64.75 | 40.54 | 14.94 | — | 15.34 *(NoC)* |
| STRIDE Pure-Visual | 25.57 / 53.35 | 19.11 | 63.35 | 38.50 | 22.36 | 23.39 / 47.65 | 24.22 (+83.0%) |
| STRIDE POLAR (Self-VL Adaptive) | 26.52 / 53.95 | 20.17 | 64.88 | 40.20 | 23.24 | 24.22 / 49.54 | 24.20 (+73.0%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 27.20 / 55.06 | 18.78 | 65.16 | 40.34 | 23.03 | 23.80 / 48.73 | 24.53 (+71.5%) |
| i.i.d. TEMP*-Stream | 21.68 / 46.92 | 24.68 | 61.61 | 35.23 | 18.54 | — | 18.06 *(NoC)* |
| i.i.d. PRAISE-Stream | 24.10 / 49.68 | 20.49 | 62.63 | 37.98 | 13.86 | — | 14.03 *(NoC)* |
| i.i.d. S2P-Stream | 23.56 / 50.62 | 23.47 | 62.85 | 37.44 | 16.67 | — | 21.59 *(NoC)* |
| i.i.d. CoTTA-Stream | 23.87 / 49.75 | 24.00 | 63.50 | 37.64 | 19.35 | — | 19.23 *(NoC)* |
| i.i.d. SAR-Stream | 31.60 / 59.53 | 18.93 | 68.32 | 47.27 | 15.08 | — | 16.14 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 2.90 / 9.26 | 21.12 | 50.96 | 6.87 | 5.70 | 6.34 / 32.34 | 2.26 (+69.7%) |
| i.i.d. Pure-Visual (Adaptive) | 8.52 / 23.70 | 25.09 | 52.97 | 15.95 | 15.51 | 15.92 / 42.12 | 10.13 (+138.9%) |
| i.i.d. POLAR (Self-VL Adaptive) | 23.83 / 50.54 | 19.22 | 61.79 | 36.85 | 23.66 | 24.23 / 50.78 | 24.20 (+108.2%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 22.65 / 49.38 | 20.25 | 61.71 | 35.36 | 23.29 | 23.86 / 50.47 | 23.59 (+121.0%) |

### MSMT17 → CUHK03-NP Detected (2 Cams) (`cuhk03_detected_competitor_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 36.37 / 37.93 | 50.10 | 63.38 | 47.49 | 33.77 | 36.36 / 37.93 | 36.37 (+0.0%) |
| STRIDE TEMP*-Stream | 36.41 / 37.79 | 50.53 | 65.19 | 48.05 | 32.68 | — | 33.47 *(NoC)* |
| STRIDE PRAISE-Stream | 36.76 / 38.29 | 49.73 | 64.27 | 48.42 | 33.74 | — | 35.48 *(NoC)* |
| STRIDE Pure-Visual | 39.53 / 40.29 | 46.73 | 66.27 | 50.67 | 34.14 | 36.40 / 37.43 | 37.40 (+75.4%) |
| STRIDE POLAR (Self-VL Adaptive) | 39.63 / 40.29 | 47.09 | 65.77 | 51.13 | 34.98 | 36.90 / 38.21 | 36.59 (+71.0%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 38.02 / 38.50 | 48.40 | 65.53 | 49.37 | 33.49 | 36.00 / 37.07 | 32.40 (+61.4%) |
| i.i.d. TEMP*-Stream | 37.00 / 37.29 | 50.11 | 65.51 | 49.05 | 32.44 | — | 32.22 *(NoC)* |
| i.i.d. PRAISE-Stream | 37.26 / 37.57 | 50.20 | 65.11 | 49.52 | 33.97 | — | 34.14 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 39.44 / 39.79 | 46.31 | 65.93 | 50.74 | 34.91 | 36.89 / 38.43 | 38.14 (+86.0%) |
| i.i.d. POLAR (Self-VL Adaptive) | 38.86 / 38.71 | 47.01 | 66.01 | 50.55 | 35.34 | 37.09 / 38.43 | 37.39 (+80.9%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 38.72 / 38.36 | 47.94 | 66.18 | 50.40 | 34.76 | 36.39 / 37.79 | 37.25 (+83.5%) |

### MSMT17 → CUHK03-NP Labeled (2 Cams) (`cuhk03_labeled_competitor_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 37.79 / 39.64 | 49.76 | 63.93 | 49.19 | 34.94 | 37.82 / 39.79 | 37.79 (+0.0%) |
| STRIDE TEMP*-Stream | 37.74 / 39.57 | 50.40 | 65.58 | 49.61 | 34.14 | — | 34.75 *(NoC)* |
| STRIDE PRAISE-Stream | 38.47 / 40.07 | 49.50 | 64.48 | 49.74 | 35.03 | — | 37.01 *(NoC)* |
| STRIDE Pure-Visual | 41.09 / 40.86 | 47.00 | 67.08 | 52.65 | 36.10 | 37.63 / 37.50 | 39.24 (+74.7%) |
| STRIDE POLAR (Self-VL Adaptive) | 40.66 / 40.36 | 47.53 | 66.08 | 53.43 | 36.80 | 38.25 / 38.57 | 37.39 (+65.7%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 40.72 / 41.00 | 47.30 | 67.69 | 52.35 | 36.40 | 38.02 / 38.29 | 37.75 (+70.8%) |
| i.i.d. TEMP*-Stream | 38.74 / 39.57 | 49.29 | 66.32 | 50.81 | 33.07 | — | 33.10 *(NoC)* |
| i.i.d. PRAISE-Stream | 38.56 / 39.64 | 50.54 | 66.52 | 51.38 | 34.89 | — | 34.71 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 41.22 / 41.64 | 45.77 | 66.42 | 52.82 | 36.34 | 38.26 / 39.64 | 39.79 (+84.5%) |
| i.i.d. POLAR (Self-VL Adaptive) | 41.29 / 41.93 | 47.09 | 66.69 | 53.20 | 36.49 | 38.52 / 39.64 | 39.57 (+79.1%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 40.54 / 40.43 | 47.90 | 66.85 | 52.63 | 36.05 | 38.03 / 39.07 | 38.96 (+83.0%) |

### MSMT17 → PersonX (Real-to-Synthetic, 6 Cams) (`personx_competitor_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 54.54 / 77.57 | 17.01 | 85.74 | 72.74 | 53.66 | 54.54 / 77.55 | 54.54 (+0.0%) |
| STRIDE TEMP*-Stream | 59.11 / 80.33 | 13.91 | 90.04 | 75.68 | 51.58 | — | 50.62 *(NoC)* |
| STRIDE PRAISE-Stream | 63.78 / 83.33 | 11.74 | 90.41 | 79.54 | 49.63 | — | 48.91 *(NoC)* |
| STRIDE Pure-Visual | 68.96 / 85.24 | 9.63 | 93.18 | 81.71 | 63.07 | 63.05 / 80.43 | 61.40 (+53.3%) |
| STRIDE POLAR (Self-VL Adaptive) | 66.83 / 85.03 | 10.07 | 92.81 | 80.24 | 61.85 | 62.08 / 80.22 | 60.70 (+49.4%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 69.11 / 85.51 | 10.12 | 93.96 | 82.68 | 62.35 | 62.60 / 80.30 | 61.24 (+53.5%) |
| i.i.d. TEMP*-Stream | 60.34 / 80.39 | 13.75 | 90.38 | 76.62 | 50.63 | — | 51.56 *(NoC)* |
| i.i.d. PRAISE-Stream | 66.65 / 84.50 | 10.53 | 91.90 | 81.55 | 49.98 | — | 50.91 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 70.04 / 85.55 | 8.50 | 93.44 | 81.55 | 59.57 | 60.17 / 78.68 | 62.25 (+55.3%) |
| i.i.d. POLAR (Self-VL Adaptive) | 67.88 / 85.46 | 9.28 | 92.92 | 80.55 | 59.88 | 60.54 / 78.97 | 61.86 (+48.3%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 72.17 / 86.94 | 8.09 | 94.21 | 84.08 | 60.44 | 61.03 / 78.52 | 63.04 (+52.7%) |

### PersonX → Market-1501 (Synthetic-to-Real, 6 Cams) (`personx_to_market_pk.json`)

| Method | EOS mAP / R-1 (%) | SC-FPR@5 ↓ | NQR-AUC ↑ | Cam-0 ↑ | ProtoA_Z ↑ | ProtoB (mAP / R-1) | EOS_PGDU (DRR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Source-Only (lr=0) | 31.53 / 55.46 | 27.45 | 89.76 | 43.35 | 24.52 | 31.54 / 55.49 | 31.53 (+0.0%) |
| STRIDE TEMP*-Stream | 30.14 / 53.92 | 27.49 | 88.12 | 42.15 | 21.29 | — | 27.60 *(NoC)* |
| STRIDE PRAISE-Stream | 31.49 / 54.19 | 27.07 | 89.60 | 43.29 | 19.93 | — | 24.96 *(NoC)* |
| STRIDE Pure-Visual | 36.01 / 59.06 | 24.32 | 87.34 | 47.80 | 28.83 | 30.60 / 50.62 | 32.66 (+62.6%) |
| STRIDE POLAR (Self-VL Adaptive) | 36.03 / 58.70 | 24.47 | 88.97 | 47.63 | 30.32 | 32.05 / 52.97 | 32.95 (+62.3%) |
| STRIDE POLAR (SigLIP2 Adaptive) | 38.85 / 62.68 | 23.04 | 88.92 | 50.57 | 30.29 | 31.64 / 50.74 | 34.07 (+53.4%) |
| i.i.d. TEMP*-Stream | 30.07 / 52.79 | 28.05 | 89.01 | 42.34 | 25.05 | — | 26.26 *(NoC)* |
| i.i.d. PRAISE-Stream | 35.46 / 58.82 | 25.66 | 91.55 | 48.20 | 24.05 | — | 26.39 *(NoC)* |
| i.i.d. Pure-Visual (Fixed a=0.15) | 29.25 / 49.35 | 26.17 | 80.90 | 39.54 | 28.27 | 29.23 / 50.15 | 27.36 (+77.1%) |
| i.i.d. POLAR (Self-VL Adaptive) | 33.30 / 55.29 | 25.26 | 88.41 | 44.10 | 30.82 | 31.75 / 53.83 | 31.72 (+77.0%) |
| i.i.d. POLAR (SigLIP2 Adaptive) | 40.95 / 63.18 | 21.13 | 88.85 | 52.49 | 31.73 | 32.44 / 52.82 | 33.92 (+51.4%) |

---

## 2. Pure-Visual CNN Cross-Backbone: 120-Epoch ResNet-50-IBN-a (Table III)

| Direction | Method | EOS mAP / R-1 (%) | PA_Z (%) | ProtoB (%) | EOS_PGDU (DRR) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MSMT17 → Market-1501 | Source-Only (lr=0) | 34.20 / 63.63 | 32.99 | 34.20 | 34.20 (+0.0%) |
| MSMT17 → Market-1501 | STRIDE TEMP (Official BN Affine) | 4.86 / 14.40 | 14.72 | — | — |
| MSMT17 → Market-1501 | STRIDE TEMP (Live 2D BN Stats) | 14.99 / 38.69 | 25.49 | — | — |
| MSMT17 → Market-1501 | STRIDE Pure-Visual (L3+4) | 34.60 / 65.11 | 32.98 | 33.38 | 35.43 (+205.1%) |
| MSMT17 → Market-1501 | STRIDE POLAR-ReID (SigLIP2) | 36.32 / 65.08 | 34.23 | 34.71 | 35.54 (+70.2%) |
| MSMT17 → Market-1501 | i.i.d. TEMP (Official BN Affine) | 4.57 / 13.36 | 9.69 | — | — |
| MSMT17 → Market-1501 | i.i.d. TEMP (Live 2D BN Stats) | 16.86 / 41.57 | 25.78 | — | — |
| MSMT17 → Market-1501 | i.i.d. Pure-Visual (L3+4) | 35.31 / 64.28 | 34.53 | 35.00 | 35.13 (+89.5%) |
| MSMT17 → Market-1501 | i.i.d. POLAR-ReID (SigLIP2) | 36.14 / 64.76 | 34.88 | 35.34 | 35.49 (+74.3%) |
| Market-1501 → MSMT17 | Source-Only (lr=0) | 4.16 / 15.65 | 1.65 | 4.15 | 4.15 (+0.0%) |
| Market-1501 → MSMT17 | STRIDE TEMP (Official BN Affine) | 1.98 / 6.94 | 0.39 | — | — |
| Market-1501 → MSMT17 | STRIDE TEMP (Live 2D BN Stats) | 2.11 / 8.79 | 0.73 | — | — |
| Market-1501 → MSMT17 | STRIDE Pure-Visual (L3+4) | 7.81 / 22.77 | 4.83 | 5.01 | 5.39 (+50.1%) |
| Market-1501 → MSMT17 | STRIDE Chained 2048-D | 9.04 / 25.59 | 6.11 | 2.50 | 2.94 (-38.3%) |
| Market-1501 → MSMT17 | STRIDE POLAR-ReID (SigLIP2) | 8.61 / 24.94 | 4.91 | 5.04 | 6.67 (+43.8%) |
| Market-1501 → MSMT17 | i.i.d. TEMP (Official BN Affine) | 0.13 / 0.50 | 0.12 | — | — |
| Market-1501 → MSMT17 | i.i.d. TEMP (Live 2D BN Stats) | 0.74 / 2.44 | 0.43 | — | — |
| Market-1501 → MSMT17 | i.i.d. Pure-Visual (L3+4) | 4.02 / 13.46 | 3.49 | 3.81 | 4.20 (+119.8%) |
| Market-1501 → MSMT17 | i.i.d. POLAR-ReID (SigLIP2) | 6.01 / 18.60 | 4.58 | 4.85 | 5.01 (+58.3%) |

---

## 3. Unified Ablations, Sensitivity & Edge Budgets (Table V & Table S-VI)

| Group | Variant | EOS mAP / R-1 (%) | PA_Z (%) | ProtoB (%) | EOS_PGDU (DRR) | Cam-0 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ablations` | `full_polar_adaptive` | 56.97 / 78.62 | 49.15 | 51.39 | 52.09 (+65.5%) | 67.60 |
| `ablations` | `wo_orps_pure_visual` | 53.77 / 75.65 | 47.50 | 50.30 | 50.92 (+79.1%) | 65.19 |
| `ablations` | `wo_recip_distill` | 54.74 / 76.63 | 48.82 | 51.47 | 51.44 (+74.0%) | 65.47 |
| `ablations` | `wo_abstention_nce` | 56.21 / 77.67 | 49.21 | 51.81 | 51.41 (+62.8%) | 67.37 |
| `ablations` | `wo_reservoir_pure_fifo` | 55.40 / 77.17 | 47.57 | 49.56 | 51.50 (+71.8%) | 65.58 |
| `ablations` | `wo_mnn_pos` | 56.42 / 77.70 | 49.20 | 51.55 | 51.86 (+65.9%) | 67.31 |
| `ablations` | `pgdu_stage1_only_gamma0` | 57.01 / 78.12 | 49.02 | 51.32 | 52.21 (+65.1%) | 67.42 |
| `sensitivity` | `anchor_fixed_015` | 56.58 / 78.18 | 49.11 | 51.27 | 51.60 (+64.2%) | 67.21 |
| `sensitivity` | `anchor_fixed_035` | 53.98 / 76.45 | 48.29 | 51.03 | 51.39 (+73.1%) | 65.55 |
| `sensitivity` | `anchor_fixed_060` | 51.34 / 74.82 | 47.32 | 50.88 | 50.06 (+83.5%) | 63.87 |
| `sensitivity` | `ns_iters_4` | 52.84 / 75.92 | 35.57 | 34.99 | 41.64 (+18.2%) | 63.09 |
| `sensitivity` | `ns_iters_8` | 57.51 / 78.80 | 48.17 | 49.76 | 52.06 (+59.0%) | 67.68 |
| `sensitivity` | `ema_beta_090` | 57.24 / 78.44 | 49.08 | 51.29 | 52.27 (+60.0%) | 68.03 |
| `sensitivity` | `ema_beta_095` | 57.20 / 78.59 | 49.20 | 51.42 | 52.40 (+64.3%) | 67.80 |
| `sensitivity` | `ema_beta_099` | 57.00 / 78.59 | 49.65 | 51.73 | 52.09 (+64.6%) | 67.61 |
| `edge_sensitivity` | `batch_size_16` | 56.96 / 77.94 | 47.16 | 51.60 | 51.21 (+60.9%) | 67.47 |
| `edge_sensitivity` | `batch_size_32` | 56.97 / 78.56 | 48.38 | 50.79 | 52.13 (+57.3%) | 67.34 |
| `edge_sensitivity` | `queue_size_512` | 55.18 / 76.78 | 49.40 | 52.54 | 51.74 (+66.7%) | 66.09 |
| `edge_sensitivity` | `queue_size_1024` | 57.00 / 77.91 | 49.87 | 52.39 | 52.14 (+66.5%) | 67.66 |

> **Note on Fixed Anchor Presets**: `anchor_fixed_015`, `anchor_fixed_035`, and `anchor_fixed_060` mirror Eq. (7)'s coupled 3-parameter schedule `(λ_anc, λ_sp, η) ∈ {(0.15, 0.30, 2.5e-4), (0.35, 0.80, 2.0e-4), (0.60, 1.50, 1.5e-4)}`.

---

## 4. Plug-and-Play OH-PGDU on External Baselines (Table S-VII)

| Case | EOS Oracle (%) | EOS NoComp → PGDU (DRR) | Causal PA_Z NoComp → PGDU (Gain) | ProtoB (%) |
| :--- | :---: | :---: | :---: | :---: |
| `market_stride_sar_pgdu` | 50.22 | 40.39 → **49.95** (+97.2%) | 35.85 → **42.45** (**+6.60%**) | 49.93 |
| `market_stride_temp_pgdu` | 49.06 | 44.28 → **49.86** (+116.7%) | 37.01 → **42.24** (**+5.23%**) | 49.99 |
| `msmt17_stride_sar_pgdu` | 25.45 | 15.34 → **23.88** (+84.5%) | 14.94 → **21.75** (**+6.81%**) | 24.46 |
| `msmt17_stride_temp_pgdu` | 22.93 | 20.02 → **23.08** (+105.2%) | 16.93 → **20.29** (**+3.36%**) | 23.67 |
| `msmt17_iid_sar_pgdu` | 31.60 | 16.14 → **26.49** (+67.0%) | 15.08 → **23.11** (**+8.03%**) | 25.23 |

---

## 5. Supplemental Cohesion-Window, Queue-Fairness, Burst-Guard & Paired Stage-2 Audits (Table S-VIII)

| Group | Variant | EOS Ora. (%) | PA_Z (%) | PB (%) | EOS_PG (DRR) | SC@5↓ / Cos↑ | Cam-0 / Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wide Window (Market STRIDE) | `win_0.28_0.38` | 56.89 | 49.07 | 51.31 | 52.23 (+64.0%) | 13.18 | 67.51 |
| Wide Window (Market STRIDE) | `win_0.30_0.40` | 56.93 | 49.07 | 51.35 | 52.11 (+63.9%) | 13.18 | 67.59 |
| Wide Window (Market STRIDE) | `win_0.32_0.42` | 56.87 | 49.03 | 51.32 | 52.20 (+64.4%) | 13.19 | 67.56 |
| Wide Window (MSMT17 i.i.d.) | `win_0.28_0.38` | 23.28 | 23.37 | 23.96 | 23.83 (+113.8%) | 18.83 | 36.04 |
| Wide Window (MSMT17 i.i.d.) | `win_0.30_0.40` | 23.68 | 23.60 | 24.19 | 24.08 (+109.5%) | 19.23 | 36.58 |
| Wide Window (MSMT17 i.i.d.) | `win_0.32_0.42` | 24.01 | 23.76 | 24.34 | 24.25 (+105.5%) | 19.45 | 36.96 |
| Queue Fairness (Market STRIDE) | `market_stride_temp_reservoir` | 48.22 | 36.59 | — | 41.81 *(NoC)* | 18.91 | 60.96 |
| Queue Fairness (Market STRIDE) | `market_stride_sar_reservoir` | 52.66 | 38.86 | — | 42.73 *(NoC)* | 16.54 | 63.88 |
| Synthetic 12-Burst Stress | `burst_guard_on` | 55.93 | — | — | 52.02 | 13.45 | 11/12 skips |
| Synthetic 12-Burst Stress | `burst_guard_off` | 56.16 | — | — | 52.29 | 13.45 | 0/12 skips |
| Paired Stage-1 vs 1+2 | `market1501_stride` (309 st) | 56.89 | 49.02 → 49.03 | — | 52.24 → 52.25 | cos 0.921 → 0.922 | ΔPG +0.01 |
| Paired Stage-1 vs 1+2 | `personx_stride` (482 st) | 66.52 | 61.73 → 61.69 | — | 60.59 → 60.59 | cos 0.921 → 0.921 | ΔPG +0.00 |
| Paired Stage-1 vs 1+2 | `msmt17_stride` (1284 st) | 26.79 | 23.30 → 23.31 | — | 24.57 → 24.57 | cos 0.915 → 0.915 | ΔPG +0.00 |

