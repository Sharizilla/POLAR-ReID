---
license: mit
tags:
  - person-re-identification
  - test-time-adaptation
  - streaming-reid
  - vision-language
  - clip-reid
  - resnet50
  - resnet50-ibn-a
  - polar-decomposition
  - market-1501
  - msmt17
  - cuhk03-np
  - personx
---

# POLAR-ReID Model Hub (`Sanicee/POLAR-ReID`)

Official pretrained source checkpoints for **POLAR-ReID** (*Polar One-Hop Long-Horizon Anchored Test-Time Adaptation for Streaming Person Re-Identification*, prepared for IEEE TCSVT).

> **Code, Configs, Result Logs & Figures**: [github.com/Sharizilla/POLAR-ReID](https://github.com/Sharizilla/POLAR-ReID)

## Hosted Checkpoints (5 Primary Backbones + 2 Optional Reference Baselines)

| Role | Backbone (Dim, Size) | Source | Val mAP / R-1 | `--ckpt` Alias |
| :--- | :--- | :---: | :---: | :--- |
| **Primary (T1–2)** | CLIP-ReID ViT-B/16 (`1280-D`, 488 MiB) | MSMT17 | Official | `auto:msmt17_clipreid` |
| **Primary (T1–2)** | CLIP-ReID ViT-B/16 (`1280-D`, 484 MiB) | Market | Official | `auto:market1501_clipreid` |
| **Primary (T2)** | CLIP-ReID ViT-B/16 (`1280-D`, 331 MiB) | PersonX | 90.09 / 96.14 | `auto:personx_clipreid` |
| **Primary (T3)** | ResNet-50-IBN-a 120ep (`2048-D`, 90 MiB) | MSMT17 | 43.20 / 71.71 | `auto:msmt17_resnet50_ibn_a` |
| **Primary (T3)** | ResNet-50-IBN-a 120ep (`2048-D`, 90 MiB) | Market | 51.30 / 83.88 | `auto:market1501_resnet50_ibn_a` |
| *Optional (IV-D)* | Plain ResNet-50 BoT 60ep (`2048-D`, 90 MiB) | MSMT17 | 39.60 / 66.40 | `auto:msmt17_resnet50_bot` |
| *Optional (IV-D)* | Plain ResNet-50 BoT 60ep (`2048-D`, 90 MiB) | Market | 71.87 / 87.44 | `auto:market1501_resnet50_bot` |

## Automatic Download and Reproduction

`scripts/prepare_datasets.py` and `test/run_test.py` resolve checkpoints automatically via `huggingface_hub` (no manual Google Drive links required):

```bash
git clone https://github.com/Sharizilla/POLAR-ReID.git
cd POLAR-ReID
# Install PyTorch 2.5–2.9 matching your CUDA driver first, then remaining dependencies
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 0. Verify compliant datasets & pre-download all 7 checkpoints
python scripts/prepare_datasets.py --data_root ./data --verify --download_ckpts all

# 1. CLIP-ReID ViT-B/16: fresh GPU run into ./fresh_runs (pass --no_resume to bypass precomputed logs)
python test/run_test.py --task table1_clip --dataset market1501 --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task table1_clip --dataset msmt17 --data_root ./data --out_dir ./fresh_runs --no_resume

# 2. CNN-based Backbone Generality: 120-epoch ResNet-50-IBN-a (2048-D, Layer3+4 Conv-LoRA)
python test/run_test.py --task table3_cnn --dataset all --arch resnet50_ibn_a --data_root ./data --out_dir ./fresh_runs --no_resume

# 3. Ablations, Edge Sensitivity, Robustness, Efficiency, Plug-and-Play, Telemetry & ORPS Diagnostics
python test/run_test.py --task table5_ablations --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task table6_robustness --dataset all --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task table7_efficiency --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task supp_plugandplay --dataset all --data_root ./data --out_dir ./fresh_runs --no_resume
python test/run_test.py --task telemetry --data_root ./data --dataset all --out_dir ./fresh_runs --no_resume
python test/run_test.py --task orps_diag --dataset msmt17 --data_root ./data --out_dir ./fresh_runs --no_resume
```

## Ethical Compliance

In accordance with community privacy guidelines, **DukeMTMC-reID is excluded**. All experiments use public academic benchmarks (Market-1501, MSMT17, CUHK03-NP, and PersonX).
