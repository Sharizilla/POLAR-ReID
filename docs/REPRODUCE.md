# POLAR-ReID Reproducibility Guide & Command Matrix

This guide maps every **paper table, supplementary table, figure, and source checkpoint** to a single reproducible command. Both [`train/run_train.py`](../train/run_train.py) and [`test/run_test.py`](../test/run_test.py) support **two workflows**:
1. **IDE Mode**: Edit the `USER_CONFIG` dictionary at the top of the file and click Run.
2. **CLI Mode**: Override any option via terminal flags (examples below assume running from the repository root with `REID_DATA_ROOT=./data`).

> **Pretrained Checkpoints**: **5 primary source checkpoints** (CLIP-ReID ViT-B/16 & 120-epoch ResNet-50-IBN-a) plus **2 optional plain ResNet-50 BoT reference baselines** (`1.62 GiB` total) are hosted on Hugging Face Hub at [`Sanicee/POLAR-ReID`](https://huggingface.co/Sanicee/POLAR-ReID) and auto-resolved via `--ckpt auto:<preset>` (checks `./checkpoints` and `$REID_CKPT_DIR` first).  
> **Full Tables**: See the auto-generated summary tables in [`results/tables/paper_tables.md`](../results/tables/paper_tables.md).

---

## 1. Setup and CPU-Only Verification

| Goal | Command | Output / Expected Verification |
| :--- | :--- | :--- |
| Print compliant dataset setup guide | `python scripts/prepare_datasets.py --data_root ./data --guide` | Official download sources & folder layout (DukeMTMC-reID excluded; MSMT17 follows official EULA) |
| Verify all 5 benchmark splits locally | `python scripts/prepare_datasets.py --data_root ./data --verify` | Checks Market-1501, MSMT17, CUHK03-NP (Det/Lab), and PersonX counts & cameras → `[PASS]` |
| Pre-download all 7 HF checkpoints | `python scripts/prepare_datasets.py --ckpt_dir ./checkpoints --download_ckpts all` | Fetches all 7 `.pth` files (`1.62 GiB`); also accepts `clip` or `cnn` |
| **Quick integrity check (~10 s, CPU-only)** | `python test/run_test.py --task quick_verify --data_root ./data` *(add `--fig_dir /tmp/figs` to isolate regenerated figures)* | Verifies datasets, validates all 19 JSONs (`total_issues=0`; falls back to bundled `results/raw_json/` if `--out_dir` is empty), and regenerates **Figs. 1–5 & Fig. S-1** (skips Fig. 5 / Fig. S-1 if images are absent) |

---

## 2. Evaluation & Paper Table / Figure Matrix (`test/run_test.py`)

| Paper Artifact | Exact Command | Output Path (under `results/`) | Expected Results (RTX 3090, `bf16` tol. `±0.2%`) |
| :--- | :--- | :--- | :--- |
| **Table I (Left)** `MSMT17 → Market-1501` × 5 baselines | `python test/run_test.py --task table1_clip --dataset market1501 --data_root ./data` | `raw_json/market_competitor_pk.json` | STRIDE: Source `49.53` / SAR `50.22` / **POLAR Self-VL `56.86` (`PA_Z 49.06`)** / **SigLIP2 `57.30`**; i.i.d.: Self-VL `55.91` / SigLIP2 `56.88` |
| **Table I (Right)** `Market → MSMT17` (15 Cams, 1,284 steps) | `python test/run_test.py --task table1_clip --dataset msmt17 --data_root ./data` | `raw_json/msmt17_competitor_pk.json` | STRIDE: Source `23.60` / PRAISE `15.24` / **POLAR Self-VL `26.52` (`PA_Z 23.24`)** / **SigLIP2 `27.20`**; i.i.d.: SAR `PA_Z 15.08` vs **POLAR `PA_Z 23.66` / `PB 24.23`** |
| **Table II** CUHK03-D / CUHK03-L / `MS→PX` / `PX→M` | `python test/run_test.py --task table1_clip --dataset all --data_root ./data` *(pass `--dataset personx --run_chained` for Table IV PersonX Chained, or single target `cuhk03_detected`, `cuhk03_labeled`, `personx`, `personx_to_market`)* | `raw_json/*_pk.json` (all 6 pairs) | STRIDE: C3-D **`39.63`**, C3-L **`40.72`**, `MS→PX` **`69.11`** (i.i.d. **`72.17`**), `PX→M` **`38.85`** (i.i.d. **`40.95`**) |
| **Table III** Pure-Visual CNN (120ep `ResNet-50-IBN-a`) | `python test/run_test.py --task table3_cnn --dataset all --arch resnet50_ibn_a --data_root ./data` | `raw_json/resnet50_ibn_a_{market1501,msmt17}_pk.json` *(precomputed merged log: `raw_json/resnet50_ibna_cross_backbone_pk.json`)* | `MS→M` STRIDE: Source `34.20` / TEMP `4.86` / **POLAR `36.32`**; `M→MS` STRIDE: Source `4.16` / **POLAR `8.61` (`DRR +43.8%` vs Chained `-38.3%`)** |
| **Table V, Table S-VI & Fig. 4** 19-Run (7 Ablations + 8 Sensitivity + 4 Edge `B/Q`) | `python test/run_test.py --task table5_ablations --data_root ./data` | `raw_json/planb_unified_ablations.json` | 7 component ablations + 8 anchor/`K_NS`/`EMA β` sweeps + 4 Edge `B=16/32` (`56.96–56.97`), `Q=512/1024` (`55.18–57.00`) |
| **Table VI** Reverse Camera Streams & 3-Seed i.i.d. | `python test/run_test.py --task table6_robustness --dataset all --data_root ./data` | `raw_json/tcsvt_efficiency_robustness.json` | Reverse Market **`~56.7`**, Reverse MSMT17 **`~27.5`**; 3-Seed Market i.i.d. **`~56.1 ± 0.4`** |
| **Table VII** Peak VRAM, Latency & Throughput | `python test/run_test.py --task table7_efficiency --data_root ./data` | `raw_json/tcsvt_efficiency_robustness.json` | LayerNorm TTA `~4.0 GB` vs **POLAR Self-VL `~2.52 GB` / `~178.4 FPS`** (`~1.47 GB` lower VRAM) and **SigLIP2 `~122.3 FPS`** (`+0.94 GB`) |
| **Table S-VII** Plug-and-Play **OH-PGDU** (γ = 0) | `python test/run_test.py --task supp_plugandplay --dataset all --data_root ./data` | `raw_json/pgdu_plugandplay_audit.json` | Causal `PA_Z` gain: `TEMP*` **`+5.23% / +3.36%`**, `SAR` **`+6.60% / +6.81% / +8.03%`** |
| **Table S-VIII** Wide-Window, Queue-Fairness, Burst & Stage-1/2 Audits | `python scripts/run_reviewer_defense_checks.py --data_root ./data` | `raw_json/reviewer_defense_checks.json` | 2×-wider `[ρ_lo, ρ_hi]` stability (`56.87–56.93` Market / `23.28–24.01` MSMT i.i.d.), `TEMP*/SAR+Reservoir` controls, `11/12` burst-guard triggers, & 3-horizon paired Stage-1 vs. 1+2 audit |
| **Table IV, Figs. 2, 3, 5, Fig. S-1 & Tables S-II/S-III** Telemetry | `python test/run_test.py --task telemetry --dataset all --data_root ./data` | `raw_json/paper_telemetry.json` | Step-by-step drift trajectories, per-camera EOS (6/15 cams, incl. `SAR`), & Top-5 qualitative retrieval strips |
| **Sec. III-C / III-D / IV-C / S-VI-A** Zero-Shot ORPS & Stream-Density Diagnostics | `python test/run_test.py --task orps_diag --dataset msmt17 --data_root ./data` *(or `scripts/run_orps_diagnostics.py`; add `--skip_siglip2` for Self-VL only)* | `orps_diagnostics_out.json` | Verifies ORPS `ρ_color ≡ 1.000` vs. SigLIP2 naive SVD-r5 (`0.866`), Top-10% FP purity (`79.33%–82.94%`), online hard-neg purity, and STRIDE vs. i.i.d. Top-24 TP density & Eq. (7) `ρ̄₀` |
| **JSON Integrity Check & Summary Tables** | `python test/audit_results.py --outputs_dir results/raw_json --write_markdown results/tables/paper_tables.md` | `tables/paper_tables.md` | Checks 0 NaN/Inf & `lr=0` exact identity across all JSONs and regenerates Markdown tables |
| **Paper Figures (Figs. 1–5 & Fig. S-1)** | `python test/run_test.py --task figures --data_root ./data` | `figures/fig0~fig5.(pdf\|png)` | Vector PDFs + 300 DPI PNGs directly from stored JSONs (incl. extra overview plot `fig3_bidirectional_streaming_overview` & Supp. Fig. S-1) |
| **Full End-to-End Reproduction** | `REID_DATA_ROOT=./data POLAR_OUT_DIR=/tmp/polar_fresh/raw_json bash scripts/reproduce_all.sh` *(auto-isolates JSONs, tables & figures under `/tmp/polar_fresh/`; default `results/raw_json` resumes existing JSONs; `test/run_test.py --task all` equivalent)* | All JSONs, tables & figures | Runs every benchmark (incl. PersonX Chained, MSMT17 Fig. 4c presets & `pure_visual_adaptive`), ablation, robustness, efficiency, plug-and-play, telemetry, ORPS diagnostics & plotting stage |

---

## 3. Source-Domain Training Matrix (`train/run_train.py`)

| Target Checkpoint | Exact Command | Saved File (`./checkpoints/`) | Expected In-Domain Val (mAP / R-1) |
| :--- | :--- | :--- | :--- |
| CLIP-ReID ViT-B/16 (PersonX, 60ep) | `python train/run_train.py --backbone clipreid_vit_b16 --dataset personx --data_root ./data` | `PersonX_clipreid_ViT-B-16_60.pth` | **90.09% / 96.14%** |
| CLIP-ReID ViT-B/16 (Market / MSMT17, 60ep) | `python train/run_train.py --backbone clipreid_vit_b16 --dataset market1501 --data_root ./data` | `{Dataset}_clipreid_ViT-B-16_60.pth` | Matches official CLIP-ReID `stride=16` key layout |
| Pure-Visual `ResNet-50-IBN-a` (MSMT17, 120ep) | `python train/run_train.py --backbone resnet50_ibn_a --dataset msmt17 --data_root ./data` | `MSMT17_resnet50_ibn_a_120.pth` | **43.20% / 71.71%** (cross-domain `MS→M`: `34.20% / 63.63%`) |
| Pure-Visual `ResNet-50-IBN-a` (Market, 120ep) | `python train/run_train.py --backbone resnet50_ibn_a --dataset market1501 --data_root ./data` | `Market1501_resnet50_ibn_a_120.pth` | **51.30% / 83.88%** (cross-domain `M→MS`: `4.16% / 15.65%`) |
| *Optional Ref.* Plain `ResNet-50 BoT` (60ep, Sec. IV-D) | `python train/run_train.py --backbone resnet50_bot --dataset market1501 --data_root ./data` | `{Dataset}_resnet50_bot_60.pth` | **71.87% / 87.44%** (MSMT17: `39.60% / 66.40%`) |
| **10-Second Smoke Test (CI / Env Check)** | `python train/run_train.py --backbone resnet50_ibn_a --dataset market1501 --data_root ./data --epochs 1 --max_steps 5 --skip_eval` *(add `--no_pretrained` for offline init)* | `Market1501_resnet50_ibn_a_1.pth` | Verifies loader, `bf16` training, and checkpoint save in seconds |

> **Offline vs. From-Scratch Init Note**: Streaming TTA evaluation (`test/run_test.py`) uses our inlined `ResNet-50-IBN-a` implementation with `pretrained=False` and runs completely offline (empty `TORCH_HOME`, zero `torch.hub` access). Source-domain training from scratch (`train/run_train.py`) fetches the ImageNet-1K ResNet-50-IBN-a init weights (`97.7 MiB`) once into `$TORCH_HOME/hub/checkpoints/` unless `--no_pretrained` is passed.

---

## 4. Spot-Check and Custom Evaluation Recipes

```bash
# 1. Spot-check only Source-Only + POLAR-ReID (Self-VL) on Market-1501 STRIDE (~4 min on 1x GPU)
#    Writes to /tmp/ so existing JSONs under results/raw_json/ stay untouched.
python test/run_test.py \
  --task table1_clip --dataset market1501 --data_root ./data \
  --method source_only,polar_adaptive_self \
  --stream stride_cam_seq \
  --out_dir /tmp/polar_spotcheck --no_resume

# 2. Spot-check pure-visual CNN Table III subset on Market-1501 STRIDE (~4 min on 1x GPU)
#    Valid table3_cnn --method values: source_only, temp_2dbn, temp_2dbn_stats,
#    pure_visual, polar_siglip2, chained_2048d (or "all").
python test/run_test.py \
  --task table3_cnn --dataset market1501 --arch resnet50_ibn_a --data_root ./data \
  --method source_only,pure_visual,polar_siglip2 \
  --stream stride_cam_seq \
  --out_dir /tmp/polar_spotcheck_cnn --no_resume

# 3. Skip external SigLIP 2-NaFlex referee (zero extra model download, faster)
python test/run_test.py --task table1_clip --dataset msmt17 --data_root ./data --skip_siglip2 --out_dir /tmp/polar_spotcheck --no_resume

# 4. Evaluate your own freshly trained checkpoint instead of HF Hub weights
python test/run_test.py \
  --task table3_cnn --dataset market1501 --arch resnet50_ibn_a --data_root ./data \
  --ckpt ./checkpoints/MSMT17_resnet50_ibn_a_120.pth \
  --out_dir /tmp/polar_custom_ckpt --no_resume
```

> **Reproducibility Note**: Under PyTorch `bfloat16` mixed precision on different GPU models/CUDA versions, small `±0.1%–0.2%` floating-point variance across runs is normal, while deterministic baselines (`Source-Only`, `TEMP*`, `PRAISE`, `CoTTA`, `SAR`, `OH-PGDU` plug-and-play) match within `±0.02%`. Every individual streaming run resets its per-run RNG seed (`--seed 42`) for order-independent reproducibility.
