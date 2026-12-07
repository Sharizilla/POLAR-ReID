"""Unified Source-Domain Training Entry Point for POLAR-ReID (CLIP-ReID ViT-B/16 & Pure-Visual ResNet-50-IBN-a/BoT).

Reviewer Quickstart (Two Ways to Run):
    1. Edit `USER_CONFIG` below in your IDE and click Run (`python train/run_train.py`).
    2. Or override any parameter from the terminal:
       python train/run_train.py --backbone clipreid_vit_b16 --dataset personx --data_root ./data
       python train/run_train.py --backbone resnet50_ibn_a --dataset msmt17 --data_root ./data
       python train/run_train.py --backbone resnet50_ibn_a --dataset market1501 --epochs 1 --max_steps 5  # fast smoke test

All saved `.pth` checkpoints load directly into `test/run_test.py`, `test/run_benchmark.py`, and `test/run_resnet50_pk.py`.
"""
from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as tvm
import torchvision.transforms.v2 as T
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.datasets import ReIDImageDataset, load_reid_dataset
from core.metrics import evaluate_reid_gpu
from core.utils import make_progress, save_training_curve
from train.train_source import (
    CLIPReIDTrainModule,
    RandomIdentitySampler,
    batch_hard_triplet_loss,
    evaluate_source_model,
    init_clipreid_visual_from_hf,
)

# =============================================================================
# USER CONFIG — Edit here and run `python train/run_train.py` directly.
# =============================================================================
USER_CONFIG = {
    "backbone": "clipreid_vit_b16",   # "clipreid_vit_b16" | "resnet50_ibn_a" | "resnet50_bot"
    "dataset": "market1501",          # "market1501" | "msmt17" | "cuhk03_detected" | "cuhk03_labeled" | "personx"
    "data_root": os.environ.get("REID_DATA_ROOT", "./data"),
    "output_dir": "./checkpoints",
    "clip_backbone": os.environ.get("CLIP_BACKBONE", "openai/clip-vit-base-patch16"),
    "epochs": None,                   # None -> 60 (clipreid_vit_b16 / resnet50_bot) or 120 (resnet50_ibn_a)
    "batch_size": 64,
    "num_instances": 4,
    "lr": None,                       # None -> default (5e-6 for CLIP-ReID Stage-2, 3.5e-4 for ResNet-50)
    "seed": 42,
    "num_workers": 6,
    "max_steps": 0,                   # >0 caps steps per epoch for quick CI / smoke testing
    "skip_eval": False,
}


class ResNet50BoTModel(nn.Module):
    """Standard ReID Bag-of-Tricks 2048-D CNN (last_stride=1 + BNNeck), supporting ResNet-50-IBN-a & ResNet-50."""

    def __init__(self, arch: str = "resnet50_ibn_a", num_classes: int = 0, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        if arch == "resnet50_ibn_a":
            from core.models import build_resnet50_ibn_a
            base = build_resnet50_ibn_a(pretrained=pretrained)
        elif arch == "resnet50_bot":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            base = tvm.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported CNN arch: {arch}")

        base.layer4[0].conv2.stride = (1, 1)
        base.layer4[0].downsample[0].stride = (1, 1)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.bottleneck = nn.BatchNorm1d(2048)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False) if num_classes > 0 else None
        if self.classifier is not None:
            nn.init.normal_(self.classifier.weight, std=0.001)

    def forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.gap(x).flatten(1)

    def forward(self, x: torch.Tensor):
        f = self.forward_backbone(x).float()
        bn_f = self.bottleneck(f)
        if self.training and self.classifier is not None:
            return self.classifier(bn_f), f
        return bn_f


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_clipreid(
    dataset: str,
    data_root: str,
    output_dir: str,
    clip_backbone: str,
    epochs: int,
    batch_size: int,
    num_instances: int,
    lr: Optional[float],
    seed: int,
    num_workers: int,
    max_steps: int,
    skip_eval: bool,
) -> str:
    cfg_path = os.path.join(REPO_ROOT, "configs", "train", "clipreid_vit_b16.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== [TRAIN] CLIP-ReID ViT-B/16 | dataset={dataset} | epochs={epochs} | max_steps={max_steps} ===", flush=True)

    ds = load_reid_dataset(dataset, data_root)
    unique_pids = sorted({s.pid for s in ds.train})
    pid2label = {p: i for i, p in enumerate(unique_pids)}
    num_classes = len(unique_pids)
    print(f"Loaded {dataset}: train={len(ds.train)} ({num_classes} IDs) | query={len(ds.query)} | gallery={len(ds.gallery)}", flush=True)

    visual, logit_scale = init_clipreid_visual_from_hf(clip_backbone, h_res=16, w_res=8)
    model = CLIPReIDTrainModule(visual, num_classes=num_classes).to(device)

    train_ds = ReIDImageDataset(ds.train, mode="resize_256x128")
    mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
    gpu_aug = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.Pad(10),
        T.RandomCrop((256, 128)),
        T.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3)),
    ])

    text_prototypes = torch.zeros((num_classes, 512), dtype=torch.float32, device=device)
    if cfg["stage1_prompt"]["enabled"]:
        print("[Stage 1] Computing frozen CLIP-aligned per-ID prototypes...", flush=True)
        model.eval()
        counts = torch.zeros(num_classes, dtype=torch.float32, device=device)
        s1_loader = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=True)
        s1_total = min(len(s1_loader), max_steps) if max_steps > 0 else len(s1_loader)
        pbar_s1 = make_progress(enumerate(s1_loader), total=s1_total, desc="Stage1 proto", unit="batch")
        with torch.no_grad():
            for bi, (imgs_u8, pids, _, _) in pbar_s1:
                x = (imgs_u8.to(device, non_blocking=True).float() / 255.0 - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                    _, f512, _ = model.image_encoder(x)
                f512 = F.normalize(f512.float(), dim=-1)
                lbls = torch.tensor([pid2label[int(p)] for p in pids.tolist()], dtype=torch.long, device=device)
                text_prototypes.index_add_(0, lbls, f512)
                counts.index_add_(0, lbls, torch.ones_like(lbls, dtype=torch.float32))
                if max_steps > 0 and bi + 1 >= max_steps:
                    break
        pbar_s1.close()
        text_prototypes = F.normalize(text_prototypes / counts.clamp_min(1.0).unsqueeze(1), dim=-1)

    s2 = cfg["stage2_visual"]
    sampler = RandomIdentitySampler(ds.train, batch_size=batch_size, num_instances=num_instances, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)

    base_lr = float(lr if lr is not None else s2["lr"])
    fc_mult = float(s2["fc_lr_mult"])
    params = [
        {"params": list(model.image_encoder.parameters()), "lr": base_lr},
        {"params": list(model.bottleneck.parameters()) + list(model.bottleneck_proj.parameters()) + list(model.classifier.parameters()) + list(model.classifier_proj.parameters()), "lr": base_lr * fc_mult},
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=float(s2["weight_decay"]))
    ce_loss = nn.CrossEntropyLoss(label_smoothing=float(cfg["model"]["label_smoothing"]))

    def _lr_lambda(ep: int) -> float:
        warm = max(1, int(s2["warmup_epochs"]))
        if ep < warm:
            return 0.1 + 0.9 * (ep + 1) / warm
        factor = 1.0
        for m in s2["milestones"]:
            if ep >= m:
                factor *= float(s2["gamma"])
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    w_id = float(cfg["model"]["id_loss_weight"])
    w_tri = float(cfg["model"]["triplet_loss_weight"])
    w_i2t = float(cfg["model"]["i2t_loss_weight"])
    margin = float(cfg["model"]["triplet_margin"])
    scale_t = min(logit_scale, 30.0)

    os.makedirs(output_dir, exist_ok=True)
    _ds_prefix = {
        "market1501": "Market1501",
        "msmt17": "MSMT17",
        "personx": "PersonX",
        "cuhk03_detected": "CUHK03_Detected",
        "cuhk03_labeled": "CUHK03_Labeled",
    }.get(dataset, dataset)
    ckpt_out = os.path.join(output_dir, f"{_ds_prefix}_clipreid_ViT-B-16_{epochs}.pth")

    t0 = time.time()
    history: List[Dict] = []
    ep_steps = min(len(train_loader), max_steps) if max_steps > 0 else len(train_loader)
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_steps = 0.0, 0
        cur_lr = optimizer.param_groups[0]["lr"]
        pbar = make_progress(enumerate(train_loader, start=1), total=ep_steps, desc=f"CLIP Ep {ep:02d}/{epochs:02d}", unit="step")
        for step, (imgs_u8, pids, _, _) in pbar:
            imgs = (gpu_aug(imgs_u8.to(device, non_blocking=True).float() / 255.0) - mean) / std
            lbls = torch.tensor([pid2label[int(p)] for p in pids.tolist()], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits_list, feats_list, f512 = model(imgs)
            loss_id = sum(ce_loss(lg.float(), lbls) for lg in logits_list)
            loss_tri = sum(batch_hard_triplet_loss(ft, lbls, margin=margin) for ft in feats_list)
            loss_i2t = ce_loss(scale_t * (F.normalize(f512.float(), dim=-1) @ text_prototypes.t()), lbls) if cfg["stage1_prompt"]["enabled"] else 0.0
            loss = w_id * loss_id + w_tri * loss_tri + w_i2t * loss_i2t
            loss.backward()
            optimizer.step()
            lv = float(loss.item())
            tot_loss += lv
            n_steps += 1
            pbar.set_postfix_str(f"loss={tot_loss/n_steps:.3f} lr={cur_lr:.1e}")
            if max_steps > 0 and step >= max_steps:
                break
        pbar.close()
        scheduler.step()
        avg_loss = tot_loss / max(1, n_steps)
        rec = {"epoch": ep, "loss": round(avg_loss, 4), "lr": cur_lr, "elapsed_sec": round(time.time() - t0, 1)}
        print(f"  [CLIP-ReID Ep {ep:02d}/{epochs:02d}] steps={n_steps} loss={avg_loss:.4f} lr={cur_lr:.2e} ({rec['elapsed_sec']}s)", flush=True)
        if not skip_eval and (ep % int(s2["eval_every"]) == 0 or ep == epochs):
            metrics = evaluate_source_model(model, ds, device=device)
            rec["val_mAP"] = round(metrics["mAP"], 2)
            rec["val_R1"] = round(metrics["Rank-1"], 2)
            print(f"    -> In-Domain Val ({dataset}): mAP={metrics['mAP']:.2f}% | Rank-1={metrics['Rank-1']:.2f}%", flush=True)
        history.append(rec)

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_out)
    h_json, h_png = save_training_curve(history, ckpt_out.rsplit(".", 1)[0], title=f"CLIP-ReID ViT-B/16 Source Training ({dataset})")
    print(f"=== Saved CLIP-ReID checkpoint -> {ckpt_out} | curve -> {h_png} ===", flush=True)
    del model, optimizer, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_out


def train_resnet50_cnn(
    arch: str,
    dataset: str,
    data_root: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    num_instances: int,
    lr: Optional[float],
    seed: int,
    num_workers: int,
    max_steps: int,
    skip_eval: bool,
    pretrained: bool = True,
) -> str:
    _set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== [TRAIN] Pure-Visual {arch} (2048-D BoT) | dataset={dataset} | epochs={epochs} | max_steps={max_steps} | pretrained={pretrained} ===", flush=True)

    ds = load_reid_dataset(dataset, data_root)
    pids = sorted({s.pid for s in ds.train})
    pid2lbl = {p: i for i, p in enumerate(pids)}
    model = ResNet50BoTModel(arch=arch, num_classes=len(pids), pretrained=pretrained).to(device)
    print(f"Loaded {dataset}: train={len(ds.train)} ({len(pids)} IDs) | query={len(ds.query)} | gallery={len(ds.gallery)}", flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    aug = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.15, saturation=0.15, hue=0.0),
        T.Pad(10),
        T.RandomCrop((256, 128)),
        T.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3)),
    ])
    train_ds = ReIDImageDataset(ds.train, mode="resize_256x128")
    sampler = RandomIdentitySampler(ds.train, batch_size=batch_size, num_instances=num_instances, seed=seed)
    loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr if lr is not None else 3.5e-4), weight_decay=5e-4)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    def _lrl(ep: int) -> float:
        if ep < 10:
            return 0.01 + 0.99 * (ep + 1) / 10.0
        if epochs > 80:
            if ep >= 100:
                return 0.01
            if ep >= 70:
                return 0.03
            if ep >= 40:
                return 0.1
            return 1.0
        if ep >= 50:
            return 0.01
        if ep >= 30:
            return 0.1
        return 1.0

    def _eval_cnn() -> Dict[str, float]:
        model.eval()
        def _ext(samples):
            ld = DataLoader(ReIDImageDataset(samples, mode="resize_256x128"), batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=True)
            fs, ps, cs = [], [], []
            with torch.no_grad():
                for iu, pb, cb, _ in ld:
                    x = (iu.to(device, non_blocking=True).float() / 255.0 - mean) / std
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                        f = model(x)
                    fs.append(F.normalize(f.float(), dim=-1).cpu())
                    ps.append(pb)
                    cs.append(cb)
            return torch.cat(fs, dim=0), torch.cat(ps, dim=0), torch.cat(cs, dim=0)
        qf, qp, qc = _ext(ds.query)
        gf, gp, gc_t = _ext(ds.gallery)
        return evaluate_reid_gpu(qf, qp, qc, gf, gp, gc_t, device=device)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lrl)
    t0 = time.time()
    history: List[Dict] = []
    ep_steps = min(len(loader), max_steps) if max_steps > 0 else len(loader)
    eval_every = 30 if epochs >= 60 else max(1, epochs)
    for ep in range(1, epochs + 1):
        model.train()
        lsum, nst = 0.0, 0
        cur_lr = opt.param_groups[0]["lr"]
        pbar = make_progress(enumerate(loader, start=1), total=ep_steps, desc=f"{arch} Ep {ep:03d}/{epochs:03d}", unit="step")
        for step, (imgs_u8, p_b, _, _) in pbar:
            x = (aug(imgs_u8.to(device, non_blocking=True).float() / 255.0) - mean) / std
            lbl = torch.tensor([pid2lbl[int(v)] for v in p_b.tolist()], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits, feat = model(x)
            loss = ce(logits.float(), lbl) + batch_hard_triplet_loss(feat, lbl, margin=0.3)
            loss.backward()
            opt.step()
            lsum += float(loss.item())
            nst += 1
            pbar.set_postfix_str(f"loss={lsum/nst:.3f} lr={cur_lr:.1e}")
            if max_steps > 0 and step >= max_steps:
                break
        pbar.close()
        sched.step()
        avg_loss = lsum / max(1, nst)
        rec = {"epoch": ep, "loss": round(avg_loss, 4), "lr": cur_lr, "elapsed_sec": round(time.time() - t0, 1)}
        print(f"  [{arch} {dataset} Ep {ep:03d}/{epochs:03d}] steps={nst} loss={avg_loss:.4f} lr={cur_lr:.2e} ({rec['elapsed_sec']}s)", flush=True)
        if not skip_eval and (ep % eval_every == 0 or ep == epochs):
            val_res = _eval_cnn()
            rec["val_mAP"] = round(val_res["mAP"], 2)
            rec["val_R1"] = round(val_res["Rank-1"], 2)
            print(f"    -> In-Domain Val ({dataset}): mAP={val_res['mAP']:.2f}% | Rank-1={val_res['Rank-1']:.2f}%", flush=True)
        history.append(rec)

    os.makedirs(output_dir, exist_ok=True)
    _ds_prefix = {
        "market1501": "Market1501",
        "msmt17": "MSMT17",
        "personx": "PersonX",
        "cuhk03_detected": "CUHK03_Detected",
        "cuhk03_labeled": "CUHK03_Labeled",
    }.get(dataset, dataset)
    ckpt_out = os.path.join(output_dir, f"{_ds_prefix}_{arch}_{epochs}.pth")
    torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("classifier.")}, ckpt_out)
    _, h_png = save_training_curve(history, ckpt_out.rsplit(".", 1)[0], title=f"{arch} Source Training ({dataset})")
    print(f"=== Saved {arch} checkpoint -> {ckpt_out} | curve -> {h_png} ===", flush=True)
    del model, opt, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Unified Source-Domain Training Entry Point")
    parser.add_argument("--backbone", type=str, default=USER_CONFIG["backbone"], choices=["clipreid_vit_b16", "resnet50_ibn_a", "resnet50_bot"])
    parser.add_argument("--dataset", type=str, default=USER_CONFIG["dataset"], choices=["market1501", "msmt17", "cuhk03_detected", "cuhk03_labeled", "personx"])
    parser.add_argument("--data_root", type=str, default=USER_CONFIG["data_root"])
    parser.add_argument("--output_dir", type=str, default=USER_CONFIG["output_dir"])
    parser.add_argument("--clip_backbone", type=str, default=USER_CONFIG["clip_backbone"])
    parser.add_argument("--epochs", type=int, default=USER_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=USER_CONFIG["batch_size"])
    parser.add_argument("--num_instances", type=int, default=USER_CONFIG["num_instances"])
    parser.add_argument("--lr", type=float, default=USER_CONFIG["lr"])
    parser.add_argument("--seed", type=int, default=USER_CONFIG["seed"])
    parser.add_argument("--num_workers", type=int, default=USER_CONFIG["num_workers"])
    parser.add_argument("--max_steps", type=int, default=USER_CONFIG["max_steps"], help="Cap steps/epoch for quick smoke tests (0=full)")
    parser.add_argument("--skip_eval", action="store_true", default=USER_CONFIG["skip_eval"])
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet-1K CNN init download (useful for offline smoke tests)")
    args = parser.parse_args(argv)

    default_ep = 120 if args.backbone == "resnet50_ibn_a" else 60
    epochs = args.epochs if args.epochs is not None else default_ep

    if args.backbone == "clipreid_vit_b16":
        train_clipreid(
            dataset=args.dataset, data_root=args.data_root, output_dir=args.output_dir,
            clip_backbone=args.clip_backbone, epochs=epochs, batch_size=args.batch_size,
            num_instances=args.num_instances, lr=args.lr, seed=args.seed,
            num_workers=args.num_workers, max_steps=args.max_steps, skip_eval=args.skip_eval,
        )
    else:
        train_resnet50_cnn(
            arch=args.backbone, dataset=args.dataset, data_root=args.data_root,
            output_dir=args.output_dir, epochs=epochs, batch_size=args.batch_size,
            num_instances=args.num_instances, lr=args.lr, seed=args.seed,
            num_workers=args.num_workers, max_steps=args.max_steps, skip_eval=args.skip_eval,
            pretrained=not args.no_pretrained,
        )


if __name__ == "__main__":
    main()
