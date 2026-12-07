"""Clean, YAML-driven CLIP-ReID ViT-B/16 source-domain trainer (modern PyTorch + bf16).

Usage:
    # Train on Market-1501 (edit configs/train/clipreid_vit_b16.yaml or pass --dataset):
    python train/train_source.py --config configs/train/clipreid_vit_b16.yaml --dataset market1501 --data_root ./data

    # Train on PersonX (synthetic-to-real source) or CUHK03-NP or MSMT17:
    python train/train_source.py --config configs/train/clipreid_vit_b16.yaml --dataset personx --data_root ./data

Saved checkpoints match official CLIP-ReID ViT-B/16 key conventions (`image_encoder.*`,
`bottleneck.*`, `bottleneck_proj.*`) and load seamlessly into `test/run_benchmark.py`.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
import torchvision.transforms.v2 as T
from transformers import CLIPModel
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.datasets import ReIDImageDataset, ReIDSample, load_reid_dataset
from core.metrics import evaluate_reid_gpu
from core.models import _CLIPReIDVisual
from core.utils import make_progress, save_training_curve


class RandomIdentitySampler(Sampler[int]):
    """Standard ReID PK sampler (P identities x K instances per batch)."""

    def __init__(self, samples: List[ReIDSample], batch_size: int, num_instances: int, seed: int = 42):
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic: Dict[int, List[int]] = defaultdict(list)
        for idx, s in enumerate(samples):
            self.index_dic[s.pid].append(idx)
        self.pids = sorted(self.index_dic.keys())
        self.rng = random.Random(seed)
        self._length = len(self.pids) * self.num_instances

    def __iter__(self):
        batch_idxs_dict: Dict[int, List[List[int]]] = {}
        for pid in self.pids:
            idxs = list(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = idxs + self.rng.choices(idxs, k=self.num_instances - len(idxs))
            self.rng.shuffle(idxs)
            batches = [idxs[i : i + self.num_instances] for i in range(0, len(idxs) - self.num_instances + 1, self.num_instances)]
            batch_idxs_dict[pid] = batches

        avai_pids = [p for p in self.pids if batch_idxs_dict[p]]
        final_idxs: List[int] = []
        while len(avai_pids) >= self.num_pids_per_batch:
            selected = self.rng.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected:
                final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if not batch_idxs_dict[pid]:
                    avai_pids.remove(pid)
        self._length = len(final_idxs)
        return iter(final_idxs)

    def __len__(self) -> int:
        return self._length


def init_clipreid_visual_from_hf(clip_hf_id: str, h_res: int = 16, w_res: int = 8) -> Tuple[_CLIPReIDVisual, float]:
    """Transfer HuggingFace OpenAI CLIP ViT-B/16 weights into official-layout `_CLIPReIDVisual`."""
    hf_clip = CLIPModel.from_pretrained(clip_hf_id)
    v = hf_clip.vision_model
    visual = _CLIPReIDVisual(h_res=h_res, w_res=w_res, patch_size=16, stride_size=16, width=768, layers=12, heads=12, output_dim=512)

    with torch.no_grad():
        visual.conv1.weight.copy_(v.embeddings.patch_embedding.weight)
        visual.class_embedding.copy_(v.embeddings.class_embedding)

        # 2D bicubic interpolation of positional embedding: 14x14 -> (h_res x w_res)
        pos_old = v.embeddings.position_embedding.weight  # [197, 768]
        cls_pos = pos_old[:1]
        grid_old = pos_old[1:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
        grid_new = F.interpolate(grid_old, size=(h_res, w_res), mode="bicubic", align_corners=False)
        pos_new = torch.cat([cls_pos, grid_new.permute(0, 2, 3, 1).reshape(h_res * w_res, 768)], dim=0)
        visual.positional_embedding.copy_(pos_new)

        visual.ln_pre.weight.copy_(v.pre_layrnorm.weight)
        visual.ln_pre.bias.copy_(v.pre_layrnorm.bias)
        visual.ln_post.weight.copy_(v.post_layernorm.weight)
        visual.ln_post.bias.copy_(v.post_layernorm.bias)
        visual.proj.copy_(hf_clip.visual_projection.weight.t())

        for i, blk in enumerate(visual.transformer.resblocks):
            src = v.encoder.layers[i]
            blk.ln_1.weight.copy_(src.layer_norm1.weight)
            blk.ln_1.bias.copy_(src.layer_norm1.bias)
            qkv_w = torch.cat([src.self_attn.q_proj.weight, src.self_attn.k_proj.weight, src.self_attn.v_proj.weight], dim=0)
            qkv_b = torch.cat([src.self_attn.q_proj.bias, src.self_attn.k_proj.bias, src.self_attn.v_proj.bias], dim=0)
            blk.attn.in_proj_weight.copy_(qkv_w)
            blk.attn.in_proj_bias.copy_(qkv_b)
            blk.attn.out_proj.weight.copy_(src.self_attn.out_proj.weight)
            blk.attn.out_proj.bias.copy_(src.self_attn.out_proj.bias)
            blk.ln_2.weight.copy_(src.layer_norm2.weight)
            blk.ln_2.bias.copy_(src.layer_norm2.bias)
            blk.mlp.c_fc.weight.copy_(src.mlp.fc1.weight)
            blk.mlp.c_fc.bias.copy_(src.mlp.fc1.bias)
            blk.mlp.c_proj.weight.copy_(src.mlp.fc2.weight)
            blk.mlp.c_proj.bias.copy_(src.mlp.fc2.bias)

    logit_scale = float(hf_clip.logit_scale.exp().item())
    del hf_clip
    return visual, logit_scale


class CLIPReIDTrainModule(nn.Module):
    """Exact CLIP-ReID Stage-2 trainable architecture with official checkpoint key layout."""

    def __init__(self, image_encoder: _CLIPReIDVisual, num_classes: int):
        super().__init__()
        self.image_encoder = image_encoder
        self.bottleneck = nn.BatchNorm1d(768)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck_proj = nn.BatchNorm1d(512)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.classifier = nn.Linear(768, num_classes, bias=False)
        self.classifier_proj = nn.Linear(512, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.normal_(self.classifier_proj.weight, std=0.001)

    def forward(self, x: torch.Tensor):
        feat_768, feat_512, _ = self.image_encoder(x)
        bn_768 = self.bottleneck(feat_768.float())
        bn_512 = self.bottleneck_proj(feat_512.float())
        if self.training:
            return [self.classifier(bn_768), self.classifier_proj(bn_512)], [feat_768.float(), feat_512.float()], feat_512.float()
        return torch.cat([bn_768, bn_512], dim=-1)


def batch_hard_triplet_loss(feats: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Euclidean batch-hard triplet loss in fp32."""
    x = feats.float()
    dist = torch.cdist(x, x, p=2.0)
    same = labels.unsqueeze(1) == labels.unsqueeze(0)
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    pos_mask = same & (~eye)
    neg_mask = ~same
    hard_pos = dist.masked_fill(~pos_mask, -1e9).max(dim=1).values
    hard_neg = dist.masked_fill(~neg_mask, 1e9).min(dim=1).values
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not valid.any():
        return x.sum() * 0.0
    return F.relu(hard_pos[valid] - hard_neg[valid] + margin).mean()


@torch.no_grad()
def evaluate_source_model(model: CLIPReIDTrainModule, ds, batch_size: int = 128, device: str = "cuda") -> Dict[str, float]:
    model.eval()
    mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)

    def _extract(samples):
        loader = DataLoader(ReIDImageDataset(samples, mode="resize_256x128"), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        feats, pids, cams = [], [], []
        for imgs_u8, p, c, _ in loader:
            x = (imgs_u8.to(device, non_blocking=True).float() / 255.0 - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                f = model(x)
            feats.append(F.normalize(f.float(), dim=-1).cpu())
            pids.append(p)
            cams.append(c)
        return torch.cat(feats, dim=0), torch.cat(pids, dim=0), torch.cat(cams, dim=0)

    qf, qp, qc = _extract(ds.query)
    gf, gp, gc = _extract(ds.gallery)
    return evaluate_reid_gpu(qf, qp, qc, gf, gp, gc, device=device)


def resolve_env_path(val: str) -> str:
    if val.startswith("${") and ":-" in val and val.endswith("}"):
        inner = val[2:-1]
        env_k, default_v = inner.split(":-", 1)
        return os.environ.get(env_k, default_v)
    return os.path.expandvars(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Config-driven CLIP-ReID ViT-B/16 Source Trainer")
    parser.add_argument("--config", type=str, default="configs/train/clipreid_vit_b16.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="Override config dataset (market1501|msmt17|cuhk03_detected|cuhk03_labeled|personx)")
    parser.add_argument("--data_root", type=str, default=None, help="Override dataset root directory")
    parser.add_argument("--output_dir", type=str, default=None, help="Override checkpoint output directory")
    parser.add_argument("--clip_backbone", type=str, default=None, help="Override HuggingFace/local CLIP path")
    parser.add_argument("--epochs", type=int, default=None, help="Override Stage-2 epochs (e.g. 1 for smoke test)")
    parser.add_argument("--max_steps", type=int, default=0, help="Optional cap on steps per epoch for quick CI/smoke verification")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_name = args.dataset or cfg["dataset"]
    data_root = args.data_root or resolve_env_path(cfg["data_root"])
    out_dir = args.output_dir or cfg["output_dir"]
    clip_id = args.clip_backbone or cfg["clip_backbone"]
    epochs = args.epochs if args.epochs is not None else int(cfg["stage2_visual"]["epochs"])
    seed = int(cfg["runtime"]["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CLIP-ReID Source Training | dataset={ds_name} | epochs={epochs} | device={device} ===", flush=True)

    ds = load_reid_dataset(ds_name, data_root)
    unique_pids = sorted({s.pid for s in ds.train})
    pid2label = {p: i for i, p in enumerate(unique_pids)}
    num_classes = len(unique_pids)
    print(f"Loaded {ds_name}: train={len(ds.train)} imgs ({num_classes} IDs) | query={len(ds.query)} | gallery={len(ds.gallery)}", flush=True)

    visual, logit_scale = init_clipreid_visual_from_hf(clip_id, h_res=16, w_res=8)
    model = CLIPReIDTrainModule(visual, num_classes=num_classes).to(device)

    # Stage 1: Compute per-ID visual-language class prototypes (fast anchor proxy for I2T loss)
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
        s1_loader = DataLoader(train_ds, batch_size=128, shuffle=False, num_workers=int(cfg["runtime"]["num_workers"]), pin_memory=True)
        with torch.no_grad():
            for bi, (imgs_u8, pids, _, _) in enumerate(s1_loader):
                x = (imgs_u8.to(device, non_blocking=True).float() / 255.0 - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda") and bool(cfg["runtime"]["amp_bf16"]))):
                    _, f512, _ = model.image_encoder(x)
                f512 = F.normalize(f512.float(), dim=-1)
                lbls = torch.tensor([pid2label[int(p)] for p in pids.tolist()], dtype=torch.long, device=device)
                text_prototypes.index_add_(0, lbls, f512)
                counts.index_add_(0, lbls, torch.ones_like(lbls, dtype=torch.float32))
                if args.max_steps > 0 and bi + 1 >= args.max_steps:
                    break
        text_prototypes = F.normalize(text_prototypes / counts.clamp_min(1.0).unsqueeze(1), dim=-1)

    # Stage 2: Fine-tune ViT-B/16 with ID + Batch-Hard Triplet + I2T Prototype Alignment
    s2 = cfg["stage2_visual"]
    sampler = RandomIdentitySampler(ds.train, batch_size=int(s2["batch_size"]), num_instances=int(s2["num_instances"]), seed=seed)
    train_loader = DataLoader(train_ds, batch_size=int(s2["batch_size"]), sampler=sampler, num_workers=int(cfg["runtime"]["num_workers"]), pin_memory=True, drop_last=True)

    base_lr = float(s2["lr"])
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

    os.makedirs(out_dir, exist_ok=True)
    _ds_prefix = {
        "market1501": "Market1501",
        "msmt17": "MSMT17",
        "personx": "PersonX",
        "cuhk03_detected": "CUHK03_Detected",
        "cuhk03_labeled": "CUHK03_Labeled",
    }.get(ds_name, ds_name)
    ckpt_out = os.path.join(out_dir, f"{_ds_prefix}_clipreid_ViT-B-16_{epochs}.pth")

    t0 = time.time()
    history: List[Dict] = []
    ep_steps = min(len(train_loader), args.max_steps) if args.max_steps > 0 else len(train_loader)
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_steps = 0.0, 0
        cur_lr = optimizer.param_groups[0]["lr"]
        pbar = make_progress(enumerate(train_loader, start=1), total=ep_steps, desc=f"CLIP Ep {ep:02d}/{epochs:02d}", unit="step")
        for step, (imgs_u8, pids, _, _) in pbar:
            imgs = imgs_u8.to(device, non_blocking=True).float() / 255.0
            imgs = gpu_aug(imgs)
            imgs = (imgs - mean) / std
            lbls = torch.tensor([pid2label[int(p)] for p in pids.tolist()], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda") and bool(cfg["runtime"]["amp_bf16"]))):
                logits_list, feats_list, f512 = model(imgs)
            loss_id = sum(ce_loss(lg.float(), lbls) for lg in logits_list)
            loss_tri = sum(batch_hard_triplet_loss(ft, lbls, margin=margin) for ft in feats_list)
            loss_i2t = ce_loss(scale_t * (F.normalize(f512.float(), dim=-1) @ text_prototypes.t()), lbls) if cfg["stage1_prompt"]["enabled"] else 0.0
            loss = w_id * loss_id + w_tri * loss_tri + w_i2t * loss_i2t
            loss.backward()
            optimizer.step()

            tot_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix_str(f"loss={tot_loss/n_steps:.3f} lr={cur_lr:.1e}")
            if args.max_steps > 0 and step >= args.max_steps:
                break
        pbar.close()

        scheduler.step()
        avg_loss = tot_loss / max(1, n_steps)
        rec = {"epoch": ep, "loss": round(avg_loss, 4), "lr": cur_lr, "elapsed_sec": round(time.time() - t0, 1)}
        print(f"  [Epoch {ep:02d}/{epochs:02d}] steps={n_steps} loss={avg_loss:.4f} lr={cur_lr:.2e} ({rec['elapsed_sec']}s)", flush=True)

        if ep % int(s2["eval_every"]) == 0 or ep == epochs:
            metrics = evaluate_source_model(model, ds, device=device)
            rec["val_mAP"] = round(metrics["mAP"], 2)
            rec["val_R1"] = round(metrics["Rank-1"], 2)
            print(f"    -> Val ({ds_name}): mAP={metrics['mAP']:.2f}% | Rank-1={metrics['Rank-1']:.2f}% | SC-FPR@5={metrics['SC-FPR@5']:.2f}%", flush=True)
        history.append(rec)

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_out)
    _, h_png = save_training_curve(history, ckpt_out.rsplit(".", 1)[0], title=f"CLIP-ReID ViT-B/16 Source Training ({ds_name})")
    print(f"=== Saved compatible CLIP-ReID checkpoint -> {ckpt_out} | curve -> {h_png} ===", flush=True)


if __name__ == "__main__":
    main()
