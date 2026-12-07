"""Pure-Visual CNN Cross-Backbone Reproduction (Table III: 120ep ResNet-50-IBN-a & 60ep ResNet-50 BoT, 2048-D).

Reproduces all Table III comparators on a pure-visual CNN (zero CLIP visual backbone):
  - Source-Only (lr=0 exact identity sanity check)
  - TEMP-Stream (Native 2D BN affine adaptation — demonstrates STRIDE/MSMT17 collapse)
  - Pure-Visual (Layer3+4 Conv-LoRA + DirectOneHopPGDU 2048-D)
  - POLAR-ReID (SigLIP2-NaFlex ORPS + Layer3+4 Conv-LoRA + DirectOneHopPGDU 2048-D)
  - Optional: Chained PG-DU (2048-D) vs DirectOneHopPGDU (2048-D) long-horizon diagnostic

Examples:
    python test/run_resnet50_pk.py --dataset market1501 --arch resnet50_ibn_a --ckpt auto:msmt17_resnet50_ibn_a --method all --stream both
    python test/run_resnet50_pk.py --dataset msmt17 --arch resnet50_ibn_a --ckpt auto:market1501_resnet50_ibn_a --method all --stream both --run_chained
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.datasets import build_stream_order, load_reid_dataset
from core.hub import resolve_checkpoint
from core.orps import ORPSStreamingReferee, build_orps_basis
from core.pg_du import DirectOneHopPGDU, PGDUUnifier, UnpairedMeanShiftUnifier
from core.streaming_eval import causal_column_znorm, compute_drr, evaluate_from_sim_matrix, evaluate_per_camera_stage
from core.ug_ssa import UGSSAConfig, UGSSAEngine
from core.utils import extract_siglip2_naflex_two_views, make_progress, preload_u8_tensor
from core.vlm_wrappers import SigLIP2Wrapper


class _Conv1x1LoRAAdapter(nn.Module):
    """Low-rank 1x1 Conv adapter with zero-VRAM toggleable scale (alpha in {0, 1})."""

    def __init__(self, base_conv: nn.Conv2d, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_conv
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = float(alpha) / float(r)
        self.lora_scale = 1.0
        self.lora_a = nn.Conv2d(base_conv.in_channels, r, kernel_size=1, stride=base_conv.stride, bias=False)
        self.lora_b = nn.Conv2d(r, base_conv.out_channels, kernel_size=1, stride=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_scale == 0.0:
            return out
        return out + self.lora_b(self.lora_a(x)) * (self.scaling * self.lora_scale)


class ResNet50Backbone(nn.Module):
    """Standard 2048-D ReID BoT CNN (last_stride=1 + BNNeck) for ResNet-50-IBN-a or ResNet-50."""

    def __init__(self, arch: str = "resnet50_ibn_a"):
        super().__init__()
        if arch == "resnet50_ibn_a":
            from core.models import build_resnet50_ibn_a
            base = build_resnet50_ibn_a(pretrained=False)
        elif arch == "resnet50_bot":
            base = tvm.resnet50(weights=None)
        else:
            raise ValueError(f"Unsupported arch: {arch}")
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

    def forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.gap(x).flatten(1)


class AdaptableResNet50:
    """Shared-weight dual-state pure-visual CNN wrapper matching AdaptableCLIPReID's interface."""

    def __init__(self, ckpt_path: str, arch: str = "resnet50_ibn_a", device: str = "cuda"):
        self.device = device
        self.arch = arch
        self.reid_dim = 2048
        self.use_frozen_bn = True
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        base = ResNet50Backbone(arch=arch)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, _ = base.load_state_dict(sd, strict=False)
        non_cls_missing = [k for k in missing if not k.startswith("classifier.")]
        assert not non_cls_missing, f"Missing keys in CNN checkpoint: {non_cls_missing}"
        base.eval()
        self._orig_visual_cpu = copy.deepcopy(base).cpu()
        self.bn = copy.deepcopy(base.bottleneck).to(device).eval()
        for p in self.bn.parameters():
            p.requires_grad = False

        self.visual = copy.deepcopy(self._orig_visual_cpu).to(device).eval()
        self._lora_modules: List[_Conv1x1LoRAAdapter] = []
        self._init_param_snap: Dict[str, torch.Tensor] = {}
        self.adapt_mode = "frozen"

    def configure(self, adapt_mode: str = "conv_lora_layer34", lora_r: int = 16, lora_alpha: float = 32.0) -> List[nn.Parameter]:
        self.visual = copy.deepcopy(self._orig_visual_cpu).to(self.device).eval()
        self._lora_modules = []
        self.adapt_mode = adapt_mode
        for p in self.visual.parameters():
            p.requires_grad = False

        if adapt_mode in ("conv_lora_layer34", "lora_last6"):
            for layer in (self.visual.layer3, self.visual.layer4):
                for blk in layer:
                    for attr in ("conv1", "conv3"):
                        adap = _Conv1x1LoRAAdapter(getattr(blk, attr), r=lora_r, alpha=lora_alpha).to(self.device)
                        setattr(blk, attr, adap)
                        self._lora_modules.append(adap)
                        adap.lora_a.weight.requires_grad = True
                        adap.lora_b.weight.requires_grad = True
        elif adapt_mode == "conv_lora_layer4":
            for blk in self.visual.layer4:
                for attr in ("conv1", "conv3"):
                    adap = _Conv1x1LoRAAdapter(getattr(blk, attr), r=lora_r, alpha=lora_alpha).to(self.device)
                    setattr(blk, attr, adap)
                    self._lora_modules.append(adap)
                    adap.lora_a.weight.requires_grad = True
                    adap.lora_b.weight.requires_grad = True
        elif adapt_mode == "bn_only":
            for m in self.visual.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                    if m.weight is not None:
                        m.weight.requires_grad = True
                    if m.bias is not None:
                        m.bias.requires_grad = True
        elif adapt_mode == "frozen":
            pass
        else:
            raise ValueError(f"Unsupported CNN adapt_mode: {adapt_mode}")

        self._init_param_snap = {}
        trainable: List[nn.Parameter] = []
        for name, p in self.visual.named_parameters():
            if p.requires_grad:
                self._init_param_snap[name] = p.detach().clone()
                trainable.append(p)
        return trainable

    def set_lora_scale(self, scale: float) -> None:
        for m in self._lora_modules:
            m.lora_scale = float(scale)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.visual.parameters() if p.requires_grad)

    def l2_sp_loss(self) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32, device=self.device)
        for name, p in self.visual.named_parameters():
            if name in self._init_param_snap:
                d = p.float() - self._init_param_snap[name].float()
                loss = loss + (d * d).sum()
        return loss

    def normalize_u8(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
        return (x - self.mean) / self.std

    def forward_normalized(self, x_norm: torch.Tensor, train_bn_stats: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if train_bn_stats:
            self.visual.train()
        else:
            self.visual.eval()
        self.bn.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            f = self.visual.forward_backbone(x_norm)
        reid = self.bn(f.float())
        B = reid.shape[0]
        return reid, torch.zeros((B, 512), device=self.device), torch.zeros((B, 3, 512), device=self.device)

    @torch.no_grad()
    def forward_source_frozen(self, x_norm: torch.Tensor):
        if self._lora_modules:
            self.set_lora_scale(0.0)
            try:
                return self.forward_normalized(x_norm)
            finally:
                self.set_lora_scale(1.0)
        saved = {}
        try:
            for name, p in self.visual.named_parameters():
                if name in self._init_param_snap:
                    saved[name] = p.data.clone()
                    p.data.copy_(self._init_param_snap[name])
            return self.forward_normalized(x_norm)
        finally:
            for name, p in self.visual.named_parameters():
                if name in saved:
                    p.data.copy_(saved[name])


class ResNet50TEMPStream:
    """Official TEMP-Stream (IJCNN 2024) on pure-visual ResNet-50.

    Matches official `reid-tta` (`tools/TEMP/config.yaml` & `losses/entropy.py`):
    - Unscaled cosine Top-K=50 softmax entropy (`scale=1.0`, identical to ViT `TEMPStreamingEngine`)
    - Adam(lr=3.5e-4, weight_decay=0.0) + L2-SP (`lam_fgt=1e-4`) on 2D BN/IN affine params
    - `update_bn_stats=False` matches official `train_mode: False`; `update_bn_stats=True` enables
      live 2D BN running-statistics adaptation (TENT/BN-stats diagnostic).
    """

    def __init__(
        self,
        model: AdaptableResNet50,
        lr: float = 3.5e-4,
        k: int = 50,
        lam_fgt: float = 1e-4,
        update_bn_stats: bool = False,
        device: str = "cuda",
    ):
        self.model = model
        self.k = k
        self.lam_fgt = lam_fgt
        self.update_bn_stats = bool(update_bn_stats)
        self.device = device
        trainable = model.configure("bn_only")
        self.opt = torch.optim.Adam(trainable, lr=lr, weight_decay=0.0)
        self.queue = torch.zeros((2048, model.reid_dim), dtype=torch.float32, device=device)
        self.q_ptr = 0
        self.q_size = 0

    def adapt_step(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r0, _, _ = self.model.forward_normalized(x, train_bn_stats=False)
            z0 = F.normalize(r0, dim=-1)
        if self.q_size >= self.k:
            self.opt.zero_grad(set_to_none=True)
            r_cur, _, _ = self.model.forward_normalized(x, train_bn_stats=self.update_bn_stats)
            z_cur = F.normalize(r_cur, dim=-1)
            q_mem = self.queue[: self.q_size]
            # Exact official TEMP loss: unscaled Top-K cosine similarities -> softmax entropy + L2-SP
            sim = z_cur @ q_mem.t()
            topv, _ = torch.topk(sim, k=min(self.k, q_mem.shape[0]), dim=1)
            probs = F.softmax(topv, dim=1)
            ent = -(probs * F.log_softmax(topv, dim=1)).sum(dim=1).mean()
            loss = ent + self.lam_fgt * self.model.l2_sp_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"], 1.0)
            self.opt.step()
            with torch.no_grad():
                r_after, _, _ = self.model.forward_normalized(x, train_bn_stats=False)
                z_after = F.normalize(r_after, dim=-1)
        else:
            if self.update_bn_stats:
                with torch.no_grad():
                    r_w, _, _ = self.model.forward_normalized(x, train_bn_stats=True)
                    z_after = F.normalize(r_w, dim=-1)
            else:
                z_after = z0
        B = z_after.shape[0]
        idx = (torch.arange(B, device=self.device) + self.q_ptr) % 2048
        self.queue[idx] = z_after.detach()
        self.q_ptr = (self.q_ptr + B) % 2048
        self.q_size = min(2048, self.q_size + B)
        return z_after


@torch.no_grad()
def _eos_sim_fp16(Q_gpu: torch.Tensor, G_gpu: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    out = torch.empty((Q_gpu.shape[0], G_gpu.shape[0]), dtype=torch.float16)
    Gt = G_gpu.t()
    for s in range(0, Q_gpu.shape[0], chunk):
        e = min(Q_gpu.shape[0], s + chunk)
        out[s:e] = (Q_gpu[s:e] @ Gt).to(torch.float16).cpu()
    return out


@torch.no_grad()
def _extract_r50(model: AdaptableResNet50, u8: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    outs = []
    for s in range(0, u8.shape[0], batch_size):
        r, _, _ = model.forward_normalized(model.normalize_u8(u8[s : s + batch_size]))
        outs.append(F.normalize(r, dim=-1).cpu())
    return torch.cat(outs, dim=0)


def _run_temp_cnn(model, ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, smode, thr_r, thr_z, seed, device, update_bn_stats: bool = False) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _, order = build_stream_order(ds.gallery, stream_mode=smode, seed=seed)
    ord_t = torch.tensor(order, dtype=torch.long)
    eng = ResNet50TEMPStream(model, update_bn_stats=update_bn_stats, device=device)
    Q_0 = q_init.to(device).float()
    N_q, N_g = q_u8.shape[0], g_u8.shape[0]
    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)
    cursors = range(0, N_g, 64)
    mode_tag = "temp_2dbn_stats" if update_bn_stats else "temp_2dbn"
    pbar = make_progress(cursors, total=len(cursors), desc=f"{smode}_{mode_tag}", unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + 64)
        bt = ord_t[cursor:end_c]
        z_c = eng.adapt_step(g_u8[bt])
        with torch.no_grad():
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(Q_0 @ z_c.t()).to(torch.float16).cpu()
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())}")
    pbar.close()
    gp_s, gc_s = g_pids[ord_t], g_cams[ord_t]
    pa_z = evaluate_from_sim_matrix(sim_nc_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=thr_z, device=device)
    del sim_nc_z
    q_eos = _extract_r50(model, q_u8).to(device).float()
    g_eos = _extract_r50(model, g_u8).to(device).float()
    sim_ora = _eos_sim_fp16(q_eos, g_eos)
    eos_ora = evaluate_from_sim_matrix(sim_ora, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    cam0 = evaluate_per_camera_stage(sim_ora[:, g_cams == 0], q_pids, q_cams, g_pids[g_cams == 0], g_cams[g_cams == 0], device=device).get("cam_0", {})
    del sim_ora
    res = {
        "tag": f"{smode}_{mode_tag}",
        "stream_mode": smode,
        "update_bn_stats": bool(update_bn_stats),
        "cosine_scale": 1.0,
        "trainable_params": model.count_trainable_params(),
        "elapsed_sec": round(time.time() - t0, 2),
        "protocol_A_causal": {"zcal": {"no_comp": pa_z}},
        "end_of_stream_exact": {"oracle": eos_ora, "no_comp": eos_nc},
        "cam_0_eos": cam0,
    }
    print(f"  [CNN {mode_tag:15s} {smode:14s}] ({res['elapsed_sec']}s) | EOS={eos_ora['mAP']:.2f}%/{eos_ora['Rank-1']:.2f}% | PA_Z={pa_z['mAP']:.2f}% | Cam0={cam0.get('mAP',0):.2f}%", flush=True)
    return res


def _run_polar_cnn(
    tag, model, referee, cfg, ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams,
    q_init, q_alpha, sg_cache, smode, thr_r, thr_z, chained: bool, seed: int, device: str,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _, order = build_stream_order(ds.gallery, stream_mode=smode, seed=seed)
    ord_t = torch.tensor(order, dtype=torch.long)
    N_q, N_g, D = q_u8.shape[0], g_u8.shape[0], 2048
    K_attr = q_alpha.shape[1] if q_alpha is not None else 1
    use_sig = cfg.method in ("source_only", "ug_ssa_siglip2") and (referee is not None)
    ora_int = 80 if N_g > 40000 else 25

    eng = UGSSAEngine(model=model, referee=(referee if use_sig else None), cfg=cfg, device=device)
    if chained:
        pgdu_ch = PGDUUnifier(feat_dim=D, num_attrs=K_attr, mode="umeyama_full", lambda_r=1.0, lambda_s=1.0, n0_shrink=5.0, gamma=0.7, device=device)
        pgdu = None
    else:
        pgdu = DirectOneHopPGDU(
            feat_dim=D, num_attrs=K_attr, ema_beta=0.97, lambda_r=0.002, lambda_s=0.05,
            n0_shrink=0.15, gamma=(0.5 if use_sig else 0.0), ns_iters=12, recompute_every=(2 if N_g > 40000 else 1), device=device,
        )
        pgdu_ch = None
    unp = UnpairedMeanShiftUnifier(feat_dim=D, momentum=0.1, device=device)

    Q_0 = q_init.to(device).float()
    Q_al = q_alpha.to(device).float() if use_sig else None
    Q_pg, Q_un, Q_or = Q_0.clone(), Q_0.clone(), Q_0.clone()

    sim_nc_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_pg_z = torch.empty((N_q, N_g), dtype=torch.float16)
    sim_or_z = torch.empty((N_q, N_g), dtype=torch.float16)
    G_canon_s = torch.empty((N_g, D), dtype=torch.float32, device=device)

    step_idx = 0
    cursors = range(0, N_g, 64)
    pbar = make_progress(cursors, total=len(cursors), desc=tag, unit="step")
    for cursor in pbar:
        end_c = min(N_g, cursor + 64)
        bt = ord_t[cursor:end_c]
        step_idx += 1
        ev1 = sg_cache["vl_v1"][bt].to(device, non_blocking=True) if (use_sig and sg_cache is not None) else None
        ep1 = sg_cache["part_v1"][bt].to(device, non_blocking=True) if (use_sig and sg_cache is not None) else None
        ev2 = sg_cache["vl_v2"][bt].to(device, non_blocking=True) if (use_sig and sg_cache is not None) else None
        ep2 = sg_cache["part_v2"][bt].to(device, non_blocking=True) if (use_sig and sg_cache is not None) else None

        step_fns = {}
        if chained:
            def _hk(zp, zc, al):
                rot_u, full_u = pgdu_ch.fit_step(zp, zc, al)
                step_fns["rot_u"], step_fns["full_u"] = rot_u, full_u
                return rot_u
        else:
            def _hk(zp, zc, al, z0):
                pgdu.update(z0, zc, al)
                return (pgdu.forward_linear, pgdu.inverse_linear)

        so = eng.adapt_step(g_u8[bt], ev1, ep1, ev2, ep2, on_paired_update=_hk)
        z_c = so["z_curr"]
        with torch.no_grad():
            if chained:
                Q_pg = step_fns["full_u"](Q_pg, Q_al)
                if cursor > 0:
                    G_canon_s[:cursor] = step_fns["rot_u"](G_canon_s[:cursor])
                G_canon_s[cursor:end_c] = z_c
            else:
                Q_pg = pgdu.forward_full(Q_0, Q_al)
                G_canon_s[cursor:end_c] = pgdu.inverse_linear(z_c)
            Q_un = unp.fit_step(z_c)(Q_un)
            if step_idx % ora_int == 0:
                Q_or = _extract_r50(model, q_u8).to(device).float()
            sim_nc_z[:, cursor:end_c] = causal_column_znorm(Q_0 @ z_c.t()).to(torch.float16).cpu()
            sim_pg_z[:, cursor:end_c] = causal_column_znorm(Q_pg @ z_c.t()).to(torch.float16).cpu()
            sim_or_z[:, cursor:end_c] = causal_column_znorm(Q_or @ z_c.t()).to(torch.float16).cpu()
        eff_anc = getattr(eng, "_eff_anc", cfg.w_feat_anchor)
        pbar.set_postfix_str(f"cam=C{int(g_cams[bt[0]].item())} anc={eff_anc:.2f}")
    pbar.close()

    gp_s, gc_s = g_pids[ord_t], g_cams[ord_t]
    pa_nc_z = evaluate_from_sim_matrix(sim_nc_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=thr_z, device=device)
    pa_pg_z = evaluate_from_sim_matrix(sim_pg_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=thr_z, device=device)
    pa_or_z = evaluate_from_sim_matrix(sim_or_z, q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=thr_z, device=device)
    del sim_nc_z, sim_pg_z, sim_or_z
    gc.collect()

    G_ret = G_canon_s if chained else F.normalize(pgdu.forward_linear(G_canon_s), dim=-1)
    proto_b = evaluate_from_sim_matrix(_eos_sim_fp16(Q_pg, G_ret), q_pids, q_cams, gp_s, gc_s, src_nqr_threshold=thr_r, device=device)
    del G_ret, G_canon_s

    q_eos = _extract_r50(model, q_u8).to(device).float()
    g_eos = _extract_r50(model, g_u8).to(device).float()
    sim_ora = _eos_sim_fp16(q_eos, g_eos)
    eos_ora = evaluate_from_sim_matrix(sim_ora, q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    eos_nc = evaluate_from_sim_matrix(_eos_sim_fp16(Q_0, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    eos_pg = evaluate_from_sim_matrix(_eos_sim_fp16(Q_pg, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    eos_un = evaluate_from_sim_matrix(_eos_sim_fp16(Q_un, g_eos), q_pids, q_cams, g_pids, g_cams, src_nqr_threshold=thr_r, device=device)
    cam0 = evaluate_per_camera_stage(sim_ora[:, g_cams == 0], q_pids, q_cams, g_pids[g_cams == 0], g_cams[g_cams == 0], device=device).get("cam_0", {})
    del sim_ora

    cos_nc = float((F.normalize(Q_0, dim=-1) * F.normalize(q_eos, dim=-1)).sum(-1).mean().item())
    cos_pg = float((F.normalize(Q_pg, dim=-1) * F.normalize(q_eos, dim=-1)).sum(-1).mean().item())
    drr_eos = compute_drr(eos_pg["mAP"], eos_nc["mAP"], eos_ora["mAP"])
    res = {
        "tag": tag,
        "stream_mode": smode,
        "chained": chained,
        "trainable_params": model.count_trainable_params(),
        "elapsed_sec": round(time.time() - t0, 2),
        "protocol_A_causal": {
            "zcal": {"no_comp": pa_nc_z, "pgdu": pa_pg_z, "oracle": pa_or_z, "drr_pct": round(compute_drr(pa_pg_z["mAP"], pa_nc_z["mAP"], pa_or_z["mAP"]), 2)},
        },
        "protocol_B_retroactive_pgdu": proto_b,
        "end_of_stream_exact": {
            "oracle": eos_ora, "no_comp": eos_nc, "pgdu": eos_pg, "unpaired_mean": eos_un,
            "drr_pgdu_pct": round(drr_eos, 2), "cos_align_nocomp": round(cos_nc, 5), "cos_align_pgdu": round(cos_pg, 5),
        },
        "cam_0_eos": cam0,
    }
    print(
        f"  [{tag:34s}] ({res['elapsed_sec']}s, cos={cos_nc:.3f}->{cos_pg:.3f}) | "
        f"EOS={eos_ora['mAP']:.2f}%/{eos_ora['Rank-1']:.2f}% | PA_Z={pa_pg_z['mAP']:.2f}% | PB={proto_b['mAP']:.2f}% | "
        f"EOS_PG={eos_pg['mAP']:.2f}% (DRR={drr_eos:.1f}%) | Cam0={cam0.get('mAP',0):.2f}%",
        flush=True,
    )
    return res


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Pure-Visual CNN Cross-Backbone Reproduction (Table III)")
    parser.add_argument("--dataset", type=str, default="market1501", choices=["market1501", "msmt17"])
    parser.add_argument("--arch", type=str, default="resnet50_ibn_a", choices=["resnet50_ibn_a", "resnet50_bot"])
    parser.add_argument("--stream", type=str, default="both", choices=["stride_cam_seq", "iid", "both"])
    parser.add_argument("--method", type=str, default="all", help="all | comma-separated: source_only,temp_2dbn,temp_2dbn_stats,pure_visual,polar_siglip2,chained_2048d")
    parser.add_argument("--ckpt", type=str, default="auto:msmt17_resnet50_ibn_a")
    parser.add_argument("--data_root", type=str, default=os.environ.get("REID_DATA_ROOT", "./data"))
    parser.add_argument("--siglip2_backbone", type=str, default=os.environ.get("SIGLIP2_BACKBONE", "google/siglip2-base-patch16-naflex"))
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--run_chained", action="store_true", help="Also run 2048-D Chained PG-DU diagnostic on STRIDE")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="./results/raw_json/resnet50_ibna_run.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = resolve_checkpoint(args.ckpt)
    default_methods = {"source_only", "temp_2dbn", "temp_2dbn_stats", "pure_visual", "polar_siglip2"}
    known_methods = default_methods | {"chained_2048d"}
    raw_tokens = {m.strip() for m in args.method.split(",") if m.strip()}
    unknown_tokens = sorted(raw_tokens - known_methods - {"all"})
    if unknown_tokens:
        raise ValueError(f"Unknown --method value(s): {unknown_tokens}. Supported: {sorted(known_methods)}")
    selected = (default_methods | (raw_tokens - {"all"})) if "all" in raw_tokens else raw_tokens
    if args.run_chained:
        selected.add("chained_2048d")
    streams = ["stride_cam_seq", "iid"] if args.stream == "both" else [args.stream]
    if "chained_2048d" in selected and "stride_cam_seq" not in streams:
        print("[INFO] chained_2048d targets stride_cam_seq (Table III); running on stride_cam_seq.", flush=True)

    print(f"=== CNN CROSS-BACKBONE | arch={args.arch} | target={args.dataset} | ckpt={os.path.basename(ckpt_path)} | methods={sorted(selected)} ===", flush=True)
    ds = load_reid_dataset(args.dataset, args.data_root)
    q_u8, q_pids, q_cams = preload_u8_tensor(ds.query, mode="resize_256x128")
    g_u8, g_pids, g_cams = preload_u8_tensor(ds.gallery, mode="resize_256x128")

    referee = q_alpha = sg_cache = None
    if selected & {"polar_siglip2", "chained_2048d"}:
        sig = SigLIP2Wrapper(args.siglip2_backbone, device=device)
        basis = build_orps_basis(sig.encode_texts, sig.logit_scale, sig.logit_bias, is_siglip=True)
        referee = ORPSStreamingReferee(basis=basis, orps_lambda=10.0, sigma_stab=0.12, top_r=12, use_part_level=True, device=device)
        sq, _ = extract_siglip2_naflex_two_views(sig, ds.query, batch_size=128)
        sg_cache, _ = extract_siglip2_naflex_two_views(sig, ds.gallery, batch_size=128)
        q_alpha = referee.encode_semantic_state(sq["vl_v1"], sq["part_v1"])["alpha_simplex"].cpu()
        del sig, sq
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    model = AdaptableResNet50(ckpt_path, arch=args.arch, device=device)
    model.configure("frozen")
    q_init = _extract_r50(model, q_u8)

    report: Dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "backbone": f"{args.arch} (2048-D)",
        "ckpt": os.path.basename(ckpt_path),
        "streaming_experiments": {},
    }
    if args.resume and os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        report["streaming_experiments"] = prev.get("streaming_experiments", {})

    def _save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    exps = report["streaming_experiments"]
    adapt_mode = "conv_lora_layer34" if args.arch == "resnet50_ibn_a" else "conv_lora_layer4"

    def _cfg(method_name: str) -> UGSSAConfig:
        return UGSSAConfig(
            method=method_name, adapt_mode=adapt_mode, lora_r=16, lora_alpha=args.lora_alpha,
            lr=args.lr, w_view=0.4, w_pos=1.0, w_distill=2.0, w_hard_neg=0.6,
            w_l2sp=0.10, w_feat_anchor=0.15, max_pos_per_row=4,
            use_reservoir=True, use_full_ugssa=True, use_abstention_nce=True, use_recip_distill=True,
            require_mnn_pos=True, adaptive_thresholds=True, alpha_recip=0.45, eta_sem=0.14,
            use_adaptive_anchor=True, coh_rho_low=0.32, coh_rho_high=0.37,
            anc_max=0.38, l2sp_max=0.30, lr_min_ratio=0.80, coh_sense_every=4, coh_ema=0.80,
            seed=args.seed,
        )

    if "source_only_lr0" not in exps:
        exps["source_only_lr0"] = _run_polar_cnn(
            "source_only_lr0", model, referee, UGSSAConfig(method="source_only", lr=0.0, use_full_ugssa=True, seed=args.seed),
            ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, q_alpha, sg_cache,
            "stride_cam_seq", None, None, chained=False, seed=args.seed, device=device,
        )
        _save()
    thr_r = exps["source_only_lr0"]["end_of_stream_exact"]["oracle"]["eer_thresh"]
    thr_z = exps["source_only_lr0"]["protocol_A_causal"]["zcal"]["oracle"]["eer_thresh"]

    for sm in streams:
        if "temp_2dbn" in selected and f"{sm}_temp_2dbn" not in exps:
            exps[f"{sm}_temp_2dbn"] = _run_temp_cnn(model, ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, sm, thr_r, thr_z, args.seed, device, update_bn_stats=False)
            _save()
        if "temp_2dbn_stats" in selected and f"{sm}_temp_2dbn_stats" not in exps:
            exps[f"{sm}_temp_2dbn_stats"] = _run_temp_cnn(model, ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, sm, thr_r, thr_z, args.seed, device, update_bn_stats=True)
            _save()
        if "pure_visual" in selected and f"{sm}_pure_visual_l34" not in exps:
            exps[f"{sm}_pure_visual_l34"] = _run_polar_cnn(
                f"{sm}_pure_visual_l34", model, None, _cfg("pure_visual_tta"),
                ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, None, None,
                sm, thr_r, thr_z, chained=False, seed=args.seed, device=device,
            )
            _save()
        if "polar_siglip2" in selected and f"{sm}_polar_adaptive_siglip2_l34" not in exps:
            exps[f"{sm}_polar_adaptive_siglip2_l34"] = _run_polar_cnn(
                f"{sm}_polar_adaptive_siglip2_l34", model, referee, _cfg("ug_ssa_siglip2"),
                ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, q_alpha, sg_cache,
                sm, thr_r, thr_z, chained=False, seed=args.seed, device=device,
            )
            _save()

    if "chained_2048d" in selected and "stride_cam_seq_chained_2048_l34" not in exps:
        exps["stride_cam_seq_chained_2048_l34"] = _run_polar_cnn(
            "stride_cam_seq_chained_2048_l34", model, referee, _cfg("ug_ssa_siglip2"),
            ds, q_u8, q_pids, q_cams, g_u8, g_pids, g_cams, q_init, q_alpha, sg_cache,
            "stride_cam_seq", thr_r, thr_z, chained=True, seed=args.seed, device=device,
        )
        _save()

    report["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _save()
    print(f"\n=== FINISHED CNN ({args.arch} on {args.dataset}) in {report['total_elapsed_sec']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
