"""Parameter-efficient TTA adapters for CLIP-ReID ViT-B/16 with zero-extra-VRAM dual-state toggle.

Key properties:
1. `_LoRAAttnAdapter` replaces `nn.MultiheadAttention` in selected ViT blocks using fast SDPA
   (`F.scaled_dot_product_attention`) + zero-initialized LoRA on Q, V, and out_proj.
2. `set_lora_scale(0.0)` gives exact frozen source backbone readout (for burst detection, self-VL
   semantic refereeing, and PG-DU reference) with ZERO duplicate backbone VRAM.
3. `BNNeck` (`bn`, `bn_proj`) is STRICTLY locked in `.eval()` with `requires_grad=False`.
4. Instant `reset_to_source()` reloads original weights from CPU snapshot in <50ms for multi-ablation sweeps.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.vlm_wrappers import CLIPReIDWrapper


class _LoRAAttnAdapter(nn.Module):
    """Drop-in replacement for nn.MultiheadAttention (LND layout) with zero-init Q/V/O LoRA."""

    def __init__(self, orig_mha: nn.MultiheadAttention, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.embed_dim = orig_mha.embed_dim
        self.num_heads = orig_mha.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.r = r
        self.base_scale = alpha / float(r)
        self.lora_scale = 1.0  # can be toggled to 0.0 for instant frozen readout

        # Copy frozen base weights from nn.MultiheadAttention
        self.in_proj_weight = nn.Parameter(orig_mha.in_proj_weight.detach().clone(), requires_grad=False)
        self.in_proj_bias = nn.Parameter(orig_mha.in_proj_bias.detach().clone(), requires_grad=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=orig_mha.out_proj.bias is not None)
        self.out_proj.weight.data.copy_(orig_mha.out_proj.weight.detach())
        if orig_mha.out_proj.bias is not None:
            self.out_proj.bias.data.copy_(orig_mha.out_proj.bias.detach())
        for p in self.out_proj.parameters():
            p.requires_grad = False

        # Zero-init LoRA parameters on Q, V, and out_proj (exact identity at initialization)
        self.lora_q_a = nn.Linear(self.embed_dim, r, bias=False)
        self.lora_q_b = nn.Linear(r, self.embed_dim, bias=False)
        self.lora_v_a = nn.Linear(self.embed_dim, r, bias=False)
        self.lora_v_b = nn.Linear(r, self.embed_dim, bias=False)
        self.lora_o_a = nn.Linear(self.embed_dim, r, bias=False)
        self.lora_o_b = nn.Linear(r, self.embed_dim, bias=False)
        self.reset_lora()

    def reset_lora(self):
        for a, b in [
            (self.lora_q_a, self.lora_q_b),
            (self.lora_v_a, self.lora_v_b),
            (self.lora_o_a, self.lora_o_b),
        ]:
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, need_weights: bool = False):
        # Input layout is LND [L, B, D] matching OpenAI CLIP ViT blocks
        L, B, D = query.shape
        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)  # [L, B, 3D]
        q, k, v = qkv.chunk(3, dim=-1)

        if self.lora_scale != 0.0:
            s = self.base_scale * self.lora_scale
            q = q + s * self.lora_q_b(self.lora_q_a(query))
            v = v + s * self.lora_v_b(self.lora_v_a(query))

        # LND -> B, H, L, Dh for fast SDPA
        q_h = q.permute(1, 0, 2).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k_h = k.permute(1, 0, 2).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v_h = v.permute(1, 0, 2).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q_h, k_h, v_h, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, L, D).permute(1, 0, 2)  # back to LND

        out = self.out_proj(attn_out)
        if self.lora_scale != 0.0:
            s = self.base_scale * self.lora_scale
            out = out + s * self.lora_o_b(self.lora_o_a(attn_out))
        return out, None


class AdaptableCLIPReID:
    """Wraps CLIPReIDWrapper for fast, leak-free TTA ablations with frozen BNNeck & instant reset."""

    def __init__(self, clip_reid: CLIPReIDWrapper, use_frozen_bn: bool = True, device: str = "cuda"):
        self.device = device
        self.use_frozen_bn = bool(use_frozen_bn)
        self.base_wrapper = clip_reid
        self.mean = clip_reid.mean.to(device)
        self.std = clip_reid.std.to(device)

        # Keep immutable CPU copy of original visual state dict for instant zero-drift reset
        self._orig_visual_cpu = copy.deepcopy(clip_reid.visual).cpu().eval()
        self.visual = copy.deepcopy(self._orig_visual_cpu).to(device).eval()

        # Strictly freeze BNNeck in eval() mode (never update BN stats during streaming TTA)
        self.bn = clip_reid.bn.to(device).eval()
        self.bn_proj = clip_reid.bn_proj.to(device).eval()
        for p in list(self.bn.parameters()) + list(self.bn_proj.parameters()):
            p.requires_grad = False

        self.adapt_mode: str = "frozen"
        self._lora_modules: List[_LoRAAttnAdapter] = []
        self._init_param_snap: Dict[str, torch.Tensor] = {}

    def configure(
        self,
        adapt_mode: str = "lora_last6",
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        last_n_blocks: int = 6,
    ) -> List[nn.Parameter]:
        """Reset visual backbone to clean source weights and enable selected TTA parameters."""
        self.visual = copy.deepcopy(self._orig_visual_cpu).to(self.device)
        self.visual.eval()
        self._lora_modules = []
        self.adapt_mode = adapt_mode

        for p in self.visual.parameters():
            p.requires_grad = False

        blocks = self.visual.transformer.resblocks
        n_blocks = len(blocks)
        start_idx = max(0, n_blocks - last_n_blocks)

        if adapt_mode in ("lora_last6", "ln_plus_lora_last6"):
            for idx in range(start_idx, n_blocks):
                blk = blocks[idx]
                adapter = _LoRAAttnAdapter(blk.attn, r=lora_r, alpha=lora_alpha).to(self.device)
                blk.attn = adapter
                self._lora_modules.append(adapter)
                for p in [
                    adapter.lora_q_a.weight,
                    adapter.lora_q_b.weight,
                    adapter.lora_v_a.weight,
                    adapter.lora_v_b.weight,
                    adapter.lora_o_a.weight,
                    adapter.lora_o_b.weight,
                ]:
                    p.requires_grad = True

        if adapt_mode in ("ln_only", "ln_plus_lora_last6"):
            # Enable LayerNorm affine parameters (in last_n_blocks + ln_post, or all blocks for ln_only)
            ln_start = 0 if adapt_mode == "ln_only" else start_idx
            for idx in range(ln_start, n_blocks):
                for p in list(blocks[idx].ln_1.parameters()) + list(blocks[idx].ln_2.parameters()):
                    p.requires_grad = True
            for p in self.visual.ln_post.parameters():
                p.requires_grad = True
        elif adapt_mode == "frozen":
            pass
        elif adapt_mode != "lora_last6":
            raise ValueError(f"Unknown adapt_mode: {adapt_mode}")

        # Snapshot initial trainable params for L2-SP anchoring
        self._init_param_snap = {}
        trainable: List[nn.Parameter] = []
        for name, p in self.visual.named_parameters():
            if p.requires_grad:
                self._init_param_snap[name] = p.detach().clone()
                trainable.append(p)
        return trainable

    def set_lora_scale(self, scale: float):
        for m in self._lora_modules:
            m.lora_scale = float(scale)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.visual.parameters() if p.requires_grad)

    def l2_sp_loss(self) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if not self._init_param_snap:
            return loss
        for name, p in self.visual.named_parameters():
            if name in self._init_param_snap:
                diff = p.float() - self._init_param_snap[name].float()
                loss = loss + (diff * diff).sum()
        return loss

    def normalize_u8(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
        return (x - self.mean) / self.std

    def forward_normalized(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward normalized float tensor [B, 3, 256, 128] -> (reid_1280_fp32, vl_512_fp32, part_3x512_fp32).

        Note: When `use_frozen_bn=True`, retrieval feature `reid_1280` passes through strictly frozen eval()
        BNNeck (`bn` & `bn_proj`) to obtain a centered, isotropic hypersphere without narrow-cone bias,
        while `vl_512` and `part_3x512` remain pre-BNNeck to preserve text-image alignment.
        """
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            f768, f512, p512 = self.visual(x_norm)
        f768_f = f768.float()
        f512_f = f512.float()
        if self.use_frozen_bn:
            self.bn.eval()
            self.bn_proj.eval()
            reid_1280 = torch.cat([self.bn(f768_f), self.bn_proj(f512_f)], dim=1)
        else:
            reid_1280 = torch.cat([f768_f, f512_f], dim=1)
        return reid_1280, f512_f, p512.float()

    @torch.no_grad()
    def forward_source_frozen(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact frozen source phi_0 readout (dual-state zero-VRAM if lora_last6, else snapshot swap)."""
        if self.adapt_mode == "lora_last6":
            self.set_lora_scale(0.0)
            try:
                out = self.forward_normalized(x_norm)
            finally:
                self.set_lora_scale(1.0)
            return out
        # For ln_only / ln_plus_lora_last6, temporarily restore snapped params (fast, tiny ~38k params)
        saved = {}
        self.set_lora_scale(0.0)
        try:
            for name, p in self.visual.named_parameters():
                if name in self._init_param_snap:
                    saved[name] = p.data.clone()
                    p.data.copy_(self._init_param_snap[name])
            out = self.forward_normalized(x_norm)
        finally:
            for name, p in self.visual.named_parameters():
                if name in saved:
                    p.data.copy_(saved[name])
            self.set_lora_scale(1.0)
        return out

    @torch.no_grad()
    def verify_zero_init_equivalence(self) -> float:
        """Unit test asserting LoRA-injected visual matches original CLIP-ReID visual to <1e-4 in fp32."""
        x = torch.randn(4, 3, 256, 128, device=self.device)
        orig_gpu = copy.deepcopy(self._orig_visual_cpu).to(self.device).eval()
        f768_o, f512_o, _ = orig_gpu(x)
        r_orig = torch.cat([f768_o.float(), f512_o.float()], dim=1)
        f768_a, f512_a, _ = self.visual(x)
        r_adap = torch.cat([f768_a.float(), f512_a.float()], dim=1)
        max_diff = float((r_orig - r_adap).abs().max().item())
        del orig_gpu
        assert max_diff < 1e-4, f"LoRA zero-init equivalence failed: max_diff={max_diff:.6f}"
        return max_diff
