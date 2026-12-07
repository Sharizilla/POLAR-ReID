"""Unified VLM & ReID backbone wrappers for RTX 3090 (bf16 + fp32-safe outputs).

Covers:
1. CLIPReIDWrapper: Exact key-for-key loader for official CLIP-ReID ViT-B-16 checkpoints
   (auto-detects stride=16 vs stride=12, separates ReID retrieval feat vs pre-BNNeck 512-D VL feat,
    and locks BNNeck in eval() mode). Uses CLIP-ReID's (0.5, 0.5, 0.5) normalization.
2. OpenAICLIPWrapper: Frozen HuggingFace openai/clip-vit-base-patch16 (supports letterbox 224x224
   and 256x128 2D pos-embed interpolation, plus 3-strip part-level VL features).
3. SigLIP2Wrapper: Frozen HuggingFace google/siglip2-base-patch16-256 (resize / letterbox / 256x128
   with H/W orientation sanity test) and google/siglip2-base-patch16-naflex (native 2:1 aspect ratio).
   Strictly preserves native logit_scale & logit_bias, uses pooler_output (no CLS), and lowercases text.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor


def _as_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    raise TypeError(f"Unexpected model output type: {type(out)}")


def _split_3_strips(patch_grid: torch.Tensor) -> torch.Tensor:
    """Pool [B, H, W, D] patch grid into 3 vertical strips [B, 3, D] (upper / middle / lower)."""
    H = patch_grid.shape[1]
    h1 = max(1, int(round(H * 0.42)))
    upper = patch_grid[:, :h1, :, :].mean(dim=(1, 2))
    mid = patch_grid[:, int(H * 0.25) : max(int(H * 0.25) + 1, int(H * 0.72)), :, :].mean(dim=(1, 2))
    lower = patch_grid[:, int(H * 0.50) :, :, :].mean(dim=(1, 2))
    return torch.stack([upper, mid, lower], dim=1)


# ---------------------------------------------------------------------------
# 1. Self-contained exact CLIP-ReID ViT-B/16 loader (no legacy timm/PIL bugs)
# ---------------------------------------------------------------------------
class _ClipLayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        return super().forward(x.float()).to(orig_dtype)


class _QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class _ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = _ClipLayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", _QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = _ClipLayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class _ClipTransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        self.resblocks = nn.Sequential(*[_ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resblocks(x)


class _CLIPReIDVisual(nn.Module):
    def __init__(self, h_res: int, w_res: int, patch_size: int, stride_size: int, width: int = 768, layers: int = 12, heads: int = 12, output_dim: int = 512):
        super().__init__()
        self.h_resolution = h_res
        self.w_resolution = w_res
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=stride_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(h_res * w_res + 1, width))
        self.ln_pre = _ClipLayerNorm(width)
        self.transformer = _ClipTransformer(width, layers, heads)
        self.ln_post = _ClipLayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv1(x)  # [B, 768, H_g, W_g]
        B, C, Hg, Wg = x.shape
        x = x.reshape(B, C, Hg * Wg).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype).view(1, 1, -1).expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x12 = self.ln_post(x)
        xproj = x12 @ self.proj.to(x12.dtype)
        # Global features
        img_feat = x12[:, 0]         # [B, 768]
        img_feat_proj = xproj[:, 0]  # [B, 512]
        # 3-strip part-level VL features from spatial patch tokens
        patch_proj = xproj[:, 1:].reshape(B, Hg, Wg, -1)
        part_proj = _split_3_strips(patch_proj)  # [B, 3, 512]
        return img_feat, img_feat_proj, part_proj


class CLIPReIDWrapper:
    """Loads official CLIP-ReID Stage-2 ViT-B/16 checkpoint + frozen OpenAI CLIP text encoder."""

    def __init__(self, ckpt_path: str, clip_hf_id: str = "openai/clip-vit-base-patch16", device: str = "cuda"):
        self.device = device
        self.name = f"CLIP-ReID ({os.path.basename(ckpt_path)})"
        self.is_siglip = False

        raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        sd = {k.replace("module.", ""): v for k, v in raw_sd.items()}

        pos = sd["image_encoder.positional_embedding"]
        num_patches = pos.shape[0] - 1
        # Auto-infer stride from standard 256x128 input
        if num_patches == 16 * 8:
            stride, h_res, w_res = 16, 16, 8
        elif num_patches == 21 * 10:
            stride, h_res, w_res = 12, 21, 10
        else:
            raise ValueError(f"Unexpected CLIP-ReID num_patches={num_patches} for 256x128 input")

        self.stride = stride
        self.visual = _CLIPReIDVisual(h_res=h_res, w_res=w_res, patch_size=16, stride_size=stride)
        vis_sd = {k[len("image_encoder.") :]: v for k, v in sd.items() if k.startswith("image_encoder.")}
        missing, unexpected = self.visual.load_state_dict(vis_sd, strict=True)
        assert not missing and not unexpected, f"CLIP-ReID load mismatch: {missing}, {unexpected}"
        self.visual.to(device).eval()

        # Also load BNNeck (strictly locked in eval mode) to support both before/after neck check
        self.bn = nn.BatchNorm1d(768)
        self.bn_proj = nn.BatchNorm1d(512)
        self.bn.load_state_dict({k[len("bottleneck.") :]: v for k, v in sd.items() if k.startswith("bottleneck.")}, strict=False)
        self.bn_proj.load_state_dict({k[len("bottleneck_proj.") :]: v for k, v in sd.items() if k.startswith("bottleneck_proj.")}, strict=False)
        self.bn.to(device).eval()
        self.bn_proj.to(device).eval()

        # CLIP-ReID uses mean=0.5, std=0.5 (verified from configs/person/vit_clipreid.yml)
        self.mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)

        # Frozen CLIP text encoder (identical to CLIP-ReID's frozen text tower)
        self._hf_clip = CLIPModel.from_pretrained(clip_hf_id).to(device).eval()
        self._hf_proc = CLIPProcessor.from_pretrained(clip_hf_id)
        self.logit_scale = float(self._hf_clip.logit_scale.exp().item())
        self.logit_bias = None

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        inputs = self._hf_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out = self._hf_clip.get_text_features(**inputs)
        return F.normalize(_as_tensor(out).float(), dim=-1)

    def offload_text_encoder(self):
        self._hf_clip.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def extract_loader(self, loader) -> Dict[str, torch.Tensor]:
        reid_before, reid_after, vl_feats, part_feats, pids, camids = [], [], [], [], [], []
        self.visual.eval()
        self.bn.eval()
        self.bn_proj.eval()
        for imgs_u8, pid, cam, _ in loader:
            x = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                f768, f512, p512 = self.visual(x)
                bf768 = self.bn(f768.float())
                bf512 = self.bn_proj(f512.float())
            reid_before.append(torch.cat([f768.float(), f512.float()], dim=1).cpu())
            reid_after.append(torch.cat([bf768.float(), bf512.float()], dim=1).cpu())
            vl_feats.append(f512.float().cpu())
            part_feats.append(p512.float().cpu())
            pids.append(pid)
            camids.append(cam)
        return {
            "reid_feat": torch.cat(reid_before, dim=0),       # official NECK_FEAT='before'
            "reid_feat_bn": torch.cat(reid_after, dim=0),
            "vl_feat": torch.cat(vl_feats, dim=0),            # 512-D aligned with text space
            "part_vl_feat": torch.cat(part_feats, dim=0),     # [N, 3, 512]
            "pids": torch.cat(pids, dim=0),
            "camids": torch.cat(camids, dim=0),
        }


# ---------------------------------------------------------------------------
# 2. Frozen OpenAI CLIP ViT-B/16 Wrapper
# ---------------------------------------------------------------------------
class OpenAICLIPWrapper:
    """Frozen HuggingFace openai/clip-vit-base-patch16 supporting 224 letterbox & 256x128 interp."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch16", device: str = "cuda"):
        self.device = device
        self.name = f"OpenAI-CLIP ({model_id})"
        self.is_siglip = False
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.logit_scale = float(self.model.logit_scale.exp().item())
        self.logit_bias = None
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out = self.model.get_text_features(**inputs)
        return F.normalize(_as_tensor(out).float(), dim=-1)

    @torch.no_grad()
    def extract_loader(self, loader, interpolate_pos: bool = False) -> Dict[str, torch.Tensor]:
        vl_feats, part_feats, pids, camids = [], [], [], []
        self.model.eval()
        for imgs_u8, pid, cam, _ in loader:
            x = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
            H_img, W_img = x.shape[2], x.shape[3]
            Hg, Wg = H_img // 16, W_img // 16
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                v_out = self.model.vision_model(pixel_values=x, interpolate_pos_encoding=interpolate_pos)
                # Global VL feat
                g_feat = self.model.visual_projection(v_out.pooler_output)
                # Spatial patch tokens -> post_layernorm -> visual_projection -> 3 vertical strips
                patch_tok = v_out.last_hidden_state[:, 1:, :]  # [B, Hg*Wg, 768]
                patch_norm = self.model.vision_model.post_layernorm(patch_tok)
                patch_proj = self.model.visual_projection(patch_norm).reshape(x.shape[0], Hg, Wg, -1)
                p_feat = _split_3_strips(patch_proj)
            vl_feats.append(g_feat.float().cpu())
            part_feats.append(p_feat.float().cpu())
            pids.append(pid)
            camids.append(cam)
        all_vl = torch.cat(vl_feats, dim=0)
        return {
            "reid_feat": all_vl,
            "vl_feat": all_vl,
            "part_vl_feat": torch.cat(part_feats, dim=0),
            "pids": torch.cat(pids, dim=0),
            "camids": torch.cat(camids, dim=0),
        }


# ---------------------------------------------------------------------------
# 3. Frozen SigLIP 2 Wrapper (FixRes 256 & Native Aspect-Ratio NaFlex)
# ---------------------------------------------------------------------------
class SigLIP2Wrapper:
    """Frozen HuggingFace SigLIP 2 (base-patch16-256 & base-patch16-naflex).

    Strict safeguards:
    - Mean=(0.5,0.5,0.5), Std=(0.5,0.5,0.5)
    - Uses pooler_output (MAP head; no CLS token)
    - Text forced to lowercase with padding='max_length', max_length=64
    - Retains native logit_scale and logit_bias
    """

    def __init__(self, model_id: str = "google/siglip2-base-patch16-256", device: str = "cuda"):
        self.device = device
        self.model_id = model_id
        self.is_naflex = "naflex" in model_id.lower()
        self.name = f"SigLIP2 ({model_id.split('/')[-1]})"
        self.is_siglip = True

        load_dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        try:
            self.model = AutoModel.from_pretrained(model_id, dtype=load_dtype).to(device).eval()
        except TypeError:
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=load_dtype).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.logit_scale = float(self.model.logit_scale.exp().float().item())
        self.logit_bias = float(self.model.logit_bias.float().item()) if hasattr(self.model, "logit_bias") else None
        self.mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        # Official SigLIP 2 requirement: lowercase + max_length=64
        low_texts = [t.lower() for t in texts]
        inputs = self.processor(
            text=low_texts,
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True,
        ).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            out = self.model.get_text_features(**inputs)
        return F.normalize(_as_tensor(out).float(), dim=-1)

    @torch.no_grad()
    def verify_hw_orientation(self) -> Dict[str, float]:
        """Unit test verifying 256x128 2D pos-embed interpolation does NOT transpose (H, W)."""
        if self.is_naflex:
            return {"status": 1.0, "note_naflex": 1.0}
        # Create synthetic 256x128 image: top half pure white (1.0), bottom half pure black (-1.0)
        x = torch.full((1, 3, 256, 128), -1.0, device=self.device, dtype=next(self.model.parameters()).dtype)
        x[:, :, :128, :] = 1.0
        v_out = self.model.vision_model(pixel_values=x, interpolate_pos_encoding=True)
        tok = v_out.last_hidden_state.float()  # [1, 128, 768]
        assert tok.shape[1] == 16 * 8, f"Expected 128 tokens for 256x128, got {tok.shape}"
        grid_hw = tok.reshape(1, 16, 8, -1)
        # Top-half vs bottom-half mean cosine diff should be MUCH larger than left-half vs right-half
        top_bot_diff = float((grid_hw[:, :8].mean(dim=(1, 2)) - grid_hw[:, 8:].mean(dim=(1, 2))).norm().item())
        left_right_diff = float((grid_hw[:, :, :4].mean(dim=(1, 2)) - grid_hw[:, :, 4:].mean(dim=(1, 2))).norm().item())
        assert top_bot_diff > left_right_diff * 2.0, (
            f"SigLIP2 256x128 pos-embed orientation appears transposed: "
            f"top_bot_diff={top_bot_diff:.4f}, left_right_diff={left_right_diff:.4f}"
        )
        return {"top_bot_diff": top_bot_diff, "left_right_diff": left_right_diff, "ratio": top_bot_diff / max(1e-6, left_right_diff)}

    @torch.no_grad()
    def extract_loader(self, loader, interpolate_pos: bool = False, max_num_patches: int = 256) -> Dict[str, torch.Tensor]:
        vl_feats, part_feats, pids, camids = [], [], [], []
        self.model.eval()

        if self.is_naflex:
            # Loader returns list of PIL images
            for pil_imgs, pid, cam, _ in loader:
                inputs = self.processor(
                    images=pil_imgs,
                    return_tensors="pt",
                    max_num_patches=max_num_patches,
                )
                pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
                attn_mask = inputs["pixel_attention_mask"].to(self.device, non_blocking=True)
                spatial_shapes = inputs["spatial_shapes"].to(self.device, non_blocking=True)  # [B, 2] -> (H_g, W_g)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                    v_out = self.model.vision_model(
                        pixel_values=pixel_values,
                        pixel_attention_mask=attn_mask,
                        spatial_shapes=spatial_shapes,
                    )
                    g_feat = v_out.pooler_output  # [B, D]
                    hidden = v_out.last_hidden_state  # [B, L, D]
                    # Pool 3 vertical strips per image through the MAP head for VL alignment
                    head = self.model.vision_model.head
                    # Fast vectorized path when all images in batch share the same (hg, wg)
                    if (spatial_shapes == spatial_shapes[0]).all():
                        hg = int(spatial_shapes[0, 0].item())
                        wg = int(spatial_shapes[0, 1].item())
                        B_sz, D_sz = hidden.shape[0], hidden.shape[-1]
                        grid = hidden[:, : hg * wg, :].reshape(B_sz, hg, wg, D_sz)
                        h1 = max(1, int(round(hg * 0.42)))
                        m0 = int(hg * 0.25)
                        m1 = max(m0 + 1, int(hg * 0.72))
                        l0 = int(hg * 0.50)
                        s_up = head(grid[:, :h1, :, :].reshape(B_sz, -1, D_sz))
                        s_mid = head(grid[:, m0:m1, :, :].reshape(B_sz, -1, D_sz))
                        s_low = head(grid[:, l0:, :, :].reshape(B_sz, -1, D_sz))
                        p_feat = torch.stack([s_up, s_mid, s_low], dim=1)
                    else:
                        batch_parts = []
                        for bi in range(hidden.shape[0]):
                            hg = int(spatial_shapes[bi, 0].item())
                            wg = int(spatial_shapes[bi, 1].item())
                            n_valid = hg * wg
                            grid = hidden[bi, :n_valid, :].reshape(1, hg, wg, -1)
                            h1 = max(1, int(round(hg * 0.42)))
                            m0 = int(hg * 0.25)
                            m1 = max(m0 + 1, int(hg * 0.72))
                            l0 = int(hg * 0.50)
                            s_up = head(grid[:, :h1, :, :].reshape(1, -1, grid.shape[-1])).squeeze(0)
                            s_mid = head(grid[:, m0:m1, :, :].reshape(1, -1, grid.shape[-1])).squeeze(0)
                            s_low = head(grid[:, l0:, :, :].reshape(1, -1, grid.shape[-1])).squeeze(0)
                            batch_parts.append(torch.stack([s_up, s_mid, s_low], dim=0))
                        p_feat = torch.stack(batch_parts, dim=0)
                vl_feats.append(g_feat.float().cpu())
                part_feats.append(p_feat.float().cpu())
                pids.append(pid)
                camids.append(cam)
        else:
            head = self.model.vision_model.head
            for imgs_u8, pid, cam, _ in loader:
                x = imgs_u8.to(self.device, non_blocking=True).float().div_(255.0)
                H_img, W_img = x.shape[2], x.shape[3]
                Hg, Wg = H_img // 16, W_img // 16
                x = (x - self.mean) / self.std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                    v_out = self.model.vision_model(pixel_values=x, interpolate_pos_encoding=interpolate_pos)
                    g_feat = v_out.pooler_output
                    patch_grid = v_out.last_hidden_state.reshape(x.shape[0], Hg, Wg, -1)
                    h1 = max(1, int(round(Hg * 0.42)))
                    m0 = int(Hg * 0.25)
                    m1 = max(m0 + 1, int(Hg * 0.72))
                    l0 = int(Hg * 0.50)
                    B_sz, D_sz = x.shape[0], patch_grid.shape[-1]
                    s_up = head(patch_grid[:, :h1, :, :].reshape(B_sz, -1, D_sz))
                    s_mid = head(patch_grid[:, m0:m1, :, :].reshape(B_sz, -1, D_sz))
                    s_low = head(patch_grid[:, l0:, :, :].reshape(B_sz, -1, D_sz))
                    p_feat = torch.stack([s_up, s_mid, s_low], dim=1)
                vl_feats.append(g_feat.float().cpu())
                part_feats.append(p_feat.float().cpu())
                pids.append(pid)
                camids.append(cam)

        all_vl = torch.cat(vl_feats, dim=0)
        return {
            "reid_feat": all_vl,
            "vl_feat": all_vl,
            "part_vl_feat": torch.cat(part_feats, dim=0),
            "pids": torch.cat(pids, dim=0),
            "camids": torch.cat(camids, dim=0),
        }
