"""Fast uint8 RAM preloading, dual-mode tqdm progress utilities, training curve plotting & VLM helpers."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from PIL import ImageOps
import torch
import torch.nn.functional as F
from tqdm import tqdm

from core.datasets import build_eval_loader
from core.tta_adapters import AdaptableCLIPReID
from core.vlm_wrappers import SigLIP2Wrapper


class _LogProgress:
    """Clean non-TTY fallback progress wrapper (prints ~10% milestone lines instead of raw \\r spam)."""

    def __init__(self, iterable: Iterable[Any], total: Optional[int], desc: str, unit: str):
        self._iterable = iterable
        if total is None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = total
        self.desc = desc
        self.unit = unit
        self._postfix = ""
        self._t0 = time.time()
        self._count = 0
        self._log_every = max(1, (total + 9) // 10) if (total and total > 0) else 50

    def set_postfix_str(self, s: str, refresh: bool = False) -> None:
        self._postfix = s

    def _emit(self) -> None:
        el = max(1e-6, time.time() - self._t0)
        rate = self._count / el
        tail = f" | {self._postfix}" if self._postfix else ""
        if self.total and self.total > 0:
            pct = 100.0 * self._count / self.total
            eta = max(0.0, (self.total - self._count) / max(rate, 1e-6))
            print(
                f"  [{self.desc}] {self._count}/{self.total} ({pct:5.1f}%) | "
                f"{el:.1f}s elapsed, ETA {eta:.1f}s ({rate:.1f} {self.unit}/s){tail}",
                flush=True,
            )
        else:
            print(f"  [{self.desc}] {self._count} {self.unit} | {el:.1f}s ({rate:.1f} {self.unit}/s){tail}", flush=True)

    def __iter__(self) -> Iterator[Any]:
        for item in self._iterable:
            yield item
            self._count += 1
            if self._count == 1 or (self._count % self._log_every == 0) or (self.total and self._count == self.total):
                self._emit()

    def close(self) -> None:
        pass


class _ThrottledTqdm(tqdm):
    """tqdm subclass whose `set_postfix_str` defaults to `refresh=False` so `mininterval` is strictly respected."""

    def set_postfix_str(self, s: str = "", refresh: bool = False) -> None:
        super().set_postfix_str(s, refresh=refresh)


def make_progress(
    iterable: Iterable[Any],
    total: Optional[int] = None,
    desc: str = "",
    unit: str = "step",
    leave: bool = False,
    mininterval: float = 1.0,
    disable: bool = False,
):
    """Dual-mode progress bar: interactive `tqdm` on TTY, clean 10% milestone logs when redirected."""
    if disable or os.environ.get("POLAR_QUIET", "0") == "1":
        return _SilentProgress(iterable)
    use_tty = sys.stderr.isatty() and os.environ.get("POLAR_NO_TQDM", "0") != "1"
    if use_tty:
        return _ThrottledTqdm(
            iterable,
            total=total,
            desc=desc,
            unit=unit,
            leave=leave,
            mininterval=mininterval,
            dynamic_ncols=True,
        )
    return _LogProgress(iterable, total=total, desc=desc, unit=unit)


class _SilentProgress:
    """Zero-output wrapper keeping `.set_postfix_str()` API identical when disabled."""

    def __init__(self, iterable: Iterable[Any]):
        self._iterable = iterable

    def set_postfix_str(self, s: str, refresh: bool = False) -> None:
        pass

    def __iter__(self) -> Iterator[Any]:
        return iter(self._iterable)

    def close(self) -> None:
        pass


def save_training_curve(history: List[Dict[str, Any]], out_prefix: str, title: str = "Training Progress") -> Tuple[str, str]:
    """Save training history JSON and clean 2-panel convergence PNG (matplotlib Agg, zero GUI/extra deps)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    hist_path = f"{out_prefix}_history.json"
    png_path = f"{out_prefix}_curve.png"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if not history:
        return hist_path, png_path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    losses = [h["loss"] for h in history]
    lrs = [h["lr"] for h in history]
    val_pts = [(h["epoch"], h["val_mAP"], h["val_R1"]) for h in history if "val_mAP" in h]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=150)

    # Panel (a): Training loss + LR schedule
    ax0 = axes[0]
    ax0.plot(epochs, losses, color="#1F77B4", marker="o", ms=3.5, lw=1.8, label="Train Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss", color="#1F77B4")
    ax0.grid(True, ls="--", alpha=0.35)
    ax0_r = ax0.twinx()
    ax0_r.plot(epochs, lrs, color="#E67E22", ls="--", lw=1.4, label="LR")
    ax0_r.set_ylabel("Learning Rate", color="#E67E22")
    ax0_r.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax0.set_title("Loss & Learning Rate")

    # Panel (b): Validation mAP / Rank-1 (or Loss summary if eval skipped)
    ax1 = axes[1]
    if val_pts:
        ve = [p[0] for p in val_pts]
        vm = [p[1] for p in val_pts]
        vr = [p[2] for p in val_pts]
        ax1.plot(ve, vm, color="#2E86C1", marker="s", ms=4.5, lw=1.8, label="Val mAP (%)")
        ax1.plot(ve, vr, color="#27AE60", marker="^", ms=4.5, lw=1.8, label="Val Rank-1 (%)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy (%)")
        ax1.legend(loc="lower right", frameon=True)
        ax1.grid(True, ls="--", alpha=0.35)
        ax1.set_title("In-Domain Validation")
    else:
        ax1.plot(epochs, lrs, color="#E67E22", marker="o", ms=3.5, lw=1.8, label="Learning Rate")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Learning Rate")
        ax1.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax1.grid(True, ls="--", alpha=0.35)
        ax1.set_title("LR Schedule (Validation Skipped)")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return hist_path, png_path


def preload_u8_tensor(
    samples,
    mode: str = "resize_256x128",
    batch_size: int = 256,
    num_workers: int = 6,
    desc: str = "Preload imgs",
    show_progress: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode dataset once into contiguous CPU uint8 [N, 3, H, W] tensor."""
    loader = build_eval_loader(samples, mode=mode, batch_size=batch_size, num_workers=num_workers)
    imgs, pids, cams = [], [], []
    pbar = make_progress(loader, total=len(loader), desc=desc, unit="batch", disable=(not show_progress))
    for x_u8, pid, cam, _ in pbar:
        imgs.append(x_u8)
        pids.append(pid)
        cams.append(cam)
    pbar.close()
    return torch.cat(imgs, dim=0), torch.cat(pids, dim=0), torch.cat(cams, dim=0)


@torch.no_grad()
def extract_adaptable_from_u8(
    model: AdaptableCLIPReID,
    imgs_u8: torch.Tensor,
    batch_size: int = 256,
) -> Dict[str, torch.Tensor]:
    """Fast GPU feature extraction directly from RAM-cached uint8 tensors."""
    reids, vls, parts = [], [], []
    N = imgs_u8.shape[0]
    for s in range(0, N, batch_size):
        x = model.normalize_u8(imgs_u8[s : s + batch_size])
        r, vl, pv = model.forward_normalized(x)
        reids.append(F.normalize(r, dim=-1).cpu())
        vls.append(F.normalize(vl, dim=-1).cpu())
        parts.append(F.normalize(pv, dim=-1).cpu())
    return {
        "reid": torch.cat(reids, dim=0),
        "vl": torch.cat(vls, dim=0),
        "part": torch.cat(parts, dim=0),
    }


@torch.no_grad()
def extract_siglip2_naflex_two_views(
    siglip2: SigLIP2Wrapper,
    samples,
    batch_size: int = 128,
    num_workers: int = 6,
    desc: str = "SigLIP2-NaFlex 2-view",
    show_progress: bool = True,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Extract frozen SigLIP 2-NaFlex original + horizontal-flip 3-strip MAP features (strictly per-image)."""
    t0 = time.time()
    loader = build_eval_loader(samples, mode="native_256x128", batch_size=batch_size, num_workers=num_workers, return_pil=True)
    vl1_list, p1_list, vl2_list, p2_list = [], [], [], []
    head = siglip2.model.vision_model.head
    device = siglip2.device

    def _run_pil_batch(pil_imgs):
        inputs = siglip2.processor(images=pil_imgs, return_tensors="pt", max_num_patches=128)
        pv = inputs["pixel_values"].to(device, non_blocking=True)
        am = inputs["pixel_attention_mask"].to(device, non_blocking=True)
        ss = inputs["spatial_shapes"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            v_out = siglip2.model.vision_model(pixel_values=pv, pixel_attention_mask=am, spatial_shapes=ss)
            g_feat = v_out.pooler_output
            hidden = v_out.last_hidden_state
            hg = int(ss[0, 0].item())
            wg = int(ss[0, 1].item())
            B_sz, D_sz = hidden.shape[0], hidden.shape[-1]
            grid = hidden[:, : hg * wg, :].reshape(B_sz, hg, wg, D_sz)
            h1 = max(1, int(round(hg * 0.42)))
            m0 = int(hg * 0.25)
            m1 = max(m0 + 1, int(hg * 0.72))
            l0 = int(hg * 0.50)
            s_up = head(grid[:, :h1, :, :].reshape(B_sz, -1, D_sz))
            s_mid = head(grid[:, m0:m1, :, :].reshape(B_sz, -1, D_sz))
            s_low = head(grid[:, l0:, :, :].reshape(B_sz, -1, D_sz))
            part = torch.stack([s_up, s_mid, s_low], dim=1)
        return F.normalize(g_feat.float(), dim=-1).cpu(), F.normalize(part.float(), dim=-1).cpu()

    pbar = make_progress(loader, total=len(loader), desc=desc, unit="batch", disable=(not show_progress))
    for pil_imgs, _, _, _ in pbar:
        g1, p1 = _run_pil_batch(pil_imgs)
        g2, p2 = _run_pil_batch([ImageOps.mirror(im) for im in pil_imgs])
        vl1_list.append(g1)
        p1_list.append(p1)
        vl2_list.append(g2)
        p2_list.append(p2)
    pbar.close()

    cache = {
        "vl_v1": torch.cat(vl1_list, dim=0),
        "part_v1": torch.cat(p1_list, dim=0),
        "vl_v2": torch.cat(vl2_list, dim=0),
        "part_v2": torch.cat(p2_list, dim=0),
    }
    return cache, time.time() - t0
