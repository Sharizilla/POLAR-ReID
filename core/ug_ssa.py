"""UG-SSA (Module 2 of POLAR-ReID): Uncertainty-Gated Semantic Subspace Adaptation.

Strictly causal, zero-raw-image-storage online streaming TTA engine for Person Re-ID:
- Image-free GPU feature queue (Q=2048, zero raw images) with optional PG-DU orthogonal rotation sync.
- GPU-side ReID-safe weak view augmentation (horizontal flip + mild brightness/contrast/crop; no hue shift).
- Supports clean head-to-head ablations:
    1) 'source_only'        : No adaptation reference
    2) 'pure_visual_tta'    : Visual Top-K neighbor pulling + queue InfoNCE + view consistency + L2-SP
    3) 'ug_ssa_self'        : Single-model POLAR-ReID (frozen phi_0 512-D self-VL + ORPS-QR + Top-12% hard conflict mining)
    4) 'ug_ssa_siglip2'     : Dual-referee POLAR-ReID (frozen SigLIP 2-NaFlex 3-strip MAP Head + ORPS-QR + Top-12% hard mining)
- Non-i.i.d. anti-collapse safeguards:
    * Frozen BNNeck (eval mode)
    * Burst-batch detection via frozen phi_0 batch mean pairwise cosine
    * Effective rank (erank) monitoring
    * Full-queue InfoNCE denominator + L2-SP + gentle frozen-feature anchoring (protects NQR)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from core.tta_adapters import AdaptableCLIPReID
from core.orps import ORPSStreamingReferee


@dataclass
class UGSSAConfig:
    method: str = "ug_ssa_self"        # source_only | pure_visual_tta | ug_ssa_self | ug_ssa_siglip2
    adapt_mode: str = "lora_last6"     # lora_last6 | ln_only | ln_plus_lora_last6
    lora_r: int = 8
    lora_alpha: float = 16.0
    lr: float = 2.5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    queue_size: int = 2048
    use_reservoir: bool = True         # Dual FIFO (50%) + Reservoir (50%) image-free queue for STRIDE non-i.i.d. diversity
    # Visual candidate mining (calibrated for zero-mean frozen-BNNeck isotropic space)
    top_k_cand: int = 24
    vis_pos_thresh: float = 0.50       # visual similarity gate for positive candidates (after_bn EER ~ 0.48)
    vis_hard_thresh: float = 0.35      # visual similarity gate for confusing hard-negative candidates
    max_pos_per_row: int = 4           # cap verified positive pulls per sample to prevent single-cam over-smoothing
    # Semantic asymmetric gating
    sem_mode: str = "js_plus_qr"       # js_only | qr_only | js_plus_qr
    pos_sem_quantile: float = 0.35     # bottom 35% semantic conflict among visual neighbors -> verified positives
    hard_neg_quantile: float = 0.88    # top 12% semantic conflict among visual neighbors -> hard negatives (70-98% FP purity)
    min_joint_rel: float = 0.35        # perturbation stability gate (rejects mutually blurry/unstable pairs)
    # Loss weights (canonical unified single-config operating point)
    temp_nce: float = 0.08
    w_view: float = 0.4                # self-supervised two-view consistency
    w_pos: float = 1.0                 # semantic-verified cross-sample positive alignment (InfoNCE)
    w_hard_neg: float = 0.6            # high-conflict hard negative margin push
    hard_neg_margin: float = 0.15      # push confusing semantic-conflict false positives below centered cos 0.15
    w_l2sp: float = 0.30               # parameter anchor to phi_0 (base floor; adaptive up to l2sp_max=0.90)
    w_feat_anchor: float = 0.15        # balanced representation anchor (base floor; adaptive up to anc_max=0.38)
    # Non-i.i.d. anti-collapse safeguards
    enable_burst_guard: bool = True    # set False only for controlled synthetic burst-guard ablation
    burst_cos_thresh: float = 0.28     # fallback when adaptive_thresholds=False (default uses adaptive mu_0 + 2.5*sigma_0)
    cross_step_gap: int = 2            # prioritize cross-window queue neighbors (step_t - step_q >= gap) in burst batches
    sync_queue_with_pgdu: bool = True
    # --- Canonical UG-SSA (Abstention InfoNCE + 2nd-Order Reciprocal Semantic Distillation + EMA Teacher) ---
    use_full_ugssa: bool = True        # canonical unified POLAR-ReID UG-SSA enabled by default
    ema_momentum: float = 0.96         # smooth EMA teacher on trainable params only (~0.84 MB VRAM)
    use_abstention_nce: bool = True    # mask unverified Top-K neighbors out of negative denominator (avoid FN repulsion)
    use_recip_distill: bool = True     # 2nd-order k-reciprocal + ORPS semantic-refined neighborhood distillation
    k_graph: int = 20                  # top-k neighbors for online 2nd-order reciprocal graph in Q=2048 pool
    alpha_recip: float = 0.45          # weight of 2nd-order reciprocal similarity in refined teacher score
    eta_sem: float = 0.14              # weight of reliability-gated ORPS semantic conflict penalty in teacher score
    temp_distill_t: float = 0.06       # teacher temperature for soft neighborhood distillation
    temp_distill_s: float = 0.08       # student temperature for soft neighborhood distillation
    w_distill: float = 2.0             # weight of reciprocal semantic neighborhood distillation loss
    require_mnn_pos: bool = True       # require Mutual Nearest Neighbor (MNN) for positive pulls
    adaptive_thresholds: bool = True   # distribution-adaptive burst_thresh and hard_neg_margin without per-dataset tuning
    # --- Stream-Coherence Adaptive Anchor (Unified single operating point across STRIDE & sparse i.i.d.) ---
    use_adaptive_anchor: bool = True   # True enables feedback-free frozen-phi_0 reciprocal-cohesion anchor scaling
    coh_rho_low: float = 0.32          # frozen-phi_0 2nd-order reciprocal cohesion below which full anchoring engages
    coh_rho_high: float = 0.37         # cohesion above which full plasticity (w_feat_anchor, w_l2sp, lr) is retained
    anc_max: float = 0.38              # upper feature-anchor weight under high-dilution chaotic streams
    l2sp_max: float = 0.90             # upper L2-SP weight under high-dilution chaotic streams
    lr_min_ratio: float = 0.80         # mild step-size damping floor under high-dilution streams (0.80 * 2.5e-4 = 2.0e-4)
    coh_sense_every: int = 4           # sense frozen-phi_0 cohesion every N steps (<0.3 ms/step amortized)
    coh_ema: float = 0.80              # EMA smoothing over cohesion readings
    seed: int = 42


def gpu_reid_weak_aug(x_u8: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Fast GPU-only ReID-safe weak style augmentation on uint8 [B, 3, H, W] -> float [0, 1].

    Preserves clothing colors (no hue shift) while perturbing illumination/contrast/mirroring
    and slight bounding-box shift to measure epistemic attribute stability and build clean positive views.
    """
    x = x_u8.float().div(255.0)
    B, C, H, W = x.shape
    dev = x.device

    # 1) Horizontal flip (p = 0.75 per sample for perturbation stability view)
    flip_mask = torch.rand((B, 1, 1, 1), device=dev, generator=gen) < 0.75
    x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

    # 2) Mild illumination & contrast jitter (simulates camera exposure/gamma shift without shifting hue)
    bright = 1.0 + (torch.rand((B, 1, 1, 1), device=dev, generator=gen) * 0.30 - 0.15)
    contrast = 1.0 + (torch.rand((B, 1, 1, 1), device=dev, generator=gen) * 0.30 - 0.15)
    mean_lum = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_lum) * contrast + mean_lum * bright
    x = x.clamp(0.0, 1.0)

    # 3) Mild scale/shift crop (92%-100% area, keeps full head-to-toe body visible for 3-strip parts)
    pad_h, pad_w = 8, 4
    x_pad = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    dy = torch.randint(0, 2 * pad_h + 1, (1,), device=dev, generator=gen).item()
    dx = torch.randint(0, 2 * pad_w + 1, (1,), device=dev, generator=gen).item()
    x = x_pad[:, :, dy : dy + H, dx : dx + W]
    return x


def compute_effective_rank(feats: torch.Tensor) -> float:
    """Compute exponential Shannon entropy of singular values (erank) to detect Rank-1 collapse."""
    z = F.normalize(feats.detach().float(), dim=-1)
    z = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = (s * s) / ((s * s).sum().clamp_min(1e-12))
    p = p[p > 1e-12]
    h = -(p * torch.log(p)).sum()
    return float(torch.exp(h).item())


class ImageFreeFeatureQueue:
    """Fixed-capacity GPU Dual Queue (FIFO + Vitter Reservoir) storing only compact features (zero raw images).

    In single-camera chronological streams (STRIDE), a pure FIFO queue is rapidly overwritten by the current
    camera. Splitting capacity 50/50 into FIFO + Reservoir retains PG-DU-aligned features from earlier
    cameras without raw image retention.
    """

    def __init__(
        self,
        capacity: int,
        reid_dim: int,
        vl_dim: int,
        num_attrs: int,
        num_slots: int,
        use_reservoir: bool = True,
        seed: int = 42,
        device: str = "cuda",
    ):
        self.capacity = int(capacity)
        self.use_reservoir = bool(use_reservoir)
        self.fifo_cap = (self.capacity // 2) if self.use_reservoir else self.capacity
        self.res_cap = self.capacity - self.fifo_cap
        self.device = device

        self.fifo_ptr = 0
        self.fifo_size = 0
        self.res_size = 0
        self.total_seen = 0
        self._cpu_gen = torch.Generator()
        self._cpu_gen.manual_seed(seed + 1337)

        # Storage: `reid_canon` stores canonical phi_0-aligned features when DirectOneHopPGDU is used,
        # so queue features are projected forward in one hop without compounding over long streams.
        self.reid_feats = torch.zeros((self.capacity, reid_dim), dtype=torch.float32, device=device)
        self.reid_canon = torch.zeros((self.capacity, reid_dim), dtype=torch.float32, device=device)
        self.vl_feats_w = torch.zeros((self.capacity, vl_dim), dtype=torch.float32, device=device)
        self.slot_probs = torch.zeros((self.capacity, num_attrs), dtype=torch.float32, device=device)
        self.slot_stab = torch.zeros((self.capacity, num_slots), dtype=torch.float32, device=device)
        self.step_ids = torch.full((self.capacity,), -1, dtype=torch.long, device=device)

    @property
    def size(self) -> int:
        return self.fifo_size + self.res_size

    @torch.no_grad()
    def enqueue(
        self,
        reid_feat: torch.Tensor,
        vl_feat_w: torch.Tensor,
        slot_probs: torch.Tensor,
        slot_stab: torch.Tensor,
        step_id: int,
        reid_canon: Optional[torch.Tensor] = None,
    ):
        B = reid_feat.shape[0]
        if B == 0:
            return
        rf = F.normalize(reid_feat.detach().float(), dim=-1)
        rc = F.normalize(reid_canon.detach().float(), dim=-1) if reid_canon is not None else rf
        vf = F.normalize(vl_feat_w.detach().float(), dim=-1)
        sp = slot_probs.detach().float()
        ss = slot_stab.detach().float()

        # 1) Write to FIFO half [0 : fifo_cap]
        idx = (torch.arange(B, device=self.device) + self.fifo_ptr) % self.fifo_cap
        self.reid_feats[idx] = rf
        self.reid_canon[idx] = rc
        self.vl_feats_w[idx] = vf
        self.slot_probs[idx] = sp
        self.slot_stab[idx] = ss
        self.step_ids[idx] = int(step_id)
        self.fifo_ptr = (self.fifo_ptr + B) % self.fifo_cap
        self.fifo_size = min(self.fifo_cap, self.fifo_size + B)

        # 2) Vitter Reservoir Sampling into [fifo_cap : capacity]
        if self.res_cap > 0:
            src_idxs: List[int] = []
            dst_slots: List[int] = []
            for bi in range(B):
                n = self.total_seen
                self.total_seen += 1
                if self.res_size < self.res_cap:
                    src_idxs.append(bi)
                    dst_slots.append(self.fifo_cap + self.res_size)
                    self.res_size += 1
                else:
                    r = int(torch.randint(0, n + 1, (1,), generator=self._cpu_gen).item())
                    if r < self.res_cap:
                        src_idxs.append(bi)
                        dst_slots.append(self.fifo_cap + r)
            if src_idxs:
                s_t = torch.tensor(src_idxs, dtype=torch.long, device=self.device)
                d_t = torch.tensor(dst_slots, dtype=torch.long, device=self.device)
                self.reid_feats[d_t] = rf[s_t]
                self.reid_canon[d_t] = rc[s_t]
                self.vl_feats_w[d_t] = vf[s_t]
                self.slot_probs[d_t] = sp[s_t]
                self.slot_stab[d_t] = ss[s_t]
                self.step_ids[d_t] = int(step_id)

    @torch.no_grad()
    def apply_rotation(self, apply_fn, from_canonical: bool = False):
        """Sync stored historical ReID features to current phi_t via PG-DU (zero raw images)."""
        src = self.reid_canon if from_canonical else self.reid_feats
        if self.fifo_size > 0:
            self.reid_feats[: self.fifo_size] = F.normalize(apply_fn(src[: self.fifo_size]), dim=-1)
        if self.res_size > 0:
            s = self.fifo_cap
            e = self.fifo_cap + self.res_size
            self.reid_feats[s:e] = F.normalize(apply_fn(src[s:e]), dim=-1)

    def get_active(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.res_size == 0:
            n = self.fifo_size
            return (
                self.reid_feats[:n],
                self.vl_feats_w[:n],
                self.slot_probs[:n],
                self.slot_stab[:n],
                self.step_ids[:n],
            )
        if self.fifo_size == self.fifo_cap and self.res_size == self.res_cap:
            return self.reid_feats, self.vl_feats_w, self.slot_probs, self.slot_stab, self.step_ids
        s, e = self.fifo_cap, self.fifo_cap + self.res_size
        return (
            torch.cat([self.reid_feats[: self.fifo_size], self.reid_feats[s:e]], dim=0),
            torch.cat([self.vl_feats_w[: self.fifo_size], self.vl_feats_w[s:e]], dim=0),
            torch.cat([self.slot_probs[: self.fifo_size], self.slot_probs[s:e]], dim=0),
            torch.cat([self.slot_stab[: self.fifo_size], self.slot_stab[s:e]], dim=0),
            torch.cat([self.step_ids[: self.fifo_size], self.step_ids[s:e]], dim=0),
        )


class UGSSAEngine:
    """Single-epoch streaming TTA engine returning exact paired (z_prev, z_curr) per step for PG-DU."""

    def __init__(
        self,
        model: AdaptableCLIPReID,
        referee: Optional[ORPSStreamingReferee],
        cfg: UGSSAConfig,
        device: str = "cuda",
    ):
        self.model = model
        self.referee = referee
        self.cfg = cfg
        self.device = device

        # Configure trainable parameters and reset to clean source weights
        if cfg.method == "source_only":
            self.trainable_params = model.configure("frozen")
            self.optimizer = None
        else:
            self.trainable_params = model.configure(
                adapt_mode=cfg.adapt_mode,
                lora_r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
            )
            self.optimizer = torch.optim.AdamW(
                self.trainable_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )

        vl_dim = int(referee.T_w.shape[1]) if referee is not None else 512
        num_attrs = int(referee.num_attrs) if referee is not None else 32
        num_slots = int(referee.num_slots) if referee is not None else 8

        reid_dim = int(getattr(model, "reid_dim", 1280))
        self.queue = ImageFreeFeatureQueue(
            capacity=cfg.queue_size,
            reid_dim=reid_dim,
            vl_dim=vl_dim,
            num_attrs=num_attrs,
            num_slots=num_slots,
            use_reservoir=cfg.use_reservoir,
            seed=cfg.seed,
            device=device,
        )
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(cfg.seed)

        # Lightweight EMA teacher over trainable params ONLY (~0.84 MB VRAM) for stable targets
        self._ema_params: Dict[str, torch.Tensor] = {}
        if cfg.use_full_ugssa and cfg.method != "source_only":
            for name, p in self.model.visual.named_parameters():
                if p.requires_grad:
                    self._ema_params[name] = p.detach().clone()

        # Running baseline off-diagonal cosine stats from frozen phi_0 for distribution-adaptive burst detection
        self._base_cos_mean: Optional[float] = None
        self._base_cos_std: Optional[float] = None

        # Feedback-free frozen-phi_0 FIFO ring (fp16, ~5 MB) for Stream-Coherence Adaptive Anchor
        self._base_lr = float(cfg.lr)
        self._base_anc = float(cfg.w_feat_anchor)
        self._base_l2sp = float(cfg.w_l2sp)
        self._eff_anc = float(cfg.w_feat_anchor)
        self._eff_l2sp = float(cfg.w_l2sp)
        self._rho_ema: Optional[float] = None
        if cfg.use_adaptive_anchor and cfg.method != "source_only":
            self._z0_ring = torch.zeros((cfg.queue_size, reid_dim), dtype=torch.float16, device=device)
        else:
            self._z0_ring = None
        self._z0_ptr = 0
        self._z0_size = 0

        self.step = 0
        self.stats = {
            "steps": 0,
            "burst_skips": 0,
            "total_pos_pairs": 0,
            "total_hard_neg_pairs": 0,
            "loss_sum": 0.0,
            "erank_history": [],
            "rho_history": [],
            "anc_history": [],
        }

    @torch.no_grad()
    def _update_adaptive_anchor(self, z0_v1: torch.Tensor):
        """Sense frozen-phi_0 2nd-order reciprocal cohesion and smoothly scale (lambda_anc, lambda_sp, lr)."""
        cfg = self.cfg
        if not cfg.use_adaptive_anchor or self._z0_ring is None or self.optimizer is None:
            return
        B = z0_v1.shape[0]
        if self._z0_size >= 256 and (self.step % max(1, cfg.coh_sense_every) == 0 or self._rho_ema is None):
            q0 = self._z0_ring[: self._z0_size].float()
            pool0 = torch.cat([z0_v1, q0], dim=0)
            M = pool0.shape[0]
            P0 = pool0 @ pool0.t()
            P0.fill_diagonal_(-1e9)
            kg = min(cfg.k_graph, M - 1)
            tv, ti = torch.topk(P0, k=kg, dim=1)
            W0 = torch.zeros((M, M), dtype=torch.float32, device=self.device)
            W0.scatter_(1, ti, F.softmax(tv / 0.10, dim=1))
            W0n = F.normalize(W0, dim=-1)
            S_rec0 = W0n[:B] @ W0n.t()
            top1_idx = P0[:B].argmax(dim=1, keepdim=True)
            r0 = float(torch.gather(S_rec0, 1, top1_idx).mean().item())
            if self._rho_ema is None:
                self._rho_ema = r0
            else:
                self._rho_ema = cfg.coh_ema * self._rho_ema + (1.0 - cfg.coh_ema) * r0
            alpha_c = max(0.0, min(1.0, (cfg.coh_rho_high - self._rho_ema) / max(1e-6, cfg.coh_rho_high - cfg.coh_rho_low)))
            self._eff_anc = self._base_anc + max(0.0, cfg.anc_max - self._base_anc) * alpha_c
            self._eff_l2sp = self._base_l2sp + max(0.0, cfg.l2sp_max - self._base_l2sp) * alpha_c
            cur_lr = self._base_lr * (1.0 - (1.0 - cfg.lr_min_ratio) * alpha_c)
            for pg in self.optimizer.param_groups:
                pg["lr"] = cur_lr
            if self.step % 20 == 0 or len(self.stats["rho_history"]) == 0:
                self.stats["rho_history"].append(round(self._rho_ema, 4))
                self.stats["anc_history"].append(round(self._eff_anc, 3))

        idx = (torch.arange(B, device=self.device) + self._z0_ptr) % cfg.queue_size
        self._z0_ring[idx] = z0_v1.detach().to(torch.float16)
        self._z0_ptr = (self._z0_ptr + B) % cfg.queue_size
        self._z0_size = min(cfg.queue_size, self._z0_size + B)

    @torch.no_grad()
    def _update_ema_params(self):
        if not self._ema_params:
            return
        m = self.cfg.ema_momentum
        for name, p in self.model.visual.named_parameters():
            if name in self._ema_params:
                self._ema_params[name].mul_(m).add_(p.detach(), alpha=1.0 - m)

    @torch.no_grad()
    def _forward_ema_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        if not self._ema_params:
            r, _, _ = self.model.forward_normalized(x_norm)
            return F.normalize(r, dim=-1)
        saved = {}
        try:
            for name, p in self.model.visual.named_parameters():
                if name in self._ema_params:
                    saved[name] = p.data.clone()
                    p.data.copy_(self._ema_params[name])
            r, _, _ = self.model.forward_normalized(x_norm)
            return F.normalize(r, dim=-1)
        finally:
            for name, p in self.model.visual.named_parameters():
                if name in saved:
                    p.data.copy_(saved[name])

    def adapt_step(
        self,
        imgs_u8: torch.Tensor,
        ext_vl_v1: Optional[torch.Tensor] = None,
        ext_part_v1: Optional[torch.Tensor] = None,
        ext_vl_v2: Optional[torch.Tensor] = None,
        ext_part_v2: Optional[torch.Tensor] = None,
        on_paired_update=None,
    ) -> Dict[str, torch.Tensor]:
        """Execute ONE strictly causal streaming TTA step on an unlabeled batch (including pid=-1).

        Returns dict containing:
            z_prev: [B, 1280] L2-normalized features before step (phi_{t-1})
            z_curr: [B, 1280] L2-normalized features after step (phi_t) for paired PG-DU update
            alpha_simplex: [B, K_total] frozen domain-invariant semantic weights for PG-DU tangent residual
            loss_val: float
        """
        self.step += 1
        cfg = self.cfg
        B = imgs_u8.shape[0]
        x1_norm = self.model.normalize_u8(imgs_u8)

        # 1) Frozen phi_0 reference (dual-state shared weights) for burst detection, self-VL referee, and anchor
        with torch.no_grad():
            r0_v1, vl0_v1, part0_v1 = self.model.forward_source_frozen(x1_norm)
            z0_v1 = F.normalize(r0_v1, dim=-1)

        # Evaluate BEFORE step (z_prev under phi_{t-1})
        with torch.no_grad():
            r_prev, _, _ = self.model.forward_normalized(x1_norm)
            z_prev = F.normalize(r_prev, dim=-1)

        # Weak augmented view on GPU (for epistemic stability + view-consistency positive)
        x2_01 = gpu_reid_weak_aug(imgs_u8.to(self.device, non_blocking=True), gen=self.gen)
        x2_norm = (x2_01 - self.model.mean) / self.model.std

        # Extract frozen semantic state (from external SigLIP2 or frozen self-VL head)
        with torch.no_grad():
            if self.referee is not None:
                if ext_vl_v1 is not None:
                    sem_state = self.referee.encode_semantic_state(
                        vl_feat=ext_vl_v1,
                        part_vl_feat=ext_part_v1,
                        vl_feat_aug=ext_vl_v2,
                        part_vl_feat_aug=ext_part_v2,
                    )
                else:
                    _, vl0_v2, part0_v2 = self.model.forward_source_frozen(x2_norm)
                    sem_state = self.referee.encode_semantic_state(
                        vl_feat=vl0_v1,
                        part_vl_feat=part0_v1,
                        vl_feat_aug=vl0_v2,
                        part_vl_feat_aug=part0_v2,
                    )
            else:
                sem_state = {
                    "slot_probs": torch.full((B, 32), 1.0 / 32.0, device=self.device),
                    "slot_stab": torch.ones((B, 8), device=self.device),
                    "alpha_simplex": torch.full((B, 32), 1.0 / 32.0, device=self.device),
                    "vl_feat_w": F.normalize(vl0_v1, dim=-1),
                }

        # Source-only fast exit (runs on_paired_update with z_prev==z_prev to check lr=0 identity)
        if cfg.method == "source_only" or self.optimizer is None or cfg.lr == 0.0:
            canon_new = z_prev
            if on_paired_update is not None:
                try:
                    res_hook = on_paired_update(z_prev, z_prev, sem_state["alpha_simplex"], z0_v1)
                except TypeError:
                    res_hook = on_paired_update(z_prev, z_prev, sem_state["alpha_simplex"])
                if isinstance(res_hook, tuple):
                    fwd_fn, inv_fn = res_hook
                    if fwd_fn is not None and cfg.sync_queue_with_pgdu:
                        self.queue.apply_rotation(fwd_fn, from_canonical=True)
                    if inv_fn is not None:
                        canon_new = inv_fn(z_prev)
                elif res_hook is not None and cfg.sync_queue_with_pgdu:
                    self.queue.apply_rotation(res_hook, from_canonical=False)
            self.queue.enqueue(
                z_prev, sem_state["vl_feat_w"], sem_state["slot_probs"], sem_state["slot_stab"], self.step, reid_canon=canon_new
            )
            self.stats["steps"] += 1
            return {
                "z0": z0_v1,
                "z_prev": z_prev,
                "z_curr": z_prev.clone(),
                "alpha_simplex": sem_state["alpha_simplex"],
                "loss_val": 0.0,
            }

        # Non-i.i.d. burst check & stream-coherence adaptive anchor on frozen phi_0
        self._update_adaptive_anchor(z0_v1)
        with torch.no_grad():
            sim0 = z0_v1 @ z0_v1.t()
            if B > 1:
                off_diag = sim0[~torch.eye(B, dtype=torch.bool, device=self.device)]
                batch_burst_cos = float(off_diag.mean().item())
                batch_burst_std = float(off_diag.std().item())
            else:
                batch_burst_cos = 1.0
                batch_burst_std = 0.0

            if not cfg.enable_burst_guard:
                is_burst = False
            elif cfg.use_full_ugssa and cfg.adaptive_thresholds:
                if self._base_cos_mean is None:
                    self._base_cos_mean = batch_burst_cos
                    self._base_cos_std = max(batch_burst_std, 0.04)
                burst_thresh = max(self._base_cos_mean + 2.5 * self._base_cos_std, self._base_cos_mean + 0.14)
                is_burst = batch_burst_cos > burst_thresh
                if not is_burst:
                    self._base_cos_mean = 0.95 * self._base_cos_mean + 0.05 * batch_burst_cos
                    self._base_cos_std = 0.95 * self._base_cos_std + 0.05 * max(batch_burst_std, 0.04)
            else:
                is_burst = batch_burst_cos > cfg.burst_cos_thresh

            if is_burst:
                self.stats["burst_skips"] += 1

        # 2) Forward current model with gradients on View 1 & View 2
        self.optimizer.zero_grad(set_to_none=True)
        r1, _, _ = self.model.forward_normalized(x1_norm)
        z1 = F.normalize(r1, dim=-1)  # [B, 1280]
        if cfg.use_full_ugssa:
            with torch.no_grad():
                z2_target = self._forward_ema_normalized(x2_norm)
            z1_pool = z1.detach()  # aligned phi_t space matching the PG-DU queue
        else:
            r2, _, _ = self.model.forward_normalized(x2_norm)
            z2_target = F.normalize(r2, dim=-1)
            z1_pool = z1.detach()

        # Build combined candidate pool (detached current batch + image-free queue)
        q_reid, q_vl, q_probs, q_stab, q_steps = self.queue.get_active()
        pool_reid = torch.cat([z1_pool, q_reid], dim=0)  # [M, 1280]
        pool_vl = torch.cat([sem_state["vl_feat_w"], q_vl], dim=0)
        pool_probs = torch.cat([sem_state["slot_probs"], q_probs], dim=0)
        pool_stab = torch.cat([sem_state["slot_stab"], q_stab], dim=0)
        batch_steps = torch.full((B,), self.step, dtype=torch.long, device=self.device)
        pool_steps = torch.cat([batch_steps, q_steps], dim=0)
        M = pool_reid.shape[0]

        # Cosine similarity matrix [B, M] (with gradient through z1)
        sim_mat = z1 @ pool_reid.t()  # [B, M]
        self_mask = torch.zeros((B, M), dtype=torch.bool, device=self.device)
        self_mask[torch.arange(B, device=self.device), torch.arange(B, device=self.device)] = True

        # Distribution stats of current pool similarity (for adaptive thresholds)
        with torch.no_grad():
            sim_det = sim_mat.detach().masked_fill(self_mask, -1e9)
            valid_off = sim_mat.detach()[~self_mask]
            mu_pool = float(valid_off.mean().item()) if valid_off.numel() > 0 else 0.25
            std_pool = float(valid_off.std().item()) if valid_off.numel() > 1 else 0.15

            if is_burst and q_reid.shape[0] >= cfg.top_k_cand:
                sim_det[:, :B] = -1e9
            k_eff = min(cfg.top_k_cand, M - 1)
            if k_eff >= 4:
                cand_sim, cand_idx = torch.topk(sim_det, k=k_eff, dim=1)  # [B, k_eff]
            else:
                cand_sim, cand_idx = None, None

        loss_pos = torch.zeros((), dtype=torch.float32, device=self.device)
        loss_hard = torch.zeros((), dtype=torch.float32, device=self.device)
        loss_distill = torch.zeros((), dtype=torch.float32, device=self.device)

        if not cfg.use_full_ugssa:
            # --- Basic InfoNCE Fallback Path (without EMA / reciprocal distillation) ---
            logits_view_pos = (z1 * z2_target).sum(dim=-1, keepdim=True) / cfg.temp_nce
            logits_view_neg = sim_mat.masked_fill(self_mask, -1e4) / cfg.temp_nce
            logits_view = torch.cat([logits_view_pos, logits_view_neg], dim=1)
            loss_view = F.cross_entropy(logits_view, torch.zeros(B, dtype=torch.long, device=self.device))

            if cand_idx is not None:
                if cfg.method == "pure_visual_tta" or self.referee is None:
                    pos_mask = cand_sim > cfg.vis_pos_thresh
                    if is_burst:
                        cand_step_diff = self.step - pool_steps[cand_idx]
                        pos_mask = pos_mask & (cand_step_diff >= cfg.cross_step_gap)
                    hard_mask = torch.zeros_like(pos_mask)
                else:
                    sem_out = self.referee.compute_candidate_conflict(
                        q_probs=sem_state["slot_probs"],
                        q_stab=sem_state["slot_stab"],
                        q_vl_w=sem_state["vl_feat_w"],
                        k_probs=pool_probs,
                        k_stab=pool_stab,
                        k_vl_w=pool_vl,
                        cand_idx=cand_idx,
                        mode=cfg.sem_mode,
                    )
                    sem_dist = sem_out["sem_dist"]
                    joint_rel = sem_out["joint_rel"]
                    valid_vis = cand_sim > cfg.vis_hard_thresh
                    if valid_vis.sum() >= 16:
                        valid_scores = sem_dist[valid_vis]
                        q_low = torch.quantile(valid_scores, cfg.pos_sem_quantile)
                        q_high = torch.quantile(valid_scores, cfg.hard_neg_quantile)
                    else:
                        q_low = torch.quantile(sem_dist.reshape(-1), cfg.pos_sem_quantile)
                        q_high = torch.quantile(sem_dist.reshape(-1), cfg.hard_neg_quantile)

                    rel_ok = joint_rel >= cfg.min_joint_rel
                    pos_mask = (cand_sim > cfg.vis_pos_thresh) & (sem_dist <= q_low) & rel_ok
                    if is_burst:
                        cand_step_diff = self.step - pool_steps[cand_idx]
                        pos_mask = pos_mask & (cand_step_diff >= cfg.cross_step_gap)
                    hard_mask = (cand_sim > cfg.vis_hard_thresh) & (sem_dist >= q_high) & rel_ok

                if cfg.max_pos_per_row > 0:
                    pos_rank = torch.cumsum(pos_mask.long(), dim=1)
                    pos_mask = pos_mask & (pos_rank <= cfg.max_pos_per_row)

                n_pos = int(pos_mask.sum().item())
                n_hard = int(hard_mask.sum().item())
                self.stats["total_pos_pairs"] += n_pos
                self.stats["total_hard_neg_pairs"] += n_hard

                if n_pos > 0:
                    log_prob_pool = F.log_softmax(logits_view_neg, dim=1)
                    cand_logp = torch.gather(log_prob_pool, 1, cand_idx)
                    pos_f = pos_mask.float()
                    row_has_pos = pos_f.sum(dim=1) > 0
                    per_row = -(cand_logp * pos_f).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)
                    loss_pos = per_row[row_has_pos].mean()

                if n_hard > 0:
                    cand_sim_grad = torch.gather(sim_mat, 1, cand_idx)
                    violation = F.relu(cand_sim_grad - cfg.hard_neg_margin)
                    loss_hard = (violation * violation * hard_mask.float()).sum() / float(n_hard)
        else:
            # --- Canonical UG-SSA Path: False-Negative-Free Abstention InfoNCE + 2nd-Order Reciprocal Semantic Distillation ---
            use_sem = (cfg.method != "pure_visual_tta") and (self.referee is not None)
            pos_thr_eff = (mu_pool + 1.5 * std_pool) if cfg.adaptive_thresholds else cfg.vis_pos_thresh
            hard_vis_eff = (mu_pool + 0.9 * std_pool) if cfg.adaptive_thresholds else cfg.vis_hard_thresh
            margin_eff = (mu_pool + 0.35 * std_pool) if cfg.adaptive_thresholds else cfg.hard_neg_margin

            pos_mask = None
            hard_mask = None
            teacher_scores = None

            if cand_idx is not None:
                with torch.no_grad():
                    # 2nd-order k-reciprocal neighborhood graph inside Q=2048 pool (~0.3 ms on RTX 3090)
                    P_sim = pool_reid @ pool_reid.t()  # [M, M]
                    P_sim.fill_diagonal_(-1e9)
                    kg = min(cfg.k_graph, M - 1)
                    top_pv, top_pi = torch.topk(P_sim, k=kg, dim=1)  # [M, kg]
                    W_graph = torch.zeros((M, M), dtype=torch.float32, device=self.device)
                    W_graph.scatter_(1, top_pi, F.softmax(top_pv / 0.10, dim=1))
                    W_norm = F.normalize(W_graph, dim=-1)
                    S_recip = W_norm[:B] @ W_norm.t()  # [B, M] in [0, 1]
                    cand_recip = torch.gather(S_recip, 1, cand_idx)  # [B, k_eff]
                    # Mutual Nearest Neighbor indicator: i in top-kg(j) AND j in top-k_eff(i)
                    row_ids = torch.arange(B, device=self.device).unsqueeze(1).expand_as(cand_idx)
                    is_mnn = W_graph[cand_idx, row_ids] > 0  # [B, k_eff]

                    if use_sem:
                        sem_out = self.referee.compute_candidate_conflict(
                            q_probs=sem_state["slot_probs"],
                            q_stab=sem_state["slot_stab"],
                            q_vl_w=sem_state["vl_feat_w"],
                            k_probs=pool_probs,
                            k_stab=pool_stab,
                            k_vl_w=pool_vl,
                            cand_idx=cand_idx,
                            mode=cfg.sem_mode,
                        )
                        sem_dist = sem_out["sem_dist"]      # [B, k_eff] z-scored
                        joint_rel = sem_out["joint_rel"]    # [B, k_eff] in [0, 1]

                        valid_vis = cand_sim > hard_vis_eff
                        if valid_vis.sum() >= 16:
                            vs = sem_dist[valid_vis]
                            q_low = torch.quantile(vs, cfg.pos_sem_quantile)
                            q_high = torch.quantile(vs, cfg.hard_neg_quantile)
                        else:
                            q_low = torch.quantile(sem_dist.reshape(-1), cfg.pos_sem_quantile)
                            q_high = torch.quantile(sem_dist.reshape(-1), cfg.hard_neg_quantile)

                        rel_ok = joint_rel >= cfg.min_joint_rel
                        pos_mask = (cand_sim > pos_thr_eff) & (sem_dist <= q_low) & rel_ok
                        if cfg.require_mnn_pos:
                            pos_mask = pos_mask & is_mnn
                        if is_burst:
                            pos_mask = pos_mask & ((self.step - pool_steps[cand_idx]) >= cfg.cross_step_gap)

                        # High-conflict negative look-alike candidates
                        hard_mask = (cand_sim > hard_vis_eff) & (sem_dist >= q_high) & (joint_rel >= max(cfg.min_joint_rel, 0.42))

                        # Semantic-refined 2nd-order teacher score on Top-K visual candidates
                        sem_pen = joint_rel * sem_dist.clamp(-2.0, 2.0)
                        teacher_scores = cand_sim + cfg.alpha_recip * cand_recip - cfg.eta_sem * sem_pen
                    else:
                        pos_mask = cand_sim > pos_thr_eff
                        if cfg.require_mnn_pos:
                            pos_mask = pos_mask & is_mnn
                        if is_burst:
                            pos_mask = pos_mask & ((self.step - pool_steps[cand_idx]) >= cfg.cross_step_gap)
                        hard_mask = torch.zeros_like(pos_mask)
                        teacher_scores = cand_sim + cfg.alpha_recip * cand_recip

                    if cfg.max_pos_per_row > 0:
                        pos_rank = torch.cumsum(pos_mask.long(), dim=1)
                        pos_mask = pos_mask & (pos_rank <= cfg.max_pos_per_row)

            # Abstention safe-negative mask: exclude self and unverified Top-K neighbors from denominator,
            # while retaining high-conflict negative candidates (`hard_mask`).
            neg_mask_exclude = self_mask.clone()
            if cfg.use_abstention_nce and cand_idx is not None:
                abstain_cand = ~hard_mask  # mask out positives and ambiguous Top-K neighbors; retain hard negatives
                neg_mask_exclude.scatter_(1, cand_idx, abstain_cand)

            neg_logits_safe = sim_mat.masked_fill(neg_mask_exclude, -1e4) / cfg.temp_nce  # [B, M]
            log_denom_safe = torch.logsumexp(neg_logits_safe, dim=1, keepdim=True)  # [B, 1]

            # Loss 1: False-Negative-Free Two-View Consistency
            view_pos_logit = (z1 * z2_target).sum(dim=-1, keepdim=True) / cfg.temp_nce  # [B, 1]
            loss_view = -(view_pos_logit - torch.logaddexp(view_pos_logit, log_denom_safe)).mean()

            # Loss 2, 3, 4: Verified MNN Positives + Reciprocal Semantic Distillation + Adaptive Hard-Neg Margin
            if cand_idx is not None:
                n_pos = int(pos_mask.sum().item())
                n_hard = int(hard_mask.sum().item())
                self.stats["total_pos_pairs"] += n_pos
                self.stats["total_hard_neg_pairs"] += n_hard

                cand_sim_grad = torch.gather(sim_mat, 1, cand_idx)  # [B, k_eff] with grad

                if n_pos > 0:
                    pos_logits = cand_sim_grad / cfg.temp_nce
                    log_p_pos = pos_logits - torch.logaddexp(pos_logits, log_denom_safe)
                    pos_f = pos_mask.float()
                    row_has_pos = pos_f.sum(dim=1) > 0
                    per_row = -(log_p_pos * pos_f).sum(dim=1) / pos_f.sum(dim=1).clamp_min(1.0)
                    loss_pos = per_row[row_has_pos].mean()

                if cfg.use_recip_distill and teacher_scores is not None:
                    # Only distill rows that have a high-similarity neighbor (skips isolated pid=-1 detections)
                    conf_rows = cand_sim[:, 0] > (mu_pool + 1.8 * std_pool)
                    if conf_rows.any():
                        q_prob = F.softmax(teacher_scores[conf_rows] / cfg.temp_distill_t, dim=1)
                        log_q = torch.log(q_prob.clamp_min(1e-8))
                        log_p = F.log_softmax(cand_sim_grad[conf_rows] / cfg.temp_distill_s, dim=1)
                        loss_distill = (q_prob * (log_q - log_p)).sum(dim=1).mean()

                if n_hard > 0:
                    violation = F.relu(cand_sim_grad - margin_eff)
                    loss_hard = (violation * violation * hard_mask.float()).sum() / float(n_hard)

        # Loss 5 & 6: Parameter L2-SP anchor + balanced frozen feature anchor (stream-coherence adaptive when enabled)
        loss_l2sp = self.model.l2_sp_loss()
        loss_feat_anchor = (1.0 - (z1 * z0_v1).sum(dim=-1)).mean()

        w_sp_eff = self._eff_l2sp if cfg.use_adaptive_anchor else cfg.w_l2sp
        w_anc_eff = self._eff_anc if cfg.use_adaptive_anchor else cfg.w_feat_anchor
        total_loss = (
            cfg.w_view * loss_view
            + cfg.w_pos * loss_pos
            + cfg.w_distill * loss_distill
            + cfg.w_hard_neg * loss_hard
            + w_sp_eff * loss_l2sp
            + w_anc_eff * loss_feat_anchor
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=cfg.grad_clip)
        self.optimizer.step()
        if cfg.use_full_ugssa:
            self._update_ema_params()

        # 3) Paired post-step observation z_curr under phi_t (before discarding batch images)
        with torch.no_grad():
            r_curr, _, _ = self.model.forward_normalized(x1_norm)
            z_curr = F.normalize(r_curr, dim=-1)

            # Sync historical queue items before enqueuing z_curr.
            # Supports both 3-arg chained hooks and 4-arg (z_prev, z_curr, alpha, z0) one-hop hooks.
            canon_new = z_curr
            if on_paired_update is not None:
                try:
                    res_hook = on_paired_update(z_prev, z_curr, sem_state["alpha_simplex"], z0_v1)
                except TypeError:
                    res_hook = on_paired_update(z_prev, z_curr, sem_state["alpha_simplex"])
                if isinstance(res_hook, tuple):
                    fwd_fn, inv_fn = res_hook
                    if fwd_fn is not None and cfg.sync_queue_with_pgdu:
                        self.queue.apply_rotation(fwd_fn, from_canonical=True)
                    if inv_fn is not None:
                        canon_new = inv_fn(z_curr)
                elif res_hook is not None and cfg.sync_queue_with_pgdu:
                    self.queue.apply_rotation(res_hook, from_canonical=False)

            # Enqueue updated features into image-free queue
            self.queue.enqueue(
                z_curr, sem_state["vl_feat_w"], sem_state["slot_probs"], sem_state["slot_stab"], self.step, reid_canon=canon_new
            )

            self.stats["steps"] += 1
            self.stats["loss_sum"] += float(total_loss.item())
            if self.step % 25 == 0 and self.queue.size >= 128:
                act_r = self.queue.get_active()[0]
                er = compute_effective_rank(act_r)
                self.stats["erank_history"].append({"step": self.step, "erank": round(er, 2)})

        return {
            "z0": z0_v1,
            "z_prev": z_prev,
            "z_curr": z_curr,
            "alpha_simplex": sem_state["alpha_simplex"],
            "loss_val": float(total_loss.item()),
        }
