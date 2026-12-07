"""Faithful, line-for-line competitor TTA implementations on the exact same CLIP-ReID ViT-B/16 backbone:

1. PRAISE (arXiv:2610.27944, 2026-10) — ported directly from `official PRAISE repo (github.com/rB080/praise) TTA/attr_clipreid_ortho.py`:
   - Exact 5 atomic attribute groups (`gender`, `hair`, `ubcc`, `lbcc`, `accessories`) + neutral `"A photo of a person."`
   - Confidence-weighted thin-QR orthogonal ACS subspace (`acs_kmax=10`, `acs_alpha=0.4`, `acs_conf_thresh=0.1`)
   - Top-5 softmax entropy minimization (`id_temp=0.6`, `topk=5`, Adam `lr=5e-4` on LayerNorm affine)
   - Supports BOTH:
       (a) `run_praise_offline_episodic`: Official paper setting (frozen offline full gallery G, episodic reset per query batch)
       (b) `PRAISEStreamingEngine`: Continuous streaming adaptation on incoming gallery stream against Q=2048 memory

2. TEMP* (IJCNN 2024, arXiv:2403.14114) — ported directly from `official TEMP repo (github.com/kzkadc/reid-tta) tools/TEMP/main.py`
   & `openunreid/models/losses/entropy.py`:
   - Top-50 cosine similarity softmax entropy (`k=50`, `metric='cos'`) + L2-SP parameter anchoring (`lam_fgt=1e-4`)
   - Norm affine updates (`LayerNorm` on ViT, Adam `lr=3.5e-4`, `eval()` BNNeck)
   - Supports BOTH:
       (a) `run_temp_offline_queryside`: Official paper setting (frozen full gallery G, Evaluate-then-Adapt on query stream)
       (b) `TEMPStreamingEngine`: Online streaming adaptation on incoming gallery stream against Q=2048 memory

3. S2P-Stream (WACV 2024) — `S2PStreamingEngine`:
   - Source-free relational similarity preservation (1/B) || Z_t Z_t^T - Z_0 Z_0^T ||_F^2 + online neighbor InfoNCE on LoRA-Last6.

4. CoTTA-Stream (CVPR 2022) — `CoTTAStreamingEngine`:
   - EMA teacher + 4-view augmentation averaging + symmetric consistency + stochastic weight restoration (p_rst=0.01) on LayerNorm affine.

5. SAR-Stream (ICLR 2023) — `SARStreamingEngine`:
   - Reliable Top-50 entropy filtering (E < 0.4 ln 50) + 2-step sharpness-aware minimization (rho=0.05) + collapse recovery reset.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from core.tta_adapters import AdaptableCLIPReID
from core.ug_ssa import gpu_reid_weak_aug


# Exact official PRAISE atomic prompts from the official PRAISE implementation (attr_clipreid_ortho.py)
PRAISE_PROMPTS = {
    "gender": ["man", "woman"],
    "hair": ["short hair", "long hair", "bald head"],
    "ubcc": [
        "black top", "blue top", "brown top", "green top", "gray top",
        "orange top", "pink top", "purple top", "red top", "white top", "yellow top",
    ],
    "lbcc": [
        "black pants", "blue pants", "brown pants", "green pants", "gray pants",
        "orange pants", "pink pants", "purple pants", "red pants", "white pants", "yellow pants",
    ],
    "accessories": ["a backpack", "a bag", "glasses", "a hat"],
}

PRAISE_TEMPLATES = {
    "gender": "A photo of a {}.",
    "hair": "A photo of a person with {}.",
    "ubcc": "A photo of a person wearing {}.",
    "lbcc": "A photo of a person wearing {}.",
    "accessories": "A photo of a person with {}.",
}


class PRAISEAttributeBank:
    """Precomputed official PRAISE atomic attribute embeddings & neutral-subtracted directions."""

    def __init__(self, encode_texts_fn, device: str = "cuda"):
        self.device = device
        self.groups = ["gender", "hair", "ubcc", "lbcc", "accessories"]
        self.neutral_feat = F.normalize(encode_texts_fn(["A photo of a person."]).float().to(device), dim=-1).squeeze(0)
        self.prompt_feats: Dict[str, torch.Tensor] = {}
        self.attr_dirs: Dict[str, torch.Tensor] = {}

        for g in self.groups:
            prompts = [PRAISE_TEMPLATES[g].format(p) for p in PRAISE_PROMPTS[g]]
            if g == "accessories":
                prompts.append("A photo of a person without any accessories.")
            tf = F.normalize(encode_texts_fn(prompts).float().to(device), dim=-1)
            dirs = F.normalize(tf - self.neutral_feat.unsqueeze(0), dim=-1)
            self.prompt_feats[g] = tf
            self.attr_dirs[g] = dirs

    @torch.no_grad()
    def predict_attrs(self, vl_norm: torch.Tensor, conf_thresh: float = 0.1, kmax: int = 10):
        B = vl_norm.shape[0]
        selected: List[List[Tuple[str, int, float]]] = [[] for _ in range(B)]
        for g in self.groups:
            tf = self.prompt_feats[g]
            logits = vl_norm @ tf.t()
            probs = F.softmax(logits, dim=1)
            conf, idx = probs.max(dim=1)
            conf_cpu = conf.tolist()
            idx_cpu = idx.tolist()
            for b in range(B):
                if conf_cpu[b] >= conf_thresh:
                    selected[b].append((g, idx_cpu[b], conf_cpu[b]))
        for b in range(B):
            selected[b] = sorted(selected[b], key=lambda t: t[2], reverse=True)[:kmax]
        return selected

    def acs_similarity(
        self,
        x_vl_norm: torch.Tensor,   # [B, 512] with grad
        G_vl_norm: torch.Tensor,   # [Ng, 512] detached
        selected,
        acs_alpha: float = 0.4,
    ) -> torch.Tensor:
        """Exact weighted thin-QR ACS similarity from praise/TTA/attr_clipreid_ortho.py."""
        B = x_vl_norm.shape[0]
        Ng = G_vl_norm.shape[0]
        S_raw_all = x_vl_norm @ G_vl_norm.t()  # [B, Ng]
        out_rows = []
        for b in range(B):
            items = selected[b]
            if not items:
                out_rows.append(S_raw_all[b])
                continue
            dirs = [self.attr_dirs[g][idx] for (g, idx, _) in items]
            w = torch.tensor([c for (_, _, c) in items], dtype=torch.float32, device=x_vl_norm.device)
            w = w / (w.sum() + 1e-8)
            U = torch.stack(dirs, dim=1) * torch.sqrt(w).unsqueeze(0)  # [512, k]
            Q, _ = torch.linalg.qr(U, mode="reduced")  # [512, k]
            cq = F.normalize(x_vl_norm[b : b + 1] @ Q, dim=-1)  # [1, k]
            cG = F.normalize(G_vl_norm @ Q, dim=-1)             # [Ng, k]
            S_sub = (cq @ cG.t()).squeeze(0)
            out_rows.append((1.0 - acs_alpha) * S_raw_all[b] + acs_alpha * S_sub)
        return torch.stack(out_rows, dim=0)


class _SimpleFIFOQueue:
    """Simple FIFO feature memory (Q=2048) used when running PRAISE / TEMP / TENT in causal streaming mode."""

    def __init__(self, capacity: int, reid_dim: int = 1280, vl_dim: int = 512, device: str = "cuda"):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.reid = torch.zeros((capacity, reid_dim), dtype=torch.float32, device=device)
        self.vl = torch.zeros((capacity, vl_dim), dtype=torch.float32, device=device)
        self.device = device

    @torch.no_grad()
    def enqueue(self, r: torch.Tensor, v: torch.Tensor):
        B = r.shape[0]
        idx = (torch.arange(B, device=self.device) + self.ptr) % self.capacity
        self.reid[idx] = F.normalize(r.detach().float(), dim=-1)
        self.vl[idx] = F.normalize(v.detach().float(), dim=-1)
        self.ptr = (self.ptr + B) % self.capacity
        self.size = min(self.capacity, self.size + B)

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.reid[: self.size], self.vl[: self.size]


class PRAISEStreamingEngine:
    """Online streaming adaptation of official PRAISE (attr_clipreid_ortho.py, episodic=False).

    Uses incoming gallery batches against the Q=2048 historical VL feature queue as G, minimizing
    exact PRAISE Top-5 ACS entropy on LayerNorm affine parameters (Adam, lr=5e-4).
    """

    def __init__(
        self,
        model: AdaptableCLIPReID,
        praise_bank: PRAISEAttributeBank,
        lr: float = 5e-4,
        topk: int = 5,
        id_temp: float = 0.6,
        acs_alpha: float = 0.4,
        acs_kmax: int = 10,
        queue_size: int = 2048,
        device: str = "cuda",
    ):
        self.model = model
        self.bank = praise_bank
        self.topk = int(topk)
        self.id_temp = float(id_temp)
        self.acs_alpha = float(acs_alpha)
        self.acs_kmax = int(acs_kmax)
        self.device = device
        self.trainable = model.configure("ln_only")
        self.opt = torch.optim.Adam(self.trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.queue = _SimpleFIFOQueue(capacity=queue_size, device=device)
        self.step = 0

    def adapt_step(self, imgs_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (z_prev_reid, z_curr_reid) both L2-normalized [B, 1280]."""
        self.step += 1
        x = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r_prev, vl_prev, _ = self.model.forward_normalized(x)
            z_prev = F.normalize(r_prev, dim=-1)

        # Need at least topk+1 reference vectors to compute Top-k entropy
        q_reid, q_vl = self.queue.get()
        if q_vl.shape[0] < self.topk + 2:
            self.queue.enqueue(z_prev, vl_prev)
            return z_prev, z_prev.clone()

        self.opt.zero_grad(set_to_none=True)
        _, vl_cur, _ = self.model.forward_normalized(x)
        vl_norm = F.normalize(vl_cur, dim=-1)
        selected = self.bank.predict_attrs(vl_norm.detach(), conf_thresh=0.1, kmax=self.acs_kmax)
        S = self.bank.acs_similarity(vl_norm, q_vl, selected, acs_alpha=self.acs_alpha)
        p = F.softmax(S / self.id_temp, dim=1)
        vals, _ = torch.topk(p, k=min(self.topk, p.shape[1]), dim=1)
        vals = vals / (vals.sum(dim=1, keepdim=True) + 1e-12)
        loss = -(vals * torch.log(vals.clamp_min(1e-12))).sum(dim=-1).mean()
        loss.backward()
        self.opt.step()

        with torch.no_grad():
            r_curr, vl_after, _ = self.model.forward_normalized(x)
            z_curr = F.normalize(r_curr, dim=-1)
            self.queue.enqueue(z_curr, vl_after)
        return z_prev, z_curr


class TEMPStreamingEngine:
    """Online streaming adaptation of official TEMP* (IJCNN 2024: Top-50 cosine entropy + L2-SP).

    Ported faithfully from the official `reid-tta` TEMP implementation (`tools/TEMP/main.py` & `losses/entropy.py`)
    to CLIP-ReID ViT-B/16 (LN affine + Adam lr=3.5e-4 + L2-SP lam_fgt=1e-4, frozen BNNeck).
    """

    def __init__(
        self,
        model: AdaptableCLIPReID,
        lr: float = 3.5e-4,
        k: int = 50,
        lam_fgt: float = 1e-4,
        use_l2sp: bool = True,
        queue_size: int = 2048,
        device: str = "cuda",
    ):
        self.model = model
        self.k = int(k)
        self.lam_fgt = float(lam_fgt) if use_l2sp else 0.0
        self.device = device
        self.trainable = model.configure("ln_only")
        self.opt = torch.optim.Adam(self.trainable, lr=lr, weight_decay=0.0)
        self.queue = _SimpleFIFOQueue(capacity=queue_size, device=device)
        self.step = 0

    def adapt_step(self, imgs_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.step += 1
        x = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r_prev, vl_prev, _ = self.model.forward_normalized(x)
            z_prev = F.normalize(r_prev, dim=-1)

        q_reid, _ = self.queue.get()
        if q_reid.shape[0] < self.k + 2:
            self.queue.enqueue(z_prev, vl_prev)
            return z_prev, z_prev.clone()

        self.opt.zero_grad(set_to_none=True)
        r_cur, _, _ = self.model.forward_normalized(x)
        z_cur = F.normalize(r_cur, dim=-1)
        # Exact TEMP loss: top-k cosine similarities -> softmax -> entropy + lam_fgt * L2-SP
        cos_sim = z_cur @ q_reid.t()  # [B, Q]
        topk_cos = torch.topk(cos_sim, k=min(self.k, cos_sim.shape[1]), dim=1, largest=True).values
        prob = F.softmax(topk_cos, dim=1)
        loss = -(prob * F.log_softmax(topk_cos, dim=1)).sum(dim=1).mean()
        if self.lam_fgt > 0.0:
            loss = loss + self.lam_fgt * self.model.l2_sp_loss()
        loss.backward()
        self.opt.step()

        with torch.no_grad():
            r_after, vl_after, _ = self.model.forward_normalized(x)
            z_curr = F.normalize(r_after, dim=-1)
            self.queue.enqueue(z_curr, vl_after)
        return z_prev, z_curr


def run_praise_offline_episodic(
    model: AdaptableCLIPReID,
    praise_bank: PRAISEAttributeBank,
    q_u8: torch.Tensor,
    g_u8: torch.Tensor,
    batch_size: int = 64,
    lr: float = 5e-4,
    topk: int = 5,
    id_temp: float = 0.6,
    acs_alpha: float = 0.4,
    acs_kmax: int = 10,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Exact official PRAISE Episodic Offline Query-Side TTA (Table 3 cross-reference).

    Precomputes and freezes the full offline gallery G, adapting per query batch with episodic reset.
    Returns both:
      - `sim_vl_acs`: official PRAISE hybrid ACS similarity on 512-D VL head (as in attr_clipreid_ortho.py)
      - `sim_reid_1280`: 1280-D full CLIP-ReID cosine similarity after PRAISE LN update
    """
    # 1) Precompute frozen full offline gallery features under phi_0
    model.configure("frozen")
    g_reid_list, g_vl_list = [], []
    with torch.no_grad():
        for s in range(0, g_u8.shape[0], 256):
            x = model.normalize_u8(g_u8[s : s + 256])
            r, vl, _ = model.forward_normalized(x)
            g_reid_list.append(F.normalize(r, dim=-1))
            g_vl_list.append(F.normalize(vl, dim=-1))
    G_reid = torch.cat(g_reid_list, dim=0)  # [Ng, 1280] on GPU
    G_vl = torch.cat(g_vl_list, dim=0)      # [Ng, 512] on GPU

    # Snapshot clean LN-adaptable state for episodic reset
    trainable = model.configure("ln_only")
    init_ln = {n: p.detach().clone() for n, p in model.visual.named_parameters() if p.requires_grad}

    Nq, Ng = q_u8.shape[0], g_u8.shape[0]
    sim_reid = torch.empty((Nq, Ng), dtype=torch.float16)
    sim_acs = torch.empty((Nq, Ng), dtype=torch.float16)

    for s in range(0, Nq, batch_size):
        e = min(Nq, s + batch_size)
        # Episodic reset before each query batch (PRAISE default)
        with torch.no_grad():
            for n, p in model.visual.named_parameters():
                if n in init_ln:
                    p.data.copy_(init_ln[n])
        opt = torch.optim.Adam(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

        x = model.normalize_u8(q_u8[s:e])
        _, vl_cur, _ = model.forward_normalized(x)
        vl_norm = F.normalize(vl_cur, dim=-1)
        selected = praise_bank.predict_attrs(vl_norm.detach(), conf_thresh=0.1, kmax=acs_kmax)
        S_acs = praise_bank.acs_similarity(vl_norm, G_vl, selected, acs_alpha=acs_alpha)
        p = F.softmax(S_acs / id_temp, dim=1)
        vals, _ = torch.topk(p, k=min(topk, Ng), dim=1)
        vals = vals / (vals.sum(dim=1, keepdim=True) + 1e-12)
        loss = -(vals * torch.log(vals.clamp_min(1e-12))).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            r_post, vl_post, _ = model.forward_normalized(x)
            r_post = F.normalize(r_post, dim=-1)
            vl_post = F.normalize(vl_post, dim=-1)
            sel_post = praise_bank.predict_attrs(vl_post, conf_thresh=0.1, kmax=acs_kmax)
            S_acs_post = praise_bank.acs_similarity(vl_post, G_vl, sel_post, acs_alpha=acs_alpha)
            sim_reid[s:e] = (r_post @ G_reid.t()).to(torch.float16).cpu()
            sim_acs[s:e] = S_acs_post.to(torch.float16).cpu()

    return {"sim_reid_1280": sim_reid, "sim_vl_acs": sim_acs}


def run_temp_offline_queryside(
    model: AdaptableCLIPReID,
    q_u8: torch.Tensor,
    g_u8: torch.Tensor,
    batch_size: int = 32,
    lr: float = 3.5e-4,
    k: int = 50,
    lam_fgt: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
) -> torch.Tensor:
    """Exact official TEMP* Offline Query-Side Evaluate-then-Adapt (freezes full Gallery G, adapts on Queries)."""
    model.configure("frozen")
    g_reid_list = []
    with torch.no_grad():
        for s in range(0, g_u8.shape[0], 256):
            x = model.normalize_u8(g_u8[s : s + 256])
            r, _, _ = model.forward_normalized(x)
            g_reid_list.append(F.normalize(r, dim=-1))
    G_reid = torch.cat(g_reid_list, dim=0)  # [Ng, 1280]

    # Sample up to 30,000 gallery features for entropy loss (matching TEMP config gallery_sampling=30000)
    if G_reid.shape[0] > 30000:
        gen = torch.Generator(device=device).manual_seed(seed)
        g_sub = G_reid[torch.randperm(G_reid.shape[0], device=device, generator=gen)[:30000]]
    else:
        g_sub = G_reid

    trainable = model.configure("ln_only")
    opt = torch.optim.Adam(trainable, lr=lr, weight_decay=0.0)

    Nq, Ng = q_u8.shape[0], g_u8.shape[0]
    sim_online = torch.empty((Nq, Ng), dtype=torch.float16)

    # Shuffled query stream (exact TEMP main.py line 303: shuffle=True)
    gen_cpu = torch.Generator().manual_seed(seed)
    order = torch.randperm(Nq, generator=gen_cpu)

    for s in range(0, Nq, batch_size):
        idx = order[s : s + batch_size]
        x = model.normalize_u8(q_u8[idx])
        opt.zero_grad(set_to_none=True)
        r_cur, _, _ = model.forward_normalized(x)
        z_cur = F.normalize(r_cur, dim=-1)
        # Evaluate-then-Adapt: record pre-update query similarity (matching TEMP main.py)
        with torch.no_grad():
            sim_online[idx] = (z_cur.detach() @ G_reid.t()).to(torch.float16).cpu()

        cos_sim = z_cur @ g_sub.t()
        topk_cos = torch.topk(cos_sim, k=min(k, g_sub.shape[0]), dim=1, largest=True).values
        prob = F.softmax(topk_cos, dim=1)
        loss = -(prob * F.log_softmax(topk_cos, dim=1)).sum(dim=1).mean()
        if lam_fgt > 0.0:
            loss = loss + lam_fgt * model.l2_sp_loss()
        loss.backward()
        opt.step()

    return sim_online


class S2PStreamingEngine:
    """Source-free causal streaming instantiation of S^2P (Rami et al., WACV 2024):
    - Row-summed relational similarity preservation: (1/B) || Z_t Z_t^T - Z_0 Z_0^T ||_F^2
    - Online ReID pseudo-positive InfoNCE + view consistency on Q=2048 FIFO queue (lora_last6, lr=1.0e-4)
    """

    def __init__(self, model: AdaptableCLIPReID, lr: float = 1.0e-4, lam_kd: float = 1.0, temp_nce: float = 0.08, queue_size: int = 2048, seed: int = 42, device: str = "cuda"):
        self.model = model
        self.lam_kd = float(lam_kd)
        self.temp_nce = float(temp_nce)
        self.device = device
        self.trainable = model.configure("lora_last6", lora_r=8, lora_alpha=16.0)
        self.opt = torch.optim.AdamW(self.trainable, lr=lr, weight_decay=1e-4)
        self.queue = _SimpleFIFOQueue(capacity=queue_size, reid_dim=getattr(model, "reid_dim", 1280), device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.step = 0

    def adapt_step(self, imgs_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.step += 1
        x1 = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r0, _, _ = self.model.forward_source_frozen(x1)
            z0 = F.normalize(r0, dim=-1)
            r_prev, vl_prev, _ = self.model.forward_normalized(x1)
            z_prev = F.normalize(r_prev, dim=-1)

        q_reid, _ = self.queue.get()
        if q_reid.shape[0] < 64:
            self.queue.enqueue(z_prev, vl_prev)
            return z_prev, z_prev.clone()

        x2 = (gpu_reid_weak_aug(imgs_u8.to(self.device, non_blocking=True), gen=self.gen) - self.model.mean) / self.model.std
        self.opt.zero_grad(set_to_none=True)
        r1, _, _ = self.model.forward_normalized(x1)
        z1 = F.normalize(r1, dim=-1)
        with torch.no_grad():
            r2, _, _ = self.model.forward_normalized(x2)
            z2 = F.normalize(r2, dim=-1)

        sim_q = z1 @ q_reid.t()
        logits_pos = (z1 * z2).sum(dim=-1, keepdim=True) / self.temp_nce
        logits_neg = sim_q / self.temp_nce
        loss_view = F.cross_entropy(torch.cat([logits_pos, logits_neg], dim=1), torch.zeros(z1.shape[0], dtype=torch.long, device=self.device))

        with torch.no_grad():
            mu_q = float(sim_q.mean().item())
            sd_q = float(sim_q.std().item()) + 1e-6
            top_v, top_i = torch.topk(sim_q, k=min(2, sim_q.shape[1]), dim=1)
            pos_m = top_v > (mu_q + 2.2 * sd_q)
        loss_nbr = torch.zeros((), dtype=torch.float32, device=self.device)
        if pos_m.any():
            logp = F.log_softmax(logits_neg, dim=1)
            cand_lp = torch.gather(logp, 1, top_i)
            pf = pos_m.float()
            has_p = pf.sum(dim=1) > 0
            loss_nbr = (-(cand_lp * pf).sum(dim=1) / pf.sum(dim=1).clamp_min(1.0))[has_p].mean()

        S_t = z1 @ z1.t()
        S_0 = z0 @ z0.t()
        loss_kd = ((S_t - S_0) ** 2).sum() / float(z1.shape[0])

        loss = 0.25 * loss_view + 0.5 * loss_nbr + self.lam_kd * loss_kd + 0.3 * self.model.l2_sp_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        self.opt.step()

        with torch.no_grad():
            r_after, vl_after, _ = self.model.forward_normalized(x1)
            z_curr = F.normalize(r_after, dim=-1)
            self.queue.enqueue(z_curr, vl_after)
        return z_prev, z_curr


class CoTTAStreamingEngine:
    """Open-set ReID adaptation of CoTTA (Wang et al., CVPR 2022)."""

    def __init__(self, model: AdaptableCLIPReID, lr: float = 3.5e-4, ema_m: float = 0.99, p_rst: float = 0.01, n_aug: int = 4, topk: int = 50, temp: float = 0.07, queue_size: int = 2048, seed: int = 42, device: str = "cuda"):
        self.model = model
        self.ema_m = float(ema_m)
        self.p_rst = float(p_rst)
        self.n_aug = int(n_aug)
        self.topk = int(topk)
        self.temp = float(temp)
        self.device = device
        self.trainable = model.configure("ln_only")
        self.opt = torch.optim.Adam(self.trainable, lr=lr, weight_decay=0.0)
        self.queue = _SimpleFIFOQueue(capacity=queue_size, reid_dim=getattr(model, "reid_dim", 1280), device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self._src_params = {n: p.detach().clone() for n, p in model.visual.named_parameters() if p.requires_grad}
        self._ema_params = {n: p.detach().clone() for n, p in model.visual.named_parameters() if p.requires_grad}
        self.step = 0

    @torch.no_grad()
    def _forward_ema(self, x_norm: torch.Tensor) -> torch.Tensor:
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

    @torch.no_grad()
    def _update_ema_and_stochastic_restore(self):
        for name, p in self.model.visual.named_parameters():
            if name in self._ema_params:
                self._ema_params[name].mul_(self.ema_m).add_(p.detach(), alpha=1.0 - self.ema_m)
                if self.p_rst > 0.0:
                    mask = torch.rand(p.shape, device=p.device, generator=self.gen) < self.p_rst
                    p.data.copy_(torch.where(mask, self._src_params[name], p.data))

    def adapt_step(self, imgs_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.step += 1
        x1 = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r_prev, vl_prev, _ = self.model.forward_normalized(x1)
            z_prev = F.normalize(r_prev, dim=-1)
        q_reid, _ = self.queue.get()
        if q_reid.shape[0] < self.topk + 2:
            self.queue.enqueue(z_prev, vl_prev)
            return z_prev, z_prev.clone()

        with torch.no_grad():
            z_tea_acc = self._forward_ema(x1)
            imgs_gpu = imgs_u8.to(self.device, non_blocking=True)
            for _ in range(self.n_aug - 1):
                xa = (gpu_reid_weak_aug(imgs_gpu, gen=self.gen) - self.model.mean) / self.model.std
                z_tea_acc = z_tea_acc + self._forward_ema(xa)
            z_tea = F.normalize(z_tea_acc / float(self.n_aug), dim=-1)
            sim_tea = z_tea @ q_reid.t()
            topv_t, topi_t = torch.topk(sim_tea, k=min(self.topk, sim_tea.shape[1]), dim=1)
            p_tea = F.softmax(topv_t / self.temp, dim=1)

        self.opt.zero_grad(set_to_none=True)
        r_stu, _, _ = self.model.forward_normalized(x1)
        z_stu = F.normalize(r_stu, dim=-1)
        sim_stu = z_stu @ q_reid.t()
        cand_stu = torch.gather(sim_stu, 1, topi_t) / self.temp
        log_p_stu = F.log_softmax(cand_stu, dim=1)
        p_stu = log_p_stu.exp()

        loss_sym = -0.5 * (p_tea * log_p_stu + p_stu * torch.log(p_tea.clamp_min(1e-8))).sum(dim=1).mean()
        loss_cos = (1.0 - (z_stu * z_tea).sum(dim=-1)).mean()
        (loss_sym + 0.5 * loss_cos).backward()
        torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        self.opt.step()
        self._update_ema_and_stochastic_restore()

        with torch.no_grad():
            r_after, vl_after, _ = self.model.forward_normalized(x1)
            z_curr = F.normalize(r_after, dim=-1)
            self.queue.enqueue(z_curr, vl_after)
        return z_prev, z_curr


class SARStreamingEngine:
    """Open-set ReID adaptation of SAR (Niu et al., ICLR 2023)."""

    def __init__(self, model: AdaptableCLIPReID, lr: float = 3.5e-4, rho: float = 0.05, k: int = 50, logit_scale: float = 20.0, reset_em: float = 0.2, queue_size: int = 2048, device: str = "cuda"):
        self.model = model
        self.lr = float(lr)
        self.rho = float(rho)
        self.k = int(k)
        self.logit_scale = float(logit_scale)
        self.e0 = 0.4 * math.log(self.k)
        self.reset_em = float(reset_em)
        self.device = device
        self.trainable = model.configure("ln_only")
        self._src_params = {n: p.detach().clone() for n, p in model.visual.named_parameters() if p.requires_grad}
        self.opt = torch.optim.Adam(self.trainable, lr=self.lr, weight_decay=0.0)
        self.queue = _SimpleFIFOQueue(capacity=queue_size, reid_dim=getattr(model, "reid_dim", 1280), device=device)
        self.ema_ent: Optional[float] = None
        self.resets = 0
        self.step = 0

    def _reset_to_source(self):
        with torch.no_grad():
            for n, p in self.model.visual.named_parameters():
                if n in self._src_params:
                    p.data.copy_(self._src_params[n])
        self.opt = torch.optim.Adam(self.trainable, lr=self.lr, weight_decay=0.0)
        self.ema_ent = None
        self.resets += 1

    def _reliable_entropy(self, x_norm: torch.Tensor, q_reid: torch.Tensor):
        r, _, _ = self.model.forward_normalized(x_norm)
        z = F.normalize(r, dim=-1)
        sim = (z @ q_reid.t()) * self.logit_scale
        topv = torch.topk(sim, k=min(self.k, sim.shape[1]), dim=1).values
        logp = F.log_softmax(topv, dim=1)
        ent = -(logp.exp() * logp).sum(dim=1)
        rel = ent < self.e0
        if not rel.any():
            k_rel = max(1, ent.shape[0] // 4)
            _, idx = torch.topk(ent, k=k_rel, largest=False)
            return ent[idx].mean(), float(ent[idx].mean().item())
        return ent[rel].mean(), float(ent[rel].mean().item())

    def adapt_step(self, imgs_u8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.step += 1
        x = self.model.normalize_u8(imgs_u8)
        with torch.no_grad():
            r_prev, vl_prev, _ = self.model.forward_normalized(x)
            z_prev = F.normalize(r_prev, dim=-1)
        q_reid, _ = self.queue.get()
        if q_reid.shape[0] < self.k + 2:
            self.queue.enqueue(z_prev, vl_prev)
            return z_prev, z_prev.clone()

        self.opt.zero_grad(set_to_none=True)
        loss1, _ = self._reliable_entropy(x, q_reid)
        loss1.backward()
        grad_norm = torch.sqrt(sum((p.grad.detach().float().norm() ** 2 for p in self.trainable if p.grad is not None), torch.tensor(0.0, device=self.device))).clamp_min(1e-12)
        scale = self.rho / grad_norm
        e_hats = []
        with torch.no_grad():
            for p in self.trainable:
                if p.grad is not None:
                    e_w = p.grad.detach() * scale
                    p.add_(e_w)
                    e_hats.append((p, e_w))

        self.opt.zero_grad(set_to_none=True)
        loss2, ent_val = self._reliable_entropy(x, q_reid)
        loss2.backward()
        with torch.no_grad():
            for p, e_w in e_hats:
                p.sub_(e_w)
        torch.nn.utils.clip_grad_norm_(self.trainable, 1.0)
        self.opt.step()

        self.ema_ent = ent_val if self.ema_ent is None else (0.9 * self.ema_ent + 0.1 * ent_val)
        if self.ema_ent < self.reset_em:
            self._reset_to_source()

        with torch.no_grad():
            r_after, vl_after, _ = self.model.forward_normalized(x)
            z_curr = F.normalize(r_after, dim=-1)
            self.queue.enqueue(z_curr, vl_after)
        return z_prev, z_curr
