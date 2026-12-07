"""ORPS (Module 1 of POLAR-ReID):
- Structured fine-grained pedestrian attribute slots (exclusive vs optional/multi-label)
- Minimal-contrast differential domain covariance & color-protected symmetric soft whitening
- Unified Null-Class Sigmoid-Softmax lifting for SigLIP 2 and CLIP
- Epistemic uncertainty-weighted JS distance + PRAISE-style QR orthogonal subspace affinity
- Part-level (upper/middle/lower) semantic anchoring support built-in
All linear algebra & probability ops are strictly executed in fp32 to prevent bf16 NaNs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


# Structured attribute slots: (slot_name, is_exclusive, body_region, phrases)
# body_region: 0 = upper (head/torso), 1 = middle (torso/bag), 2 = lower (pants/skirt), -1 = global
ATTRIBUTE_SLOTS: List[Tuple[str, bool, int, List[str]]] = [
    (
        "upper_color",
        True,
        0,
        [
            "a person wearing a black top",
            "a person wearing a white top",
            "a person wearing a gray top",
            "a person wearing a red top",
            "a person wearing a blue top",
            "a person wearing a green top",
            "a person wearing a yellow top",
            "a person wearing a pink or purple top",
            "a person wearing a brown or beige top",
            "a person wearing a patterned or striped top",
        ],
    ),
    (
        "upper_style",
        True,
        0,
        [
            "a person wearing a short-sleeve t-shirt",
            "a person wearing a long-sleeve shirt or sweater",
            "a person wearing a jacket or coat",
            "a person wearing a hoodie or sweatshirt",
            "a person wearing a dress or sleeveless top",
        ],
    ),
    (
        "lower_color",
        True,
        2,
        [
            "a person wearing black pants or skirt",
            "a person wearing blue jeans or blue pants",
            "a person wearing gray or white pants",
            "a person wearing brown or khaki pants",
            "a person wearing brightly colored pants or skirt",
        ],
    ),
    (
        "lower_style",
        True,
        2,
        [
            "a person wearing long pants or trousers",
            "a person wearing shorts",
            "a person wearing a skirt or dress",
        ],
    ),
    (
        "gender_build",
        True,
        -1,
        [
            "a male pedestrian",
            "a female pedestrian",
        ],
    ),
    (
        "hair_head",
        True,
        0,
        [
            "a person with short hair",
            "a person with long hair",
            "a person wearing a hat or cap",
        ],
    ),
    (
        "backpack",
        False,  # optional binary pair
        1,
        [
            "a person carrying a backpack on their back",
            "a person without any backpack",
        ],
    ),
    (
        "handbag_carry",
        False,  # optional binary pair
        1,
        [
            "a person carrying a shoulder bag or handbag",
            "a person carrying nothing in their hands",
        ],
    ),
]

COLOR_SLOT_NAMES = {"upper_color", "lower_color"}

NEUTRAL_ANCHOR_PHRASES = [
    "a blurry or occluded surveillance image of a person",
    "a low resolution surveillance photo of a pedestrian",
]

DOMAIN_STYLE_CONDITIONS = [
    "under bright harsh outdoor sunlight",
    "in dim dark shadow or night lighting",
    "captured by a greenish indoor surveillance camera",
    "captured by a warm yellowish indoor camera",
    "with severe motion blur and low resolution",
    "from a high overhead surveillance camera angle",
    "against a bright concrete or street background",
    "against a dark indoor corridor background",
]

BASE_PROBES_FOR_DOMAIN_DIFF = [
    "a photo of a pedestrian walking",
    "a surveillance image of a person standing",
    "a full-body photo of a person",
    "a person walking on a street",
]


@dataclass
class ORPSBasis:
    """Container holding fp32 semantic prototypes and whitening/projection operators."""
    slot_names: List[str]
    slot_exclusive: List[bool]
    slot_regions: List[int]
    slot_slices: List[Tuple[int, int]]
    raw_attr_embeds: torch.Tensor       # [K, D] L2-normalized fp32
    neutral_embed: torch.Tensor         # [D] L2-normalized fp32
    domain_cov_diff: torch.Tensor       # [D, D] differential domain covariance (zero-mean)
    color_basis_V: torch.Tensor         # [D, r_c] orthonormal basis of color contrasts
    raw_dom_embeds: torch.Tensor        # [M, D] raw domain texts (for naive SVD baseline)
    logit_scale: float
    logit_bias: Optional[float]         # non-None for SigLIP 2
    is_siglip: bool


def build_orps_basis(encode_texts_fn, logit_scale: float, logit_bias: Optional[float], is_siglip: bool) -> ORPSBasis:
    """Encode structured attributes, neutral anchor, and minimal-contrast domain diffs in fp32."""
    all_attr_phrases: List[str] = []
    slot_names, slot_excl, slot_regions, slot_slices = [], [], [], []
    cur = 0
    for sname, is_ex, reg, phrases in ATTRIBUTE_SLOTS:
        slot_names.append(sname)
        slot_excl.append(is_ex)
        slot_regions.append(reg)
        all_attr_phrases.extend(phrases)
        slot_slices.append((cur, cur + len(phrases)))
        cur += len(phrases)

    raw_attr = F.normalize(encode_texts_fn(all_attr_phrases).float(), dim=-1)
    neutral = F.normalize(encode_texts_fn(NEUTRAL_ANCHOR_PHRASES).float().mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    # 1) Minimal-contrast differential domain vectors (zero-mean, preserves narrow cone center)
    diff_vecs = []
    for base_p in BASE_PROBES_FOR_DOMAIN_DIFF:
        cond_phrases = [f"{base_p} {cond}" for cond in DOMAIN_STYLE_CONDITIONS]
        e = F.normalize(encode_texts_fn(cond_phrases).float(), dim=-1)  # [M, D]
        e_centered = e - e.mean(dim=0, keepdim=True)
        diff_vecs.append(e_centered)
    D_mat = torch.cat(diff_vecs, dim=0)  # [P*M, D]
    domain_cov_diff = (D_mat.t() @ D_mat) / max(1, D_mat.shape[0])

    # 2) Raw domain embeds (specifically for reproducing naive SVD v1 baseline to verify color damage)
    raw_dom = F.normalize(
        encode_texts_fn([f"a surveillance photo {cond}" for cond in DOMAIN_STYLE_CONDITIONS]).float(),
        dim=-1,
    )

    # 3) Orthonormal basis of color contrast subspace V_color (protects color discriminability)
    color_diffs = []
    for idx, sname in enumerate(slot_names):
        if sname in COLOR_SLOT_NAMES:
            s, e = slot_slices[idx]
            sub = raw_attr[s:e]  # [Kc, D]
            sub_c = sub - sub.mean(dim=0, keepdim=True)
            color_diffs.append(sub_c)
    C_mat = torch.cat(color_diffs, dim=0)  # [Nc, D]
    _, S_c, Vh_c = torch.linalg.svd(C_mat, full_matrices=False)
    keep_c = S_c > (1e-3 * S_c[0])
    color_basis_V = Vh_c[keep_c].t().contiguous()  # [D, r_c]

    return ORPSBasis(
        slot_names=slot_names,
        slot_exclusive=slot_excl,
        slot_regions=slot_regions,
        slot_slices=slot_slices,
        raw_attr_embeds=raw_attr,
        neutral_embed=neutral,
        domain_cov_diff=domain_cov_diff,
        color_basis_V=color_basis_V,
        raw_dom_embeds=raw_dom,
        logit_scale=float(logit_scale),
        logit_bias=None if logit_bias is None else float(logit_bias),
        is_siglip=is_siglip,
    )


def build_projection_operator(
    basis: ORPSBasis,
    method: str = "raw",
    strength: float = 0.0,
) -> Tuple[torch.Tensor, float]:
    """Build symmetric fp32 linear operator W (applied to BOTH image & text features) and color retention ratio.

    Supported methods:
    - 'raw': Identity W = I
    - 'naive_svd': Uncentered hard SVD projection P = I - U_r U_r^T (v1 baseline; strength = rank r)
    - 'diff_svd': Centered differential hard SVD projection P = I - U_r U_r^T (strength = rank r)
    - 'orps_soft': Color-protected symmetric soft whitening W = (I + lambda * Sigma_tilde)^(-1/2) (default)
    """
    D = basis.raw_attr_embeds.shape[1]
    eye = torch.eye(D, dtype=torch.float32, device=basis.raw_attr_embeds.device)

    if method == "raw" or strength <= 0:
        W = eye
    elif method == "naive_svd":
        r = int(round(strength))
        _, _, Vh = torch.linalg.svd(basis.raw_dom_embeds, full_matrices=False)
        U = Vh[:r].t()  # [D, r]
        W = eye - U @ U.t()
    elif method == "diff_svd":
        r = int(round(strength))
        eigvals, eigvecs = torch.linalg.eigh(basis.domain_cov_diff)
        U = eigvecs[:, -r:]  # top-r eigenvectors
        W = eye - U @ U.t()
    elif method == "orps_soft":
        V_c = basis.color_basis_V
        P_protect = eye - V_c @ V_c.t()
        sigma_tilde = P_protect @ basis.domain_cov_diff @ P_protect
        sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.t())
        eigvals, eigvecs = torch.linalg.eigh(sigma_tilde)
        eigvals = torch.clamp(eigvals, min=0.0)
        # Normalize by max eigenvalue so lambda is comparable across models (CLIP 512d vs SigLIP2 768d)
        scale = float(eigvals.max().item()) + 1e-8
        inv_sqrt = (1.0 + strength * (eigvals / scale)).rsqrt()
        W = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.t()
    else:
        raise ValueError(f"Unknown projection method: {method}")

    # Diagnostic: color minimum pairwise separation retention ratio (rho_color == 1.000)
    s0, e0 = basis.slot_slices[0]  # upper_color
    t_col = basis.raw_attr_embeds[s0:e0]
    t_col_w = t_col @ W.t()
    d_orig = torch.cdist(t_col, t_col)
    d_proj = torch.cdist(t_col_w, t_col_w)
    mask = ~torch.eye(t_col.shape[0], dtype=torch.bool, device=t_col.device)
    rho_color = float((d_proj[mask].min() / (d_orig[mask].min() + 1e-8)).item())
    return W, rho_color


@torch.no_grad()
def compute_slot_distributions(
    img_feats: torch.Tensor,
    basis: ORPSBasis,
    W: torch.Tensor,
    part_feats: Optional[torch.Tensor] = None,  # [N, 3, D] optional upper/mid/lower features
    cal_temp: Optional[float] = None,
    use_null_class: bool = True,
    renorm_text: bool = False,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute calibrated fp32 per-slot probability distributions and per-slot certainty.

    Returns:
        slot_probs: list of G tensors, each [N, K_g (+ 1 if use_null_class)]
        slot_certainty: [N, G] in [0, 1] (visibility * normalized low-entropy certainty)
        proj_img_feats: [N, D] transformed image features
    """
    dev = W.device
    vf = F.normalize(img_feats.float().to(dev), dim=-1)
    pf = F.normalize(part_feats.float().to(dev), dim=-1) if part_feats is not None else None

    T_raw = basis.raw_attr_embeds.to(dev)
    t_neut = basis.neutral_embed.to(dev)

    # Apply symmetric operator W to both image and text embeddings (preserves inner-product duality)
    vf_w = vf @ W.t()
    T_w = T_raw @ W.t()
    t_neut_w = t_neut @ W.t()
    if renorm_text:
        T_w = F.normalize(T_w, dim=-1)
        t_neut_w = F.normalize(t_neut_w, dim=-1)

    pf_w = (pf @ W.t()) if pf is not None else None

    # Temperature calibration: CLIP default 100 over-sharpens noisy crops; default cal_temp ~ 20 for CLIP, native for SigLIP2
    if cal_temp is not None:
        tau = float(cal_temp)
    else:
        tau = basis.logit_scale if basis.is_siglip else min(basis.logit_scale, 25.0)

    # Bias recalibration after projection for SigLIP 2
    if basis.is_siglip and basis.logit_bias is not None:
        raw_mean = (vf[: min(2048, vf.shape[0])] @ T_raw.t()).mean().item()
        proj_mean = (vf_w[: min(2048, vf_w.shape[0])] @ T_w.t()).mean().item()
        b_cal = basis.logit_bias + tau * (raw_mean - proj_mean)
    else:
        b_cal = None

    slot_probs: List[torch.Tensor] = []
    certainties: List[torch.Tensor] = []

    for g_idx, (s, e) in enumerate(basis.slot_slices):
        reg = basis.slot_regions[g_idx]
        cur_v = pf_w[:, reg, :] if (pf_w is not None and reg >= 0) else vf_w
        logits = tau * (cur_v @ T_w[s:e].t())  # [N, K_g]

        if use_null_class:
            if basis.is_siglip and b_cal is not None:
                # Unified Null-Class Sigmoid-Softmax Lifting:
                # null logit is anchored at 0 after adding calibrated bias b_cal
                shifted = logits + b_cal
                null_col = torch.zeros((logits.shape[0], 1), dtype=torch.float32, device=dev)
                full_logits = torch.cat([null_col, shifted], dim=1)  # col 0 = null/occluded
            else:
                # CLIP: neutral blurry/occluded anchor as col 0
                null_col = (tau * (cur_v @ t_neut_w)).unsqueeze(1)
                full_logits = torch.cat([null_col, logits], dim=1)
            probs = F.softmax(full_logits, dim=-1)
            vis = 1.0 - probs[:, 0]  # visibility probability
            K_eff = probs.shape[1]
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            cert = vis * (1.0 - ent / float(np.log(K_eff)))
        else:
            probs = F.softmax(logits, dim=-1)
            K_eff = probs.shape[1]
            ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            cert = 1.0 - ent / float(np.log(K_eff))

        slot_probs.append(probs.cpu())
        certainties.append(cert.clamp(0.0, 1.0).cpu())

    return slot_probs, torch.stack(certainties, dim=1), vf_w.cpu()


@torch.no_grad()
def pairwise_js_distance(
    q_probs: List[torch.Tensor],
    g_probs: List[torch.Tensor],
    q_idx: torch.Tensor,
    g_idx: torch.Tensor,
    q_cert: Optional[torch.Tensor] = None,
    g_cert: Optional[torch.Tensor] = None,
    uncertainty_weighted: bool = True,
    chunk_size: int = 50000,
) -> np.ndarray:
    """Compute (optionally uncertainty-weighted) mean normalized JS divergence for indexed pairs."""
    n_pairs = q_idx.shape[0]
    G = len(q_probs)
    ln2 = float(np.log(2.0))
    out = np.zeros(n_pairs, dtype=np.float32)

    for start in range(0, n_pairs, chunk_size):
        end = min(n_pairs, start + chunk_size)
        qi = q_idx[start:end]
        gi = g_idx[start:end]

        num = torch.zeros(end - start, dtype=torch.float32)
        den = torch.zeros(end - start, dtype=torch.float32)

        for g in range(G):
            p = q_probs[g][qi].clamp_min(1e-8)
            q = g_probs[g][gi].clamp_min(1e-8)
            m = 0.5 * (p + q)
            js = 0.5 * (p * (torch.log(p) - torch.log(m))).sum(dim=-1) + 0.5 * (
                q * (torch.log(q) - torch.log(m))
            ).sum(dim=-1)
            js_norm = (js / ln2).clamp(0.0, 1.0)

            if uncertainty_weighted and q_cert is not None and g_cert is not None:
                w = q_cert[qi, g] * g_cert[gi, g]
                num += w * js_norm
                den += w
            else:
                num += js_norm
                den += 1.0

        out[start:end] = (num / den.clamp_min(1e-6)).numpy()
    return out


@torch.no_grad()
def pairwise_praise_qr_distance(
    q_feats: torch.Tensor,
    g_feats: torch.Tensor,
    basis: ORPSBasis,
    W: torch.Tensor,
    q_idx: torch.Tensor,
    g_idx: torch.Tensor,
    top_r: int = 12,
    device: str = "cuda",
) -> np.ndarray:
    """PRAISE-style (arXiv:2610.27944) Query-Conditioned thin-QR Orthogonal Attribute Subspace distance.

    For each query q_i:
    1) Select top-r activated attribute vectors in transformed space (subtracting neutral template bias)
    2) Compute thin QR orthogonal basis Q_i of shape [D, r]
    3) Project both q_i and candidate g_j onto span(Q_i) and compute cosine distance 1 - <Q_i^T q_i, Q_i^T g_j>
    """
    qf = F.normalize(q_feats.float().to(device) @ W.t().to(device), dim=-1)
    gf = F.normalize(g_feats.float().to(device) @ W.t().to(device), dim=-1)
    T = basis.raw_attr_embeds.to(device) @ W.t().to(device)
    t0 = basis.neutral_embed.to(device) @ W.t().to(device)
    T_centered = F.normalize(T - t0.unsqueeze(0), dim=-1)  # [K, D]

    # Precompute per-query projected representations on GPU
    r_eff = min(top_r, T_centered.shape[0])
    scores = qf @ T_centered.t()  # [N_q, K]
    _, top_attrs = torch.topk(scores, k=r_eff, dim=1)  # [N_q, r]

    # Batched QR decomposition: A has shape [N_q, D, r]
    A = T_centered[top_attrs].transpose(1, 2).contiguous()  # [N_q, D, r]
    Q_basis, _ = torch.linalg.qr(A, mode="reduced")  # [N_q, D, r]

    # Project q_i into its own subspace: q_sub = Q_i^T q_i -> [N_q, r]
    q_sub = torch.bmm(Q_basis.transpose(1, 2), qf.unsqueeze(2)).squeeze(2)  # [N_q, r]
    q_sub = F.normalize(q_sub, dim=-1)

    # Compute pair distances in chunks to avoid high memory
    n_pairs = q_idx.shape[0]
    out = np.zeros(n_pairs, dtype=np.float32)
    chunk = 8192
    for start in range(0, n_pairs, chunk):
        end = min(n_pairs, start + chunk)
        qi = q_idx[start:end].to(device)
        gi = g_idx[start:end].to(device)
        # g_sub = Q_{qi}^T g_{gi}
        g_sub = torch.bmm(Q_basis[qi].transpose(1, 2), gf[gi].unsqueeze(2)).squeeze(2)
        g_sub = F.normalize(g_sub, dim=-1)
        cos_sub = (q_sub[qi] * g_sub).sum(dim=-1)
        out[start:end] = (1.0 - cos_sub).cpu().numpy()

    return out


# ---------------------------------------------------------------------------
# GPU-Native Streaming ORPS Referee
# ---------------------------------------------------------------------------
class ORPSStreamingReferee:
    """Calibrated GPU-native semantic referee for online streaming TTA (POLAR-ReID).

    Key design principles:
    1. NO fixed null_col=0.0 (avoids SigLIP 2 low-res shifted-logit probability collapse).
    2. NO cross-slot raw-entropy weighting (1 - H/log K_g unfairly penalizes 10-color slots);
       uses per-slot perturbation stability c_g(x) = exp(-JS(p_g(x) || p_g(x_aug)) / sigma_stab).
    3. Combines Part-Level 3-strip calibrated JS divergence with ORPS color-protected thin-QR
       orthogonal attribute subspace distance (rho_color == 1.000 invariant).
    """

    def __init__(
        self,
        basis: ORPSBasis,
        orps_lambda: float = 10.0,
        cal_temp: Optional[float] = None,
        sigma_stab: float = 0.12,
        top_r: int = 12,
        use_part_level: bool = True,
        device: str = "cuda",
    ):
        self.basis = basis
        self.device = device
        self.orps_lambda = float(orps_lambda)
        self.sigma_stab = float(sigma_stab)
        self.top_r = int(top_r)
        self.use_part_level = bool(use_part_level)

        if cal_temp is not None:
            self.tau = float(cal_temp)
        else:
            # Native high scale for SigLIP 2 (~115) & moderate-sharp scale for CLIP (~35)
            self.tau = float(basis.logit_scale) if basis.is_siglip else min(float(basis.logit_scale), 35.0)

        W, rho_color = build_projection_operator(basis, method="orps_soft", strength=self.orps_lambda)
        self.W = W.to(device).float()
        self.rho_color = float(rho_color)
        self.slot_slices = list(basis.slot_slices)
        self.slot_regions = list(basis.slot_regions)
        self.num_slots = len(self.slot_slices)
        self.num_attrs = int(basis.raw_attr_embeds.shape[0])

        # Precompute transformed text prototypes & centered QR dictionary on GPU in fp32
        T_raw = basis.raw_attr_embeds.to(device).float()
        t_neut = basis.neutral_embed.to(device).float()
        self.T_w = T_raw @ self.W.t()  # [K, D]
        self.t_neut_w = t_neut @ self.W.t()  # [D]
        self.T_qr = F.normalize(self.T_w - self.t_neut_w.unsqueeze(0), dim=-1)  # [K, D]
        # Also keep raw-space prototypes for calibrated slot JS (raw slot probs + ORPS-QR)
        self.T_slot = T_raw

    @torch.no_grad()
    def encode_semantic_state(
        self,
        vl_feat: torch.Tensor,
        part_vl_feat: Optional[torch.Tensor] = None,
        vl_feat_aug: Optional[torch.Tensor] = None,
        part_vl_feat_aug: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract calibrated fp32 slot probs (no null col), perturbation stability, simplex alpha, and ORPS-projected feat.

        Args:
            vl_feat: [B, D] global VL feature
            part_vl_feat: optional [B, 3, D] upper/mid/lower strip VL features
            vl_feat_aug / part_vl_feat_aug: weak augmented view features for epistemic stability
        Returns dict on GPU (fp32):
            slot_probs: [B, K_total] concatenated per-slot softmax probs (each slot sums to 1)
            slot_stab: [B, G] perturbation stability in (0, 1]
            alpha_simplex: [B, K_total] normalized semantic weights (sum = 1 across all K attributes, for PG-DU)
            vl_feat_w: [B, D] L2-normalized ORPS-projected global VL feature (for ORPS-QR)
        """
        vf = F.normalize(vl_feat.float().to(self.device), dim=-1)
        pf = (
            F.normalize(part_vl_feat.float().to(self.device), dim=-1)
            if (part_vl_feat is not None and self.use_part_level)
            else None
        )
        probs_v1 = self._slots_from_feats(vf, pf)  # List of [B, K_g]

        if vl_feat_aug is not None:
            vf2 = F.normalize(vl_feat_aug.float().to(self.device), dim=-1)
            pf2 = (
                F.normalize(part_vl_feat_aug.float().to(self.device), dim=-1)
                if (part_vl_feat_aug is not None and self.use_part_level)
                else None
            )
            probs_v2 = self._slots_from_feats(vf2, pf2)
            stabs = []
            ln2 = float(np.log(2.0))
            for p1, p2 in zip(probs_v1, probs_v2):
                p1c = p1.clamp_min(1e-7)
                p2c = p2.clamp_min(1e-7)
                m = 0.5 * (p1c + p2c)
                js = 0.5 * (p1c * (torch.log(p1c) - torch.log(m))).sum(dim=-1) + 0.5 * (
                    p2c * (torch.log(p2c) - torch.log(m))
                ).sum(dim=-1)
                js_norm = (js / ln2).clamp(0.0, 1.0)
                stabs.append(torch.exp(-js_norm / self.sigma_stab))
            slot_stab = torch.stack(stabs, dim=1)  # [B, G]
        else:
            slot_stab = torch.ones((vf.shape[0], self.num_slots), dtype=torch.float32, device=self.device)

        concat_probs = torch.cat(probs_v1, dim=1)  # [B, K_total]
        # Semantic simplex weights alpha^(0) for PG-DU (1/G normalized across G slots)
        alpha_simplex = concat_probs / float(self.num_slots)
        vl_feat_w = F.normalize(vf @ self.W.t(), dim=-1)

        return {
            "slot_probs": concat_probs,
            "slot_stab": slot_stab,
            "alpha_simplex": alpha_simplex,
            "vl_feat_w": vl_feat_w,
        }

    def _slots_from_feats(self, vf: torch.Tensor, pf: Optional[torch.Tensor]) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for g_idx, (s, e) in enumerate(self.slot_slices):
            reg = self.slot_regions[g_idx]
            cur_v = pf[:, reg, :] if (pf is not None and reg >= 0) else vf
            logits = self.tau * (cur_v @ self.T_slot[s:e].t())
            out.append(F.softmax(logits, dim=-1))
        return out

    @torch.no_grad()
    def compute_candidate_conflict(
        self,
        q_probs: torch.Tensor,      # [B, K_total]
        q_stab: torch.Tensor,       # [B, G]
        q_vl_w: torch.Tensor,       # [B, D]
        k_probs: torch.Tensor,      # [M, K_total]
        k_stab: torch.Tensor,       # [M, G]
        k_vl_w: torch.Tensor,       # [M, D]
        cand_idx: torch.Tensor,     # [B, K_cand]
        mode: str = "js_plus_qr",
    ) -> Dict[str, torch.Tensor]:
        """Compute semantic conflict scores for [B, K_cand] visual neighbor candidates in fp32 on GPU.

        Returns:
            js_dist: [B, K_cand] perturbation-stability-weighted part-level JS divergence
            qr_dist: [B, K_cand] ORPS color-protected thin-QR orthogonal subspace distance
            sem_dist: [B, K_cand] unified conflict score according to `mode`
            joint_rel: [B, K_cand] mean joint epistemic stability in [0, 1]
        """
        B, K_cand = cand_idx.shape
        ln2 = float(np.log(2.0))

        # 1) Stability-weighted per-slot JS divergence
        num = torch.zeros((B, K_cand), dtype=torch.float32, device=self.device)
        den = torch.zeros((B, K_cand), dtype=torch.float32, device=self.device)
        for g_idx, (s, e) in enumerate(self.slot_slices):
            p = q_probs[:, s:e].unsqueeze(1).clamp_min(1e-7)  # [B, 1, Kg]
            q = k_probs[cand_idx, s:e].clamp_min(1e-7)        # [B, K_cand, Kg]
            m = 0.5 * (p + q)
            js = 0.5 * (p * (torch.log(p) - torch.log(m))).sum(dim=-1) + 0.5 * (
                q * (torch.log(q) - torch.log(m))
            ).sum(dim=-1)
            js_norm = (js / ln2).clamp(0.0, 1.0)
            w = q_stab[:, g_idx : g_idx + 1] * k_stab[cand_idx, g_idx]  # [B, K_cand]
            num += w * js_norm
            den += w
        js_dist = num / den.clamp_min(1e-6)
        joint_rel = (den / float(self.num_slots)).clamp(0.0, 1.0)

        # 2) ORPS-QR orthogonal subspace cosine distance (batched thin QR on [B, D, r])
        r_eff = min(self.top_r, self.T_qr.shape[0])
        scores = q_vl_w @ self.T_qr.t()  # [B, K_total]
        _, top_attrs = torch.topk(scores, k=r_eff, dim=1)  # [B, r]
        A = self.T_qr[top_attrs].transpose(1, 2).contiguous()  # [B, D, r]
        Q_basis, _ = torch.linalg.qr(A, mode="reduced")  # [B, D, r]

        # Project q_i: [B, r]
        q_sub = torch.bmm(Q_basis.transpose(1, 2), q_vl_w.unsqueeze(2)).squeeze(2)
        q_sub = F.normalize(q_sub, dim=-1)  # [B, r]

        # Project candidates k_{cand_idx}: [B, K_cand, D] -> [B, K_cand, r]
        k_cand_feats = k_vl_w[cand_idx]  # [B, K_cand, D]
        k_sub = torch.bmm(k_cand_feats, Q_basis)  # [B, K_cand, r]
        k_sub = F.normalize(k_sub, dim=-1)
        qr_dist = (1.0 - (q_sub.unsqueeze(1) * k_sub).sum(dim=-1)).clamp(0.0, 2.0)

        if mode == "js_only":
            sem_dist = js_dist
        elif mode == "qr_only":
            sem_dist = qr_dist
        elif mode == "js_plus_qr":
            # Scale-invariant standardization within the batch candidate set
            js_z = (js_dist - js_dist.mean()) / (js_dist.std().clamp_min(1e-6))
            qr_z = (qr_dist - qr_dist.mean()) / (qr_dist.std().clamp_min(1e-6))
            sem_dist = 0.6 * js_z + 0.4 * qr_z
        else:
            raise ValueError(f"Unknown semantic conflict mode: {mode}")

        return {
            "js_dist": js_dist,
            "qr_dist": qr_dist,
            "sem_dist": sem_dist,
            "joint_rel": joint_rel,
        }
