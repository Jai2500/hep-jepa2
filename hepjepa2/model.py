"""HEP-JEPA2 networks in plain PyTorch.

Three parts:

* ``ParticleEmbedding``: embeds each particle separately (a two-layer PointNet applied to one particle).
* ``Encoder``: a pre-norm transformer over the particles. Its attention logits get a learned bias from ParT-style
  pairwise features (ln kT, ln z, ln dR, ln m^2), and optionally a per-head LayerNorm on queries and keys (QK-norm).
* ``ClassAttentionHead``: the head of the fine-tuned taggers (a class token and two class-attention blocks, as in ParT).

``HepJepa2`` wraps the embedding and the encoder (a pretrained encoder), ``HepJepa2Tagger`` adds the head (a fine-tuned
tagger). Both take the inputs made by :func:`hepjepa2.features.make_inputs`: ``feats`` (B, N, F) float32 with the
particles ordered by decreasing pT and padding at the end, and ``mask`` (B, N) bool.

Run the networks in float32 (or float16). Do not use bfloat16: the BatchNorm layers of the particle embedding have
channels of very small variance, which bfloat16 rounding degrades.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standardization of the pairwise features (mean, std on JetClass) and the clamp applied after it.
PAIR_FEATURE_STATS = ((-0.340, 1.111),  # ln kT
                      (-1.608, 0.815),  # ln z
                      (-1.530, 1.005),  # ln dR
                      (0.615, 2.221))  # ln m^2
PAIR_FEATURE_CLAMP = 5.0


@dataclass
class Config:
    """Architecture of one network. Stored as metadata in every weight file."""
    input_dim: int = 17  # input columns read by the particle embedding (17 full, 7 kinematics only)
    dim: int = 128  # embedding width
    depth: int = 8  # transformer blocks
    heads: int = 8
    mlp_ratio: float = 4.0
    qk_norm: bool = False  # per-head LayerNorm on queries and keys
    qk_norm_k_bias: bool = True  # the key LayerNorm has a bias (it does not change the attention)
    pair_mass_column: int | None = None  # input column with the particle mass, used by the pair features only
    pair_self_mass: bool = True  # with masses: ln(4 m^2) of each particle on the diagonal of the pair features
    num_classes: int | None = None  # set for a tagger
    probe_blocks: int = 4  # blocks pooled by the linear-probe features
    extra: dict = field(default_factory=dict)  # free-form provenance (training run, reported accuracy, ...)


# --------------------------------------------------------------------------------------------- pairwise features
def pair_features(p: torch.Tensor, self_pair_mass: bool = True, eps: float = 1e-8) -> torch.Tensor:
    """ParT-style pairwise features of a set of particles with itself.

    p: (B, N, 4) per particle [d_eta, d_phi, pT, E] relative to the jet axis, or (B, N, 5) with the particle mass in the
    last column. Returns (B, N, N, 4): [ln kT, ln z, ln dR, ln m^2], standardized with PAIR_FEATURE_STATS and clamped
    to +-PAIR_FEATURE_CLAMP, always in float32. Pairs with a particle of pT = 0 and the diagonal are set to 0 (the
    standardized mean); two distinct particles at the same (eta, phi) are treated as the collinear limit. With masses
    and self_pair_mass, the diagonal carries ln(4 m^2) of the particle, as in ParT.

    The pair mass is computed from relative coordinates, m^2 = 4 pT_i pT_j (sinh^2(d_eta/2) + sin^2(d_phi/2)) for
    massless particles, plus the exact massive terms when masses are given.
    """
    p = p.float()
    eta1, phi1, pt1 = p[..., 0].unsqueeze(2), p[..., 1].unsqueeze(2), p[..., 2].unsqueeze(2)
    eta2, phi2, pt2 = p[..., 0].unsqueeze(1), p[..., 1].unsqueeze(1), p[..., 2].unsqueeze(1)
    deta = eta1 - eta2
    dphi = phi1 - phi2
    dphi = dphi - (2 * math.pi) * torch.round(dphi / (2 * math.pi))
    dr2 = deta.square() + dphi.square()
    diag = torch.eye(dr2.shape[1], dtype=torch.bool, device=dr2.device)
    defined = (pt1 > 0) & (pt2 > 0) & ~diag

    lndelta = 0.5 * torch.log(dr2.clamp(min=eps * eps))
    ln_ptmin = torch.log(torch.minimum(pt1, pt2).clamp(min=eps))
    lnkt = ln_ptmin + lndelta
    lnz = ln_ptmin - torch.log((pt1 + pt2).clamp(min=eps))
    m2 = 4 * pt1 * pt2 * (torch.sinh(0.5 * deta).square() + torch.sin(0.5 * dphi).square())
    with_mass = p.shape[-1] > 4
    if with_mass:
        # m^2 = m_a^2 + m_b^2 + 2 (E_a E_b - |p_a||p_b|) + the massless term; |p| = pT cosh(d_eta) in the jet frame,
        # and E_a E_b - |p_a||p_b| is written without the cancellation.
        ma, mb = p[..., 4].unsqueeze(2), p[..., 4].unsqueeze(1)
        pa, pb = pt1 * torch.cosh(eta1), pt2 * torch.cosh(eta2)
        ea, eb = torch.sqrt(pa.square() + ma.square()), torch.sqrt(pb.square() + mb.square())
        ma2, mb2 = ma.square(), mb.square()
        m2 = m2 + ma2 + mb2 + 2 * (ma2 * pb.square() + mb2 * pa.square() + ma2 * mb2) / (ea * eb + pa * pb).clamp(min=eps)
    lnm2 = torch.log(m2.clamp(min=eps))

    out = torch.stack([lnkt, lnz, lndelta, lnm2], dim=-1)
    mean = out.new_tensor([s[0] for s in PAIR_FEATURE_STATS])
    std = out.new_tensor([s[1] for s in PAIR_FEATURE_STATS])
    out = ((out - mean) / std).clamp(-PAIR_FEATURE_CLAMP, PAIR_FEATURE_CLAMP)
    out = out * defined.unsqueeze(-1)
    if with_mass and self_pair_mass:
        m = p[..., 4]
        lnm2_self = torch.log((4 * m.square()).clamp(min=eps))
        mu, sd = PAIR_FEATURE_STATS[3]
        lnm2_self = ((lnm2_self - mu) / sd).clamp(-PAIR_FEATURE_CLAMP, PAIR_FEATURE_CLAMP)
        idx = torch.arange(out.shape[1], device=out.device)
        out[:, idx, idx, 3] = lnm2_self * (p[..., 2] > 0)
    return out


def pair_inputs(feats: torch.Tensor, mass_column: int | None = None) -> torch.Tensor:
    """[d_eta, d_phi, pT, E(, m)] per particle from the model inputs (columns 0, 1, exp of 2 and 3)."""
    cols = [feats[..., 0], feats[..., 1], feats[..., 2].exp(), feats[..., 3].exp()]
    if mass_column is not None:
        cols.append(feats[..., mass_column])
    return torch.stack(cols, dim=-1)


# --------------------------------------------------------------------------------------------- particle embedding
class ParticleEmbedding(nn.Module):
    """A PointNet applied to each particle on its own: Linear-BN-SiLU-Linear, the result concatenated with itself
    (the PointNet's max over a one-particle set), then Linear-BN-SiLU-Linear."""

    def __init__(self, input_dim: int, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(512, 512, bias=False)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc4 = nn.Linear(512, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (M, input_dim) -> (M, dim)
        h = self.fc2(F.silu(self.bn1(self.fc1(x))))
        h = torch.cat([h, h], dim=-1)
        return self.fc4(F.silu(self.bn2(self.fc3(h))))


# --------------------------------------------------------------------------------------------- transformer
# The dropout and drop-path arguments are used by the pretraining code only; their defaults (0) leave the networks
# unchanged, and they have no effect in eval mode.
class DropPath(nn.Module):
    """Stochastic depth: drops a whole residual branch per sample, as timm's DropPath."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask.div_(keep)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = False, qk_norm_k_bias: bool = True, pair_bias: bool = True,
                 attn_dropout: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_dropout = attn_dropout
        self.proj_drop = nn.Dropout(dropout)
        # per-head attention bias from the pairwise features: an MLP, so a head can prefer a window of a feature
        self.pair_mlp = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, heads)) if pair_bias else None
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim, bias=qk_norm_k_bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, pairs: torch.Tensor | None = None) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).unbind(2)  # (B, N, H, Dh)
        if self.qk_norm:
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, H, N, Dh)

        # SDPA computes softmax(q k^T * scale + bias); the pair bias was trained as (q k^T + b) * scale
        if pairs is not None and self.pair_mlp is not None:
            bias = self.pair_mlp(pairs).permute(0, 3, 1, 2) * self.scale  # (B, H, N, N)
        else:
            bias = torch.zeros(B, 1, N, N, dtype=q.dtype, device=x.device)
        valid = (mask.unsqueeze(-1) & mask.unsqueeze(-2)).unsqueeze(1)  # (B, 1, N, N)
        # a padded query row has no valid key: give it its own diagonal so that no row is fully masked
        dead = ~valid.any(dim=-1, keepdim=True)
        valid = valid | (torch.eye(N, dtype=torch.bool, device=x.device).view(1, 1, N, N) & dead)
        bias = bias.masked_fill(~valid, -1e4)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), scale=self.scale,
                                             dropout_p=self.attn_dropout if self.training else 0.0)
        out = out * mask.to(out.dtype).view(B, 1, N, 1)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, qk_norm=False, qk_norm_k_bias=True, dropout=0.0, attn_dropout=0.0,
                 drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, qk_norm, qk_norm_k_bias, attn_dropout=attn_dropout, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, mask, pairs=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask, pairs))
        return x + self.drop_path(self.mlp(self.norm2(x)) * mask.unsqueeze(-1).to(x.dtype))


@dataclass
class EncoderOutput:
    tokens: torch.Tensor  # (B, T, dim) output of the last block after the final LayerNorm
    mask: torch.Tensor  # (B, T) bool, valid particles
    hidden_states: list[torch.Tensor]  # outputs of every block, before the final LayerNorm


class Encoder(nn.Module):
    def __init__(self, dim, depth, heads, mlp_ratio=4.0, qk_norm=False, qk_norm_k_bias=True, dropout=0.0,
                 attn_dropout=0.0, drop_path=0.0):
        super().__init__()
        # drop_path is the rate of the last block; it rises linearly from 0 at the first block
        rates = [r.item() for r in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, qk_norm, qk_norm_k_bias, dropout, attn_dropout, r)
                                     for r in rates])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask, pairs=None):
        hidden = []
        for blk in self.blocks:
            x = blk(x, mask, pairs)
            hidden.append(x)
        return self.norm(x), hidden


# --------------------------------------------------------------------------------------------- pretrained encoder
class HepJepa2(nn.Module):
    """A pretrained HEP-JEPA2 encoder: particle embedding + transformer (+ the linear-probe head, if loaded)."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.embedding = ParticleEmbedding(config.input_dim, config.dim)
        self.encoder = Encoder(config.dim, config.depth, config.heads, config.mlp_ratio, config.qk_norm,
                               config.qk_norm_k_bias)
        self.probe = None  # LinearProbe on the pooled features, see features_for_probe

    @staticmethod
    def _trim(feats, mask):
        # Attention is O(N^2): keep only as many slots as the busiest jet of the batch needs. The stable sort moves
        # the valid particles to the front without changing their order (a no-op when padding is already at the end).
        n = int(mask.sum(-1).max().clamp(min=1))
        if n < mask.shape[1] or not bool((mask[:, :-1] | ~mask[:, 1:]).all()):
            order = torch.sort((~mask).int(), dim=1, stable=True).indices[:, :n]
            feats = torch.gather(feats, 1, order.unsqueeze(-1).expand(-1, -1, feats.shape[-1]))
            mask = torch.gather(mask, 1, order)
        return feats, mask

    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> EncoderOutput:
        feats, mask = self._trim(feats.float(), mask.bool())
        B, N, _ = feats.shape
        emb = self.embedding(feats[mask][:, :self.config.input_dim])
        tokens = emb.new_zeros(B, N, self.config.dim)  # the embedding's dtype (float16 under autocast)
        tokens[mask] = emb
        pairs = pair_features(pair_inputs(feats, self.config.pair_mass_column), self.config.pair_self_mass)
        out, hidden = self.encoder(tokens, mask, pairs)
        return EncoderOutput(out, mask, hidden)

    @torch.no_grad()
    def embed(self, feats, mask, n_blocks: int | None = None) -> torch.Tensor:
        """Jet features: for each of the last n_blocks blocks, the max and the mean of the particle embeddings over the
        valid particles, concatenated -> (B, 2 * n_blocks * dim). These are the inputs of the paper's linear probe."""
        out = self(feats, mask)
        return pool_blocks(out.hidden_states, out.mask, n_blocks or self.config.probe_blocks)

    @torch.no_grad()
    def predict_proba(self, feats, mask) -> torch.Tensor:
        """JetClass class probabilities from the linear probe trained on the frozen features (needs a probe head)."""
        if self.probe is None:
            raise RuntimeError("this weight file has no linear-probe head")
        return self.probe(self.embed(feats, mask)).softmax(-1)


def pool_blocks(hidden_states: list[torch.Tensor], mask: torch.Tensor, n_blocks: int) -> torch.Tensor:
    m = mask.unsqueeze(-1)
    n = m.sum(1).clamp(min=1)
    out = []
    for h in hidden_states[-n_blocks:]:
        h = h.float()
        mx = h.masked_fill(~m, float("-inf")).amax(1)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))  # a jet without particles
        out += [mx, (h * m).sum(1) / n]
    return torch.cat(out, dim=-1)


class LinearProbe(nn.Module):
    """BatchNorm1d + Linear on the pooled jet features (the paper's linear probe)."""

    def __init__(self, in_dim: int, num_classes: int = 10):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_dim)
        self.linear = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.linear(self.norm(x))


# --------------------------------------------------------------------------------------------- fine-tuned tagger
class ClassAttention(nn.Module):
    """Attention of the class token (query) over [class token, particles] (keys and values)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, u, key_mask):
        B, N, C = u.shape
        H, Dh = self.heads, C // self.heads
        q = self.q(u[:, 0]).reshape(B, 1, H, Dh).transpose(1, 2) * self.scale
        k = self.k(u).reshape(B, N, H, Dh).transpose(1, 2)
        v = self.v(u).reshape(B, N, H, Dh).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)).masked_fill(~key_mask[:, None, None, :], -1e4).softmax(-1)
        attn = attn.masked_fill(~key_mask[:, None, None, :], 0.0)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, 1, C))


class ClassAttentionBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ClassAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(torch.ones(dim))  # LayerScale
        self.gamma_2 = nn.Parameter(torch.ones(dim))

    def forward(self, x, cls, key_mask):
        u = torch.cat([cls, x], dim=1)
        cls = cls + self.gamma_1 * self.attn(self.norm1(u), key_mask)
        return cls + self.gamma_2 * self.mlp(self.norm2(cls))


class ClassAttentionHead(nn.Module):
    def __init__(self, dim, heads, num_classes, n_blocks=2):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([ClassAttentionBlock(dim, heads) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, num_classes)

    def forward(self, tokens, mask):
        cls = self.cls_token.expand(len(tokens), -1, -1)
        key_mask = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        for blk in self.blocks:
            cls = blk(tokens, cls, key_mask)
        return self.linear(self.norm(cls[:, 0]))


class HepJepa2Tagger(nn.Module):
    """A HEP-JEPA2 encoder fine-tuned with a class-attention head. forward() returns logits."""

    def __init__(self, config: Config):
        super().__init__()
        if config.num_classes is None:
            raise ValueError("a tagger config needs num_classes")
        self.config = config
        self.backbone = HepJepa2(config)
        self.head = ClassAttentionHead(config.dim, config.heads, config.num_classes)

    def forward(self, feats, mask):
        out = self.backbone(feats, mask)
        return self.head(out.tokens, out.mask)

    @torch.no_grad()
    def predict_proba(self, feats, mask):
        return self(feats, mask).softmax(-1)
