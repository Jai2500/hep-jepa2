"""HEP-JEPA2 pretraining: student encoder, moving-average teacher, predictor with rank queries, and the losses.

One training step on a batch of jets (see the paper's methods appendix):

1. order the particles of each jet along the kT chain, hide up to 8 subtrees of its C/A clustering tree (emission
   masking) and show the student a contiguous window of the chain of the remaining particles (``masking.py``);
2. the teacher, a moving average of the student's transformer that shares the student's particle embedding, embeds
   the whole jet; its output after every block, layer-normed, is the target of each particle;
3. the student embeds the visible particles; the outputs of all its blocks are fused into one vector per particle;
4. the predictor sees the fused visible particles and one rank query per hidden particle of one region, and predicts
   the targets of the hidden particles (latent loss) and of the visible ones (visible self-distillation, weighted by
   the chain distance to the region);
5. a codebook head on the predicted last-block target matches the soft assignment of the hidden particle's measured
   features to a frozen k-means codebook (codebook loss).

The student is the released network (``hepjepa2.model``): ``embedding.*`` and ``encoder.*`` of this module are the
weights of a ``hepjepa2.HepJepa2``.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from hepjepa2.model import Config, Encoder, ParticleEmbedding, pair_features, pair_inputs

from .masking import HIDDEN_STREAM, VISIBLE_STREAM, emission_regions, kt_chain, rank_queries, shared_fraction, \
    visible_window


@dataclass
class PretrainConfig:
    """The network and the objective. Defaults: HEP-JEPA2 S."""
    # encoder (the released network, see hepjepa2.model.Config)
    input_dim: int = 17
    dim: int = 128
    depth: int = 8
    heads: int = 8
    qk_norm: bool = False
    qk_norm_k_bias: bool = True
    pair_mass_column: int | None = None  # 17 for the networks trained with particle masses
    pair_self_mass: bool = True
    dropout: float = 0.1
    attn_dropout: float = 0.05
    drop_path: float = 0.25  # at the last block, rising linearly from 0
    # predictor
    predictor_dim: int = 96
    predictor_depth: int = 22
    predictor_heads: int = 4
    predictor_mlp_ratio: float = 3.0
    predictor_dropout: float = 0.1
    predictor_attn_dropout: float = 0.05
    predictor_drop_path: float = 0.15
    rank_queries: int = 80  # one learned query per pT rank among the hidden particles (at least max_particles)
    # emission masking and the visible window
    max_regions: int = 8
    hidden_fraction: tuple[float, float] = (0.30, 0.50)
    region_pt_cap: float = 0.4
    region_prong_cover_max: float = 0.6
    visible_fraction: tuple[float, float] = (0.5, 1.0)
    # objective
    smooth_l1_beta: float = 2.0
    visible_weight: float = 0.5
    codebook: str | None = "assets/jetclass_codebook_16384.safetensors"  # relative to the training package
    codebook_features: tuple[int, ...] = (0, 1, 2, 13, 14, 15, 16)  # d_eta, d_phi, ln pT, tanh d0, tanh dz, errors
    codebook_temperature: float = 0.0021
    codebook_weight: tuple[float, float] = (1.0, 0.1)  # linear in the step over the schedule, then constant
    teacher_momentum: tuple[float, float] = (0.9997, 0.9999)  # linear in the step over the schedule
    distill_from: str | None = None  # a released encoder (name or file) that replaces the moving-average teacher

    def encoder_config(self, **extra) -> Config:
        return Config(input_dim=self.input_dim, dim=self.dim, depth=self.depth, heads=self.heads, qk_norm=self.qk_norm,
                      qk_norm_k_bias=self.qk_norm_k_bias, pair_mass_column=self.pair_mass_column,
                      pair_self_mass=self.pair_self_mass, extra=extra)


@dataclass
class Jets:
    feats: torch.Tensor  # (B, T, F) inputs in pT order, trimmed to the busiest jet
    mask: torch.Tensor  # (B, T) valid particles (a prefix of each row)
    chain: torch.Tensor  # (B, T) pT rank of the particle at each chain position
    p4: torch.Tensor  # (B, T, 4|5) [d_eta, d_phi, pT, E(, m)] in chain order, for the pair features
    tree: dict  # clustering tree, its particle column in chain order


@dataclass
class Regions:
    hidden: torch.Tensor  # (M, B, L) chain positions of the hidden particles of each region
    hidden_mask: torch.Tensor  # (M, B, L)
    hidden_rank: torch.Tensor  # (M, B, L) their pT ranks
    query: torch.Tensor  # (M, B, L) index of their rank query
    visible: torch.Tensor  # (B, V) chain positions of the visible particles
    visible_mask: torch.Tensor  # (B, V)


def rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[b, idx[b]] for x (B, T, ...) and idx (B, K) (negative indices count from the end, as in Python)."""
    return x[torch.arange(x.shape[0], device=x.device).unsqueeze(1), idx]


def embed_particles(emb: ParticleEmbedding, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The particle embedding as trained: every slot of the trimmed batch goes through it, padding included, so the
    BatchNorm batch statistics count the padded slots; a padded slot gets a zero in place of its own features in the
    second layer's input and a zero output. x (B, T, F), mask (B, T) -> (B, T, dim)."""
    B, T, _ = x.shape
    m = mask.reshape(B * T, 1)
    h = emb.fc2(F.silu(emb.bn1(emb.fc1(x.reshape(B * T, -1)))))
    h = torch.cat([h * m, h], dim=-1)
    return (emb.fc4(F.silu(emb.bn2(emb.fc3(h)))) * m).view(B, T, -1)


def per_jet_mean(elem: torch.Tensor, mask: torch.Tensor, sync: bool = True) -> torch.Tensor:
    """Mean over the last dimension, then over the valid entries of each (region, jet), then over the (region, jet)
    pairs with a valid entry, so that every jet counts the same whatever its number of particles. elem (..., B, L, E),
    mask (..., B, L). With sync and several processes the pair count is summed over the ranks, so that the averaged
    gradient is that of the global mean (every rank must call this at every step)."""
    m = mask.to(elem.dtype)
    per_entry = (elem * m.unsqueeze(-1)).sum(dim=-1) / elem.shape[-1]
    counts = m.sum(dim=-1)
    per_jet = per_entry.sum(dim=-1) / counts.clamp(min=1)
    has = counts > 0
    if sync and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        total = has.sum().to(elem.dtype)
        dist.all_reduce(total)
        return dist.get_world_size() * per_jet[has].sum() / total.clamp(min=1)
    if not bool(has.any()):
        return elem.sum() * 0.0
    return per_jet[has].mean()


class Predictor(nn.Module):
    """A transformer over the visible particles and the rank queries of one region (no pairwise bias)."""

    def __init__(self, in_dim, width, depth, heads, mlp_ratio, out_dim, n_queries, qk_norm, qk_norm_k_bias,
                 dropout, attn_dropout, drop_path):
        super().__init__()
        self.embed = nn.Linear(in_dim, width)
        self.queries = nn.Parameter(torch.zeros(n_queries, width))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.encoder = Encoder(width, depth, heads, mlp_ratio, qk_norm, qk_norm_k_bias, dropout, attn_dropout,
                               drop_path)
        for blk in self.encoder.blocks:
            blk.attn.pair_mlp = None
        self.proj = nn.Linear(width, out_dim)

    def forward(self, x, x_mask, query, query_mask):
        """x (B, V, in_dim) visible particles, query (B, L) query indices. Returns the predictions at the queries
        (B, L, out_dim) and at the visible particles (B, V, out_dim)."""
        n = x.shape[1]
        h = torch.cat([self.embed(x) * x_mask.unsqueeze(-1), self.queries[query] * query_mask.unsqueeze(-1)], dim=1)
        h, _ = self.encoder(h, torch.cat([x_mask, query_mask], dim=1))
        return self.proj(h[:, n:]), self.proj(h[:, :n])


class HepJepa2Pretraining(nn.Module):
    def __init__(self, cfg: PretrainConfig, total_steps: int, seed: int, codebook: torch.Tensor | None = None,
                 frozen_teacher: nn.Module | None = None):
        """codebook: (K, len(cfg.codebook_features)) k-means centroids, or None for no codebook loss.
        frozen_teacher: a released hepjepa2.HepJepa2 whose block outputs replace the moving-average teacher's
        (distillation); it is not a submodule (not saved, not trained, always in eval mode)."""
        super().__init__()
        self.cfg, self.total_steps, self.seed = cfg, total_steps, seed
        self.embedding = ParticleEmbedding(cfg.input_dim, cfg.dim)
        self.encoder = Encoder(cfg.dim, cfg.depth, cfg.heads, 4.0, cfg.qk_norm, cfg.qk_norm_k_bias, cfg.dropout,
                               cfg.attn_dropout, cfg.drop_path)
        for blk in self.encoder.blocks:  # the pairwise bias starts at zero: training begins with plain attention
            nn.init.zeros_(blk.attn.pair_mlp[-1].weight)
            nn.init.zeros_(blk.attn.pair_mlp[-1].bias)
        target_dim = cfg.dim
        if frozen_teacher is not None:
            if frozen_teacher.config.depth != cfg.depth:
                raise ValueError("the distillation teacher needs as many blocks as the student")
            target_dim = frozen_teacher.config.dim
            frozen_teacher.eval().requires_grad_(False)
        object.__setattr__(self, "frozen_teacher", frozen_teacher)
        # the input of the predictor: the student's outputs after every block (the last one after the final norm)
        self.level_fuse = nn.Sequential(nn.Linear(cfg.dim * cfg.depth, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
        self.predictor = Predictor(cfg.dim, cfg.predictor_dim, cfg.predictor_depth, cfg.predictor_heads,
                                   cfg.predictor_mlp_ratio, target_dim * cfg.depth, cfg.rank_queries, cfg.qk_norm,
                                   cfg.qk_norm_k_bias, cfg.predictor_dropout, cfg.predictor_attn_dropout,
                                   cfg.predictor_drop_path)
        self.codebook_head = None
        if codebook is not None:
            if frozen_teacher is not None:
                raise ValueError("the distillation recipe has no codebook loss")
            self.register_buffer("centroids", codebook.float().contiguous(), persistent=False)
            self.codebook_head = nn.Linear(cfg.dim, codebook.shape[0])
        self.teacher = None
        if frozen_teacher is None:
            self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()  # no dropout in the targets
        return self

    # ------------------------------------------------------------------------------------------------ one step
    def forward(self, feats, mask, tree, step: int) -> dict:
        """feats (B, N, F) and mask (B, N) from hepjepa2.make_inputs, tree (B, N, 6) from precompute_trees.py.
        Returns the total loss and its terms."""
        jets = self.prepare(feats, mask, tree)
        regions = self.sample_regions(jets, step)
        return self.losses(jets, regions, step)

    @torch.no_grad()
    def prepare(self, feats, mask, tree) -> Jets:
        mask = mask.bool()
        if bool(torch.isnan(feats).any()):
            feats = torch.nan_to_num(feats)
        if not bool((mask[:, :-1] | ~mask[:, 1:]).all()):
            raise ValueError("the trees need the padding at the end of each jet (as made by hepjepa2.make_inputs)")
        # attention is O(T^2): keep only as many slots as the busiest jet needs
        T = int(mask.sum(1).max().clamp(min=1))
        feats, mask = feats[:, :T], mask[:, :T]
        p4 = pair_inputs(feats, self.cfg.pair_mass_column)
        chain = kt_chain(feats[..., :2], p4[..., 2], mask)
        tree = {"pos": tree[:, :T, 0].gather(1, chain), "lo": tree[:, :, 1], "hi": tree[:, :, 2],
                "pt_share": tree[:, :, 3], "cover0": tree[:, :, 4], "cover1": tree[:, :, 5]}
        return Jets(feats, mask, chain, rows(p4, chain), tree)

    @torch.no_grad()
    def sample_regions(self, jets: Jets, step: int) -> Regions:
        cfg = self.cfg
        hidden, hidden_mask = emission_regions(
            jets.tree, jets.mask, shared_fraction(cfg.hidden_fraction, self.seed, step, HIDDEN_STREAM),
            cfg.max_regions, cfg.region_pt_cap, cfg.region_prong_cover_max)
        visible, visible_mask = visible_window(
            hidden, hidden_mask, jets.mask, shared_fraction(cfg.visible_fraction, self.seed, step, VISIBLE_STREAM))
        hidden_rank = jets.chain.unsqueeze(0).expand(hidden.shape[0], -1, -1).gather(2, hidden)
        query = rank_queries(hidden_rank)
        # a jet whose particles are all hidden has nothing to predict from: it gets no targets
        hidden_mask = hidden_mask & visible_mask.any(dim=1).view(1, -1, 1)
        return Regions(hidden, hidden_mask, hidden_rank, query, visible, visible_mask)

    @torch.no_grad()
    def targets(self, tokens: torch.Tensor, jets: Jets) -> torch.Tensor:
        """Targets of every particle of the whole jet, in chain order: the teacher's output after every block,
        each layer-normed (without affine parameters), concatenated -> (B, T, depth * target_dim)."""
        if self.frozen_teacher is not None:
            # its own embedding (eval mode) and pair features, on the jet in pT order, then in chain order
            t = self.frozen_teacher
            x = embed_particles(t.embedding, jets.feats[..., :t.config.input_dim], jets.mask)
            _, hidden = t.encoder(x, jets.mask, pair_features(pair_inputs(jets.feats, t.config.pair_mass_column),
                                                              t.config.pair_self_mass))
            hidden = [rows(h, jets.chain) for h in hidden]
        else:
            _, hidden = self.teacher(tokens, jets.mask, pair_features(jets.p4, self.cfg.pair_self_mass))
        return torch.cat([F.layer_norm(h, h.shape[-1:]) for h in hidden], dim=-1)

    def losses(self, jets: Jets, r: Regions, step: int) -> dict:
        cfg = self.cfg
        M, B, L = r.hidden.shape
        V = r.visible.shape[1]
        tokens = rows(embed_particles(self.embedding, jets.feats[..., :cfg.input_dim], jets.mask), jets.chain)
        targets = self.targets(tokens, jets)
        E = targets.shape[-1]

        # student on the visible particles
        out, hidden = self.encoder(rows(tokens, r.visible), r.visible_mask,
                                   pair_features(rows(jets.p4, r.visible), cfg.pair_self_mass))
        fused = self.level_fuse(torch.cat(hidden[:-1] + [out], dim=-1))

        # predictor: the M regions of a jet in one batch of M * B rows that share the visible particles
        pred, pred_visible = self.predictor(
            fused.unsqueeze(0).expand(M, -1, -1, -1).reshape(M * B, V, fused.shape[-1]),
            r.visible_mask.unsqueeze(0).expand(M, -1, -1).reshape(M * B, V),
            r.query.reshape(M * B, L), r.hidden_mask.reshape(M * B, L))
        pred = pred.view(M, B, L, -1).float()
        pred_visible = pred_visible.view(M, B, V, -1).float()

        # latent loss on the hidden particles
        hidden_targets = targets.unsqueeze(0).expand(M, -1, -1, -1).gather(2, r.hidden.unsqueeze(-1).expand(-1, -1, -1, E))
        latent = per_jet_mean(F.smooth_l1_loss(pred, hidden_targets, reduction="none", beta=cfg.smooth_l1_beta),
                              r.hidden_mask)
        loss = latent
        terms = {"latent": latent.detach()}

        if self.codebook_head is not None:
            feats = jets.feats[torch.arange(B, device=pred.device).view(1, B, 1), r.hidden_rank]
            kl = self.codebook_kl(pred[..., -cfg.dim:], feats[..., list(cfg.codebook_features)], r.hidden_mask)
            codebook = per_jet_mean(kl.unsqueeze(-1), r.hidden_mask)
            w0, w1 = cfg.codebook_weight
            weight = w0 + (w1 - w0) * min(1.0, step / self.total_steps)
            loss = loss + weight * codebook
            terms.update(codebook=codebook.detach(), codebook_weight=weight)

        visible = self.visible_loss(pred_visible, targets, r)
        loss = loss + cfg.visible_weight * visible
        terms["visible"] = visible.detach()
        return {"loss": loss, **terms}

    def codebook_kl(self, pred: torch.Tensor, feats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """KL(q || p) / ln K per hidden particle (zero where not valid): q = softmax(-|u - mu_k|^2 / T) is the soft
        assignment of the particle's features u to the K centroids (fp32, no gradient), p the codebook head's softmax on
        the predicted last-block target."""
        kl = pred.new_zeros(valid.shape)
        with torch.no_grad(), torch.autocast(device_type=pred.device.type, enabled=False):
            d2 = torch.cdist(feats[valid].float(), self.centroids).pow(2)
            q = torch.softmax(-d2 / self.cfg.codebook_temperature, dim=-1)
            neg_entropy = (q * q.clamp_min(1e-12).log()).sum(dim=-1)
        ce = F.cross_entropy(self.codebook_head(pred[valid]).float(), q, reduction="none")
        kl[valid] = (ce + neg_entropy) / math.log(q.shape[-1])
        return kl

    def visible_loss(self, pred: torch.Tensor, targets: torch.Tensor, r: Regions) -> torch.Tensor:
        """Visible self-distillation: the predictor's outputs at the visible particles regress their own targets,
        weighted by 1/sqrt(chain distance to the nearest hidden particle of the region); summed over the visible
        particles / their number per (region, jet), then averaged over the pairs with hidden and visible particles.
        Unlike the other terms this mean is per rank."""
        target = rows(targets, r.visible.clamp(min=0)).float()
        err = F.smooth_l1_loss(pred, target.unsqueeze(0).expand_as(pred), reduction="none",
                               beta=self.cfg.smooth_l1_beta).mean(dim=-1)  # (M, B, V)
        dist_ = (r.visible.unsqueeze(0).unsqueeze(-1) - r.hidden.unsqueeze(2)).abs().float()
        dist_ = dist_.masked_fill(~r.hidden_mask.unsqueeze(2), float("inf")).amin(dim=-1)
        weight = dist_.clamp(min=1).rsqrt() * r.visible_mask.unsqueeze(0)  # rsqrt(inf) = 0: a region without targets
        per_pair = (weight * err).sum(-1) / r.visible_mask.sum(-1).clamp(min=1).unsqueeze(0)
        valid = r.hidden_mask.any(dim=-1) & r.visible_mask.any(dim=-1).unsqueeze(0)
        return (per_pair * valid).sum() / valid.sum().clamp(min=1)

    # ------------------------------------------------------------------------------------------------ teacher
    def teacher_momentum(self, step: int) -> float:
        m0, m1 = self.cfg.teacher_momentum
        m = m0 + (m1 - m0) * step / self.total_steps if step < self.total_steps else m1
        return min(max(m, m0), m1)

    @torch.no_grad()
    def update_teacher(self, step: int) -> None:
        """After the optimizer step of `step` (0-based). The first two updates copy the student."""
        if self.teacher is None:
            return
        pairs = zip(self.teacher.parameters(), self.encoder.parameters())
        if step < 2:
            for t, s in pairs:
                t.copy_(s)
            return
        m = self.teacher_momentum(step)
        for t, s in pairs:
            t.sub_((t - s).mul_(1.0 - m))

    def released_state(self, teacher: bool = False) -> dict:
        """The weights of the released network (hepjepa2.HepJepa2): the particle embedding and the student's (or the
        teacher's) transformer."""
        enc = self.teacher if teacher else self.encoder
        state = {f"embedding.{k}": v for k, v in self.embedding.state_dict().items()}
        state.update({f"encoder.{k}": v for k, v in enc.state_dict().items()})
        return state
