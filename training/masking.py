"""Which particles the student sees and which ones it predicts.

Per jet and training step:

1. ``kt_chain``: the particles are ordered along a chain that starts at the particle with the smallest d_eta + d_phi
   and always continues to the nearest particle not yet visited, with the kT distance min(pT_i, pT_j) * dR_ij.
2. ``emission_regions`` (emission masking): whole subtrees of the jet's Cambridge/Aachen clustering tree are hidden,
   visited in random order and accepted while they are disjoint, carry at most ``pt_cap`` of the jet pT and at most
   ``prong_cover_max`` of either leading subjet, until ``hidden_fraction`` of the particles is hidden (up to
   ``max_regions`` regions). Each region is predicted separately.
3. ``visible_window``: the student sees a contiguous window of the chain of the remaining particles.
4. ``rank_queries``: each hidden particle is queried by the rank of its pT among the hidden particles of its jet (and
   the particle at the start of the chain, see the function).

Every function works on a whole batch on the GPU, and the random draws happen in a fixed order (regions, then the
window), so a seeded run is reproducible. Positions along the chain are called *chain positions*; particles in the
input order (decreasing pT) are indexed by their *pT rank*.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def shared_fraction(lo_hi: tuple[float, float], seed: int, step: int, stream: int) -> float:
    """The masking fraction of a step, uniform in [lo, hi). It is drawn from its own generator seeded by
    (seed, step, stream), so every rank of a distributed run uses the same fraction without communicating."""
    g = torch.Generator()
    g.manual_seed((seed * 1_000_003 + 7919 * step + stream) % (2 ** 63 - 1))
    r = torch.rand(1, generator=g).item()
    return r * (lo_hi[1] - lo_hi[0]) + lo_hi[0]


HIDDEN_STREAM, VISIBLE_STREAM = 0, 987_654_321


@torch.no_grad()
def kt_chain(xy: torch.Tensor, pt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """xy (B, T, 2) = (d_eta, d_phi), pt (B, T), mask (B, T) valid particles first. Returns (B, T): the pT rank of the
    particle at each chain position. The valid particles fill the first chain positions; the padded positions repeat
    the particle of rank 0 (they stay masked)."""
    B, T, _ = xy.shape
    d = torch.minimum(pt.unsqueeze(2), pt.unsqueeze(1)) * torch.cdist(xy, xy)
    d.masked_fill_(torch.eye(T, dtype=torch.bool, device=xy.device).unsqueeze(0), float("inf"))
    d.masked_fill_(~(mask.unsqueeze(-1) & mask.unsqueeze(-2)), float("inf"))
    last = xy.sum(2).masked_fill(~mask, float("inf")).argmin(1)
    chain = [last]
    # d[b, last, :] holds the distances to the particles not yet visited; a visited particle's column is set to inf
    d.scatter_(2, last.view(B, 1, 1).expand(B, T, 1), float("inf"))
    for _ in range(T - 1):
        last = d.gather(1, last.view(B, 1, 1).expand(B, 1, T)).squeeze(1).argmin(-1)
        chain.append(last)
        d.scatter_(2, last.view(B, 1, 1).expand(B, T, 1), float("inf"))
    return torch.stack(chain, dim=1)


@torch.no_grad()
def emission_regions(tree: dict, mask: torch.Tensor, fraction: float, max_regions: int, pt_cap: float,
                     prong_cover_max: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Hidden regions from the precomputed clustering trees (see precompute_trees.py).

    Every subtree of a binary clustering tree covers a contiguous interval of the depth-first order of its leaves, so
    membership, size and disjointness are interval operations.
        tree["pos"]: (B, T) depth-first position of the particle at each chain position
        tree["lo"], tree["hi"]: (B, K) the subtree of each internal node is [lo, hi) in depth-first positions
            (lo = -1 for padding)
        tree["pt_share"]: (B, K) subtree pT / jet pT
        tree["cover0"], tree["cover1"]: (B, K) fraction of the pT of each of the two leading subjets in the subtree
    fraction: hidden particles per jet as a fraction of its particles (the budget of all regions together).

    Returns the chain positions of each region, (M, B, L), and their mask (M, B, L); M = max_regions, unused regions
    are fully masked, masked entries point to chain position 0.
    """
    B, T = mask.shape
    device = mask.device
    M = max_regions
    n = mask.sum(dim=1)
    budget = torch.clamp(n.float() * fraction, min=1.0)

    lo, hi = tree["lo"].long(), tree["hi"].long()
    share, cover0, cover1 = tree["pt_share"].float(), tree["cover0"].float(), tree["cover1"].float()
    K = lo.shape[1]
    valid_node = lo >= 0
    node_ok = valid_node & (share <= pt_cap) & (cover0 <= prong_cover_max) & (cover1 <= prong_cover_max)

    # random visit order per jet, padding nodes last
    order = torch.rand(B, K, device=device).masked_fill(~valid_node, 2.0).argsort(dim=1)

    used = torch.zeros(B, T, dtype=torch.bool, device=device)  # over depth-first positions
    n_used = torch.zeros(B, device=device)
    n_reg = torch.zeros(B, dtype=torch.long, device=device)
    acc_lo = torch.full((M, B), -1, dtype=torch.long, device=device)
    acc_hi = torch.full((M, B), -1, dtype=torch.long, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)

    for k in range(K):
        # once every 16 candidates (one host sync), stop when no jet can take another region
        if k % 16 == 0 and k > 0 and not bool(((n_used < budget) & (n_reg < M)).any()):
            break
        cand = order[:, k].unsqueeze(1)
        c_lo, c_hi = lo.gather(1, cand).squeeze(1), hi.gather(1, cand).squeeze(1)
        size = (c_hi - c_lo).float()
        # overlap with the positions already hidden, from a cumulative sum
        cum = F.pad(used.float().cumsum(dim=1), (1, 0))
        overlap = cum.gather(1, c_hi.clamp(min=0, max=T).unsqueeze(1)).squeeze(1) \
            - cum.gather(1, c_lo.clamp(min=0, max=T).unsqueeze(1)).squeeze(1)
        ok = node_ok.gather(1, cand).squeeze(1) & (overlap == 0) & (n_used < budget) \
            & (n_used + size <= 1.3 * budget) & (n_reg < M)

        used |= (pos >= c_lo.unsqueeze(1)) & (pos < c_hi.unsqueeze(1)) & ok.unsqueeze(1)
        slot = n_reg.clamp(max=M - 1).unsqueeze(0)  # (1, B): the region row this jet fills next
        acc_lo.scatter_(0, slot, torch.where(ok, c_lo, acc_lo.gather(0, slot).squeeze(0)).unsqueeze(0))
        acc_hi.scatter_(0, slot, torch.where(ok, c_hi, acc_hi.gather(0, slot).squeeze(0)).unsqueeze(0))
        n_used += size * ok
        n_reg += ok.long()

    # A jet without an accepted region hides its smallest subtree within the pT cap, ignoring the budget and the prong
    # limit, or its first min(2, n) depth-first positions if no subtree qualifies.
    empty = n_reg == 0
    sizes = (hi - lo).float().masked_fill(~(valid_node & (share <= pt_cap)), float("inf"))
    best = sizes.argmin(dim=1, keepdim=True)
    has_any = torch.isfinite(sizes.gather(1, best)).squeeze(1)
    f_lo = torch.where(has_any, lo.gather(1, best).squeeze(1), torch.zeros_like(n))
    f_hi = torch.where(has_any, hi.gather(1, best).squeeze(1), torch.minimum(torch.full_like(n, 2), n))
    acc_lo[0] = torch.where(empty, f_lo, acc_lo[0])
    acc_hi[0] = torch.where(empty, f_hi, acc_hi[0])

    # depth-first position -> chain position (padded chain positions parked in a spill column)
    dfs_to_chain = torch.zeros(B, T + 1, dtype=torch.long, device=device)
    park = torch.where(mask, tree["pos"].long().clamp(min=0, max=T - 1), torch.full((B, T), T, dtype=torch.long,
                                                                                   device=device))
    dfs_to_chain.scatter_(1, park, pos.expand(B, T))
    dfs_to_chain = dfs_to_chain[:, :T]

    L = int((acc_hi - acc_lo).clamp(min=1).max())
    offs = torch.arange(L, device=device).view(1, 1, L)
    region_mask = (offs < (acc_hi - acc_lo).unsqueeze(-1)) & (acc_lo.unsqueeze(-1) >= 0)
    chain_pos = dfs_to_chain.unsqueeze(0).expand(M, -1, -1).gather(2, (acc_lo.unsqueeze(-1) + offs).clamp(min=0, max=T - 1))
    return chain_pos * region_mask, region_mask


@torch.no_grad()
def visible_window(hidden_pos: torch.Tensor, hidden_mask: torch.Tensor, mask: torch.Tensor,
                   fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The visible particles: a window of ``fraction`` of the particles that are not hidden, contiguous along the chain
    once the hidden ones are removed. hidden_pos, hidden_mask (M, B, L); mask (B, T).
    Returns chain positions (B, V) and their mask (B, V)."""
    B, T = mask.shape
    device = mask.device
    flat_pos = hidden_pos.permute(1, 0, 2).reshape(B, -1)
    flat_mask = hidden_mask.permute(1, 0, 2).reshape(B, -1)
    hidden = torch.zeros(B, T, dtype=torch.long, device=device).scatter_add_(1, flat_pos, flat_mask.long()) > 0
    rest = mask & ~hidden

    # the remaining chain positions in order, padded with -1
    sizes = rest.sum(dim=1)
    width = int(sizes.max())
    candidates = torch.sort((~rest).int(), dim=1, stable=True).indices[:, :width]
    candidates = candidates.masked_fill(torch.arange(width, device=device).unsqueeze(0) >= sizes.unsqueeze(1), -1)

    count = (sizes.float() * fraction).long()
    count = torch.where(sizes == 0, torch.zeros_like(count), torch.clamp(count, min=1))
    count = torch.minimum(count, sizes)
    V = int(count.max())
    start = torch.floor(torch.rand(B, device=device) * (torch.clamp(sizes - count, min=0) + 1).float()).long()
    offs = torch.arange(V, device=device).unsqueeze(0).expand(B, -1)
    window_mask = offs < count.unsqueeze(1)
    idx = torch.clamp(start.unsqueeze(1) + offs * window_mask, max=width - 1)
    return candidates.gather(1, idx), window_mask


def rank_queries(target_rank: torch.Tensor) -> torch.Tensor:
    """Dense rank of each entry of target_rank (M, B, L) among all entries of its jet (over M and L): the index of the
    rank query of each hidden particle. Masked entries take part in the ranking with the pT rank of the particle at
    chain position 0, as in the training of the released networks."""
    M, B, L = target_rank.shape
    x = target_rank.permute(1, 0, 2).reshape(B, M * L)
    x_sorted, perm = torch.sort(x, dim=1)
    is_new = torch.ones_like(x_sorted)
    is_new[:, 1:] = (x_sorted[:, 1:] != x_sorted[:, :-1]).long()
    ranks = torch.empty_like(x_sorted).scatter_(1, perm, torch.cumsum(is_new, dim=1) - 1)
    return ranks.view(B, M, L).permute(1, 0, 2)
