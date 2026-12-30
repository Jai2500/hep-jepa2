"""Precompute the Cambridge/Aachen clustering trees that emission masking hides subtrees of.

For every JetClass ROOT file of a directory this writes ``<stem>_catree.npz`` next to it (or into --out-dir), holding
one float16 array ``tree`` of shape (n_jets, 80, 6) whose rows follow the file's particle order (the first 80
particles; JetClass orders them by decreasing pT):

    column 0, row r: depth-first position of particle r among the leaves of the clustering tree (-1: padding)
    columns 1-5, row r: internal node r of the tree (-1: padding)
        1, 2: the node's subtree covers the depth-first positions [lo, hi)
        3:    subtree pT / jet pT
        4, 5: fraction of the pT of the leading and of the second subjet that lies in the subtree

The tree clusters the particles with C/A and R = 0.8 in (d_eta, d_phi) relative to the jet axis (part_deta,
part_dphi); a jet whose particles form several C/A jets gets their trees one after the other, in decreasing pT. The
subjets are the inclusive C/A jets of R = 0.2 of the particle four-momenta, ordered by pT. Needs fastjet, uproot and
awkward. A file of 100k jets takes about two minutes on one core (the 1000 training files: about 30 core-hours), so
use --workers or shard the files over jobs with --start/--end:

    python training/precompute_trees.py data/JetClass/train_100M --workers 32
    python training/precompute_trees.py data/JetClass/val_5M --start 0 --end 50
"""
from __future__ import annotations

import argparse
import glob
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TREE_RADIUS, SUBJET_RADIUS = 0.8, 0.2


def leading_subjets(px, py, pz, e, fj):
    """Index of the pT-ordered C/A R = 0.2 subjet of each particle (-1 beyond the 20 hardest subjets)."""
    ids = np.full(len(px), -1, dtype=np.int64)
    valid = np.nonzero((px != 0) | (py != 0) | (pz != 0))[0]
    if len(valid) == 0:
        return ids
    try:
        parts = []
        for i, k in enumerate(valid):
            pj = fj.PseudoJet(float(px[k]), float(py[k]), float(pz[k]), float(e[k]))
            pj.set_user_index(i)
            parts.append(pj)
        cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.cambridge_algorithm, SUBJET_RADIUS))
        subjets = sorted(cs.inclusive_jets(), key=lambda sj: sj.pt(), reverse=True)
    except Exception:  # a jet that fastjet cannot cluster has no subjets (its prong limits are not applied)
        return ids
    for s, sj in enumerate(subjets[:20]):
        for i in sorted(c.user_index() for c in sj.constituents()):
            ids[valid[i]] = s
    return ids


def jet_tree(eta, phi, pt, subjet, n, fj):
    """Depth-first leaf positions (n,) and the internal nodes [(lo, hi, pT share, cover0, cover1)] of a jet whose valid
    particles are its first n rows."""
    parts = []
    for i in range(n):
        pj = fj.PseudoJet(pt[i] * math.cos(phi[i]), pt[i] * math.sin(phi[i]), pt[i] * math.sinh(eta[i]),
                          pt[i] * math.cosh(eta[i]))
        pj.set_user_index(i)
        parts.append(pj)
    cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.cambridge_algorithm, TREE_RADIUS))
    jet_pt = float(pt[:n].sum())
    prong_pt = [float(pt[:n][subjet[:n] == p].sum()) for p in (0, 1)]
    pos = np.full(n, -1, dtype=np.int64)
    nodes = []
    counter = [0]

    def walk(node):
        p1, p2 = fj.PseudoJet(), fj.PseudoJet()
        if not node.has_parents(p1, p2):
            i = node.user_index()
            pos[i] = counter[0]
            counter[0] += 1
            return pos[i], pos[i] + 1
        l1, h1 = walk(p1)
        l2, h2 = walk(p2)
        idx = np.array([c.user_index() for c in node.constituents()])
        cover = [float(pt[idx[subjet[idx] == p]].sum()) / prong_pt[p] if prong_pt[p] > 0 else 0.0 for p in (0, 1)]
        nodes.append((min(l1, l2), max(h1, h2), float(pt[idx].sum()) / jet_pt, cover[0], cover[1]))
        return min(l1, l2), max(h1, h2)

    for jet in fj.sorted_by_pt(cs.inclusive_jets()):
        walk(jet)
    return pos, nodes


def process_file(root_path: str, out_dir: str | None, max_particles: int, max_jets: int | None) -> str:
    import awkward as ak
    import fastjet as fj
    import uproot

    out = os.path.join(out_dir or os.path.dirname(root_path),
                       os.path.basename(root_path)[:-len(".root")] + "_catree.npz")
    if os.path.exists(out):
        return f"exists: {out}"
    with uproot.open(root_path) as f:
        tree = f[[k.split(";")[0] for k, v in f.items() if getattr(v, "classname", "") == "TTree"][0]]
        arr = tree.arrays(["part_px", "part_py", "part_pz", "part_energy", "part_deta", "part_dphi"], entry_stop=max_jets)
    px, py, pz, e, deta, dphi = (
        ak.to_numpy(ak.fill_none(ak.pad_none(arr[b], max_particles, clip=True), 0.0)).astype(np.float64)
        for b in ["part_px", "part_py", "part_pz", "part_energy", "part_deta", "part_dphi"])
    pt = np.hypot(px, py)
    packed = np.full((len(pt), max_particles, 6), -1.0, dtype=np.float16)
    for j in range(len(pt)):
        n = int((pt[j] > 0).sum())
        if n == 0:
            continue
        subjet = leading_subjets(px[j], py[j], pz[j], e[j], fj)
        pos, nodes = jet_tree(deta[j], dphi[j], pt[j], subjet, n, fj)
        packed[j, :n, 0] = pos
        for r, node in enumerate(nodes):
            packed[j, r, 1:] = node
    np.savez_compressed(out, tree=packed, alg="cambridge", radius=TREE_RADIUS)
    return f"wrote {out}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--out-dir", default=None, help="write the trees here instead of next to the ROOT files")
    ap.add_argument("--workers", type=int, default=1, help="files processed in parallel")
    ap.add_argument("--start", type=int, default=0, help="first file (sorted by name)")
    ap.add_argument("--end", type=int, default=None, help="one past the last file")
    ap.add_argument("--max-particles", type=int, default=80)
    ap.add_argument("--max-jets", type=int, default=None, help="only the first jets of each file (for a quick test)")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.root")))[args.start:args.end]
    if not files:
        raise SystemExit(f"no ROOT files in {args.data_dir}")
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    job = [(f, args.out_dir, args.max_particles, args.max_jets) for f in files]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            for msg in pool.map(process_file, *zip(*job)):
                print(msg, flush=True)
    else:
        for j in job:
            print(process_file(*j), flush=True)


if __name__ == "__main__":
    main()
