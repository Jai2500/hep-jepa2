"""An endless stream of JetClass training jets with their C/A clustering trees.

The ROOT files are interleaved by class (file 0 of each of the ten classes, then file 1, ...) and read in chunks of
``files_per_chunk`` files (one file per class by default). The jets of a chunk are shuffled with a permutation seeded
by (seed, chunk number); every data-loader worker of every rank computes the same permutation and keeps its own stride
of it, so the processes need no communication, together they read every jet once per pass, and each holds one shard of
a chunk while the next one is read in the background. After a pass over the files the chunk order is reshuffled.

Inputs are made by ``hepjepa2.make_inputs`` (80 particles, 17 or 18 features), the trees are the ``<stem>_catree.npz``
files written by ``precompute_trees.py`` next to each ROOT file.
"""
from __future__ import annotations

import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from hepjepa2.features import make_inputs, read_jetclass

# file-name prefixes of the ten JetClass classes, in the order in which the files are interleaved
CLASS_PREFIXES = ["ZJets", "ZTo", "WTo", "TTBar_", "TTBarLep", "HToBB", "HToCC", "HToGG", "HToWW2Q1L", "HToWW4Q"]


def interleaved_files(directory: str) -> list[str]:
    per_class = []
    for prefix in CLASS_PREFIXES:
        files = glob.glob(os.path.join(directory, f"{prefix}*.root"))
        per_class.append(sorted(files, key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[-1])))
    if not per_class[0] or len({len(f) for f in per_class}) != 1:
        raise ValueError(f"{directory}: expected the same number of ROOT files for each of the classes {CLASS_PREFIXES}")
    return [f for group in zip(*per_class) for f in group]


def num_entries(path: str) -> int:
    import uproot
    with uproot.open(path) as f:
        tree = f[[k.split(";")[0] for k, v in f.items() if getattr(v, "classname", "") == "TTree"][0]]
        return tree.num_entries


class JetClassTrees(IterableDataset):
    """Yields batches (feats (B, N, F) float32, mask (B, N) bool, tree (B, N, 6) float32) as numpy arrays; use it with
    ``DataLoader(dataset, batch_size=None, num_workers=...)``. The batch sequence of a rank depends on (seed, world size,
    number of workers, batch size) only. ``skip_batches``: batches of this rank already consumed (to resume a run)."""

    def __init__(self, directory: str, batch_size: int, seed: int = 50, files_per_chunk: int = 10,
                 max_particles: int = 80, masses: bool = False, tree_suffix: str = "catree", rank: int = 0,
                 world_size: int = 1, skip_batches: int = 0):
        super().__init__()
        self.files = interleaved_files(directory)
        self.batch_size, self.seed = batch_size, seed
        self.files_per_chunk, self.max_particles, self.masses = files_per_chunk, max_particles, masses
        self.tree_suffix, self.rank, self.world_size = tree_suffix, rank, world_size
        self.skip_batches = skip_batches
        missing = [f for f in self.files if not os.path.exists(self._tree_path(f))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} tree files missing, e.g. {self._tree_path(missing[0])}: run "
                                    "precompute_trees.py on this directory first")

    def _tree_path(self, root_file: str) -> str:
        return root_file[:-len(".root")] + f"_{self.tree_suffix}.npz"

    def _chunks(self):
        """(chunk seed, files) of every chunk, forever."""
        chunks = [tuple(self.files[i:i + self.files_per_chunk]) for i in range(0, len(self.files), self.files_per_chunk)]
        k, i = 0, 0
        while True:
            seed = (self.seed + 7919 * k) % (2 ** 31 - 1)
            if i == len(chunks):  # a pass is over: reshuffle the chunk order
                np.random.default_rng(seed).shuffle(chunks)
                i = 0
            yield seed, chunks[i]
            k, i = k + 1, i + 1

    def _shard(self, files, seed, shard, n_shards, counts):
        """This process's jets of a chunk, in the order of the chunk's permutation."""
        offsets = np.concatenate([[0], np.cumsum(counts)])
        mine = np.random.default_rng(seed).permutation(int(offsets[-1]))[shard::n_shards]
        n, F = len(mine), (18 if self.masses else 17)
        feats = np.empty((n, self.max_particles, F), np.float32)
        mask = np.empty((n, self.max_particles), bool)
        tree = np.empty((n, self.max_particles, 6), np.float32)
        for f, lo, hi in zip(files, offsets[:-1], offsets[1:]):
            sel = np.nonzero((mine >= lo) & (mine < hi))[0]
            if len(sel) == 0:
                continue
            jets = mine[sel] - lo
            p4, pf, _ = read_jetclass(f, max_particles=self.max_particles)
            p4, pf = p4[jets], pf[jets]
            feats[sel], mask[sel] = make_inputs(p4, pf, self.max_particles, masses=self.masses)
            t = np.load(self._tree_path(f))["tree"]
            if t.shape[1:] != (self.max_particles, 6) or len(t) != hi - lo:
                raise ValueError(f"{self._tree_path(f)}: shape {t.shape} does not match {f}")
            t = t[jets].astype(np.float32)
            # The tree rows follow the file's particle order, make_inputs orders by decreasing pT. JetClass files are
            # pT-ordered (then this is the identity), but keep the particle column aligned if a file is not.
            order = np.argsort(-np.hypot(p4[..., 1], p4[..., 2]), axis=1, kind="stable")
            if (order != np.arange(self.max_particles)).any():
                t[..., 0] = np.take_along_axis(t[..., 0], order, axis=1)
            tree[sel] = t
        return feats, mask, tree

    def __iter__(self):
        info = get_worker_info()
        worker, n_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        # The data loader takes the batches from its workers in turn, starting with worker 0. When resuming after
        # skip_batches batches, worker 0 takes the role of the worker whose batch is next.
        role = (worker + self.skip_batches) % n_workers
        shard, n_shards = self.rank * n_workers + role, self.world_size * n_workers
        B = self.batch_size
        skip = max(0, (self.skip_batches - role + n_workers - 1) // n_workers) * B  # batches this role already made
        counts_cache = {}

        def counts(files):
            for f in files:
                if f not in counts_cache:
                    counts_cache[f] = num_entries(f)
            return [counts_cache[f] for f in files]

        chunks = self._chunks()
        seed, files = next(chunks)
        c = counts(files)
        while skip >= len(range(shard, sum(c), n_shards)):  # skip whole chunks without reading them
            skip -= len(range(shard, sum(c), n_shards))
            seed, files = next(chunks)
            c = counts(files)

        pool = ThreadPoolExecutor(max_workers=1)
        current = pool.submit(self._shard, files, seed, shard, n_shards, c)
        parts, have = [], 0
        while True:
            seed, files = next(chunks)
            upcoming = pool.submit(self._shard, files, seed, shard, n_shards, counts(files))
            data = current.result()
            i, n = skip, len(data[0])
            skip = 0
            while i < n:  # batches run across chunk boundaries
                j = min(n, i + B - have)
                parts.append(tuple(a[i:j] for a in data))
                have, i = have + j - i, j
                if have == B:
                    yield tuple(np.concatenate(a) if len(parts) > 1 else a[0] for a in zip(*parts))
                    parts, have = [], 0
            current = upcoming
