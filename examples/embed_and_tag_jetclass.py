"""Frozen features, linear-probe predictions and fine-tuned tagger predictions on a JetClass file.

    python examples/embed_and_tag_jetclass.py path/to/HToBB_120.root [n_jets]

Needs uproot and awkward to read the ROOT file, and the weight files (see the README).
"""
import sys

import torch

import hepjepa2

path = sys.argv[1]
n_jets = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
dev = "cuda" if torch.cuda.is_available() else "cpu"

p4, particle_features, labels = hepjepa2.read_jetclass(path, max_particles=128, n_jets=n_jets)

# 1. A frozen pretrained encoder: jet features and the linear probe trained on them (80 particles per jet).
encoder = hepjepa2.load("hepjepa2-D", device=dev)
feats, mask = hepjepa2.make_inputs(p4, particle_features, max_particles=80)
feats, mask = torch.from_numpy(feats).to(dev), torch.from_numpy(mask).to(dev)
x = encoder.embed(feats, mask)  # (n_jets, 2 * 4 * 256): max and mean over particles of the last 4 blocks
probe = encoder.predict_proba(feats, mask)
print("jet features", tuple(x.shape))
print("linear probe accuracy", (probe.argmax(-1).cpu() == torch.from_numpy(labels)).float().mean().item())

# Per-particle embeddings of the last block (after the final LayerNorm), e.g. for particle-level tasks.
out = encoder(feats, mask)
print("particle embeddings", tuple(out.tokens.shape), "valid particles", int(out.mask.sum()))

# 2. A fine-tuned JetClass tagger trained with particle masses (128 particles per jet, inputs with masses).
tagger = hepjepa2.load("hepjepa2-D-jetclass-mass", device=dev)
feats, mask = hepjepa2.make_inputs(p4, particle_features, max_particles=128, masses=True)
prob = torch.cat([tagger.predict_proba(torch.from_numpy(feats[i:i + 500]).to(dev),
                                       torch.from_numpy(mask[i:i + 500]).to(dev)).cpu()
                  for i in range(0, len(feats), 500)])
print("tagger accuracy", (prob.argmax(-1) == torch.from_numpy(labels)).float().mean().item())
print("classes", hepjepa2.JETCLASS_LABELS)
