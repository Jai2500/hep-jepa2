"""Jet features from four-momenta alone, with a kinematics-only encoder.

The kinematics-only encoders were distilled from the pretrained encoders on unlabeled JetClass jets: they read only
the 7 kinematic features and reproduce the full encoder's hidden states. Use them for datasets without particle
identification or track parameters (for example the top-tagging reference dataset or the LHC Olympics).

    python examples/four_momenta_only.py
"""
import numpy as np
import torch

import hepjepa2

rng = np.random.default_rng(0)
n_jets, n_particles = 4, 40
# toy jets around eta = 0, phi = 0: (E, px, py, pz) in GeV, massless particles; replace by your own
pt = rng.exponential(20.0, (n_jets, n_particles)) + 1.0
eta = rng.normal(0.0, 0.2, (n_jets, n_particles))
phi = rng.normal(0.0, 0.2, (n_jets, n_particles))
p4 = np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=-1)

encoder = hepjepa2.load("hepjepa2-D-kin")
feats, mask = hepjepa2.make_inputs(p4, None, max_particles=128)  # 7 kinematic columns
x = encoder.embed(torch.from_numpy(feats), torch.from_numpy(mask))
print("jet features", tuple(x.shape))
