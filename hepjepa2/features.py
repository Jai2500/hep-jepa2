"""Model inputs from particle four-momenta, as in the HEP-JEPA2 training pipeline.

The networks read, for every particle, 7 kinematic features relative to the jet

    d_eta, d_phi, ln pT, ln E, ln(pT / pT_jet), ln(E / E_jet), dR

optionally followed by the 10 particle features of JetClass

    charge, isElectron, isMuon, isPhoton, isChargedHadron, isNeutralHadron, tanh(d0), tanh(dz), d0err, dzerr

and, for the networks trained with particle masses, the mass of each particle as an 18th column (read only by the
pairwise features). The jet is the sum of the kept particles. The particles are ordered by decreasing pT, the
padding is at the end, and d_eta, d_phi are clipped to [-0.8, 0.8]. Units are GeV.

``make_inputs`` reproduces the training pipeline to float32 rounding. ``read_jetclass`` reads a JetClass ROOT file
(needs ``uproot`` and ``awkward``).
"""
from __future__ import annotations

import numpy as np

KINEMATIC_FEATURES = ["d_eta", "d_phi", "log_pt", "log_e", "log_pt_rel", "log_e_rel", "delta_r"]
PARTICLE_FEATURES = ["charge", "is_electron", "is_muon", "is_photon", "is_charged_hadron", "is_neutral_hadron",
                     "d0", "dz", "d0_err", "dz_err"]  # raw values; make_inputs applies tanh to d0 and dz
JETCLASS_BRANCHES = ["part_charge", "part_isElectron", "part_isMuon", "part_isPhoton", "part_isChargedHadron",
                     "part_isNeutralHadron", "part_d0val", "part_dzval", "part_d0err", "part_dzerr"]
JETCLASS_LABELS = ["QCD", "Tbl", "Tbqq", "Wqq", "Zqq", "Hbb", "Hcc", "Hgg", "H4q", "Hqql"]  # class index order

_EPS = np.float32(1e-8)
_LOG_MIN = np.float32(1e-6)
_ANGLE_CLIP = np.float32(0.8)


def _log(x):
    return np.log(np.clip(x, _LOG_MIN, None))


def _pt_eta_phi(px, py, pz):
    pt = np.sqrt(px ** 2 + py ** 2)
    p = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
    eta = np.arctanh(np.clip(pz / (p + _EPS), -1 + _EPS, 1 - _EPS))
    return pt, eta, np.arctan2(py, px)


def make_inputs(p4, particle_features=None, max_particles: int = 80, masses: bool = False):
    """Model inputs for a batch of jets.

    p4: (n_jets, m, 4) particle four-momenta (E, px, py, pz) in GeV; rows with E <= 0 are padding.
    particle_features: (n_jets, m, 10) in the order of PARTICLE_FEATURES (raw d0, dz), or None for the
        kinematics-only encoders.
    max_particles: particles kept per jet (the highest-pT ones): 80 for the pretrained encoders, 128 for the
        fine-tuned JetClass taggers.
    masses: add the particle masses sqrt(E^2 - p^2) as the last column and use massive particle energies, as the
        networks trained with masses expect (needs particle_features).

    Returns feats (n_jets, max_particles, 7, 17 or 18) float32 and mask (n_jets, max_particles) bool.
    """
    p4 = np.asarray(p4)
    if masses and particle_features is None:
        raise ValueError("inputs with masses need the particle features")
    pt = np.hypot(p4[..., 1], p4[..., 2])
    order = np.argsort(-pt, axis=1, kind="stable")[:, :max_particles]
    p4 = np.take_along_axis(p4, order[..., None], 1)
    extra = None
    if particle_features is not None:
        extra = np.take_along_axis(np.asarray(particle_features), order[..., None], 1)
    if p4.shape[1] < max_particles:
        pad = ((0, 0), (0, max_particles - p4.shape[1]), (0, 0))
        p4 = np.pad(p4, pad)
        extra = None if extra is None else np.pad(extra, pad)
    mask = p4[..., 0] > 0
    p4 = p4.astype(np.float32)
    p4[~mask] = 0
    e, px, py, pz = (p4[..., i] for i in range(4))

    # the jet: sum of the kept particles
    jpx, jpy, jpz, je = px.sum(-1), py.sum(-1), pz.sum(-1), e.sum(-1)
    jm = np.sqrt(np.maximum(je ** 2 - jpx ** 2 - jpy ** 2 - jpz ** 2, 0))
    jpt, jeta, jphi = _pt_eta_phi(jpx, jpy, jpz)
    jpt, jeta, jphi, jm = (x.astype(np.float32)[:, None] for x in (jpt, jeta, jphi, jm))
    jet_e = np.sqrt(jm ** 2 + (jpt * np.cosh(jeta)) ** 2)

    cpt, ceta, cphi = _pt_eta_phi(px, py, pz)
    d_eta = ceta - jeta
    d_phi = (cphi - jphi + np.pi) % (2 * np.pi) - np.pi
    log_pt = _log(cpt)
    if masses:
        v = p4.astype(np.float64)
        m = np.sqrt(np.clip(v[..., 0] ** 2 - (v[..., 1:] ** 2).sum(-1), 0.0, None)).astype(np.float32)
        log_e = _log(np.sqrt((cpt * np.cosh(ceta)) ** 2 + m ** 2))
    else:
        log_e = _log(cpt * np.cosh(ceta))
    kin = np.stack([d_eta, d_phi, log_pt, log_e, log_pt - _log(jpt), log_e - _log(jet_e),
                    np.sqrt(d_eta ** 2 + d_phi ** 2)], axis=-1).astype(np.float32)
    kin[~mask] = 0
    cols = [kin]
    if extra is not None:
        extra = extra.astype(np.float32)
        extra[~mask] = 0
        extra[..., 6:8] = np.tanh(extra[..., 6:8])
        cols.append(extra)
    if masses:
        cols.append(m[..., None])
    feats = np.concatenate(cols, axis=-1)
    feats[..., :2] = np.clip(feats[..., :2], -_ANGLE_CLIP, _ANGLE_CLIP)
    return feats, mask


def read_jetclass(path, max_particles: int = 128, n_jets: int | None = None):
    """Read a JetClass ROOT file. Returns p4 (n, max_particles, 4) as (E, px, py, pz), particle features
    (n, max_particles, 10) in the order of PARTICLE_FEATURES, and labels (n,) indexing JETCLASS_LABELS."""
    import awkward as ak
    import uproot

    branches = ["part_energy", "part_px", "part_py", "part_pz"] + JETCLASS_BRANCHES
    with uproot.open(path) as f:
        tree = f[[k.split(";")[0] for k, v in f.items() if getattr(v, "classname", "") == "TTree"][0]]
        arr = tree.arrays(branches + [f"label_{c}" for c in JETCLASS_LABELS], entry_stop=n_jets)
    padded = ak.pad_none(arr[branches], max_particles, clip=True)
    data = np.stack([ak.to_numpy(ak.fill_none(padded[b], 0)).astype(np.float32) for b in branches], axis=-1)
    labels = np.stack([ak.to_numpy(arr[f"label_{c}"]) for c in JETCLASS_LABELS], axis=-1).argmax(-1)
    return data[..., :4], data[..., 4:], labels
