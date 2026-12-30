"""Self-contained tests (no weight files needed): shapes, padding invariance, input conventions.

    pytest tests/
"""
import numpy as np
import torch

import hepjepa2
from hepjepa2.model import Config, HepJepa2, HepJepa2Tagger, pair_features


def toy_jets(n_jets=6, n_particles=50, seed=0):
    rng = np.random.default_rng(seed)
    pt = rng.exponential(20.0, (n_jets, n_particles)) + 0.5
    eta = rng.normal(0.3, 0.2, (n_jets, n_particles))
    phi = rng.normal(-3.0, 0.2, (n_jets, n_particles))  # around the phi = +-pi boundary
    p4 = np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1)
    for j in range(n_jets):  # different multiplicities
        p4[j, rng.integers(5, n_particles):] = 0
    pf = np.zeros((n_jets, n_particles, 10), np.float32)
    pf[..., 0] = rng.choice([-1, 0, 1], (n_jets, n_particles))
    pf[..., 6:8] = rng.normal(0, 0.1, (n_jets, n_particles, 2))
    return p4, pf


def test_inputs_shapes_and_conventions():
    p4, pf = toy_jets()
    feats, mask = hepjepa2.make_inputs(p4, pf, max_particles=80)
    assert feats.shape == (6, 80, 17) and feats.dtype == np.float32 and mask.shape == (6, 80)
    assert (feats[~mask] == 0).all()
    assert np.abs(feats[..., :2]).max() <= 0.8 + 1e-6
    # pT-ordered, padding at the end
    pt = np.exp(feats[..., 2]) * mask
    assert (np.diff(pt, axis=1) <= 1e-4).all()
    assert (mask[:, :-1] | ~mask[:, 1:]).all()
    kin, _ = hepjepa2.make_inputs(p4, None, max_particles=128)
    assert kin.shape == (6, 128, 7)
    m, _ = hepjepa2.make_inputs(p4, pf, max_particles=128, masses=True)
    assert m.shape == (6, 128, 18)


def test_pair_features_symmetric_and_masked():
    p4, pf = toy_jets()
    feats, mask = hepjepa2.make_inputs(p4, pf, max_particles=60)
    x = torch.from_numpy(feats)
    p = torch.stack([x[..., 0], x[..., 1], x[..., 2].exp() * torch.from_numpy(mask), x[..., 3].exp()], -1)
    pf_ = pair_features(p)
    assert pf_.shape == (6, 60, 60, 4)
    assert torch.allclose(pf_, pf_.transpose(1, 2), atol=1e-6)
    assert (pf_.diagonal(dim1=1, dim2=2) == 0).all()


def _random_model(cls, **kw):
    torch.manual_seed(0)
    model = cls(Config(dim=64, depth=4, heads=4, **kw))
    for p in model.parameters():  # non-trivial weights everywhere (the pair-bias MLP included)
        torch.nn.init.normal_(p, std=0.05)
    return model.eval()


def test_encoder_padding_invariance():
    p4, pf = toy_jets()
    model = _random_model(HepJepa2, qk_norm=True)
    a, ma = hepjepa2.make_inputs(p4, pf, max_particles=50)
    b, mb = hepjepa2.make_inputs(p4, pf, max_particles=128)  # same jets, more padding
    xa = model.embed(torch.from_numpy(a), torch.from_numpy(ma))
    xb = model.embed(torch.from_numpy(b), torch.from_numpy(mb))
    assert xa.shape == (6, 2 * 4 * 64)
    assert torch.allclose(xa, xb, atol=1e-5)


def test_tagger_batch_independence():
    p4, pf = toy_jets()
    model = _random_model(HepJepa2Tagger, num_classes=10)
    feats, mask = hepjepa2.make_inputs(p4, pf, max_particles=128)
    f, m = torch.from_numpy(feats), torch.from_numpy(mask)
    full = model(f, m)
    single = torch.cat([model(f[i:i + 1], m[i:i + 1]) for i in range(len(f))])
    assert full.shape == (6, 10)
    assert torch.allclose(full, single, atol=1e-5)


def test_load_downloads_from_the_hub(tmp_path, monkeypatch):
    """A released name not found locally is fetched with huggingface_hub.hf_hub_download (mocked here)."""
    import huggingface_hub

    from hepjepa2 import hub

    model = _random_model(HepJepa2)
    path = tmp_path / "hepjepa2-S.safetensors"
    hub.save(model, str(path), "encoder")
    calls = []

    def fake_download(repo_id, filename, revision=None):
        calls.append((repo_id, filename, revision))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(hub, "WEIGHTS_DIR", str(tmp_path / "empty"))
    loaded = hepjepa2.load("hepjepa2-S", repo_id="someone/hepjepa2", revision="v0.1.0")
    # the weight file, then config.json, which the Hub uses to count downloads
    assert calls == [("someone/hepjepa2", "hepjepa2-S.safetensors", "v0.1.0"), ("someone/hepjepa2", "config.json", "v0.1.0")]
    for (k, a), b in zip(model.state_dict().items(), loaded.state_dict().values()):
        assert torch.equal(a, b), k


def test_download_count_request_never_breaks_loading(tmp_path, monkeypatch):
    """If config.json cannot be fetched (offline, older revision), the network still loads."""
    import huggingface_hub

    from hepjepa2 import hub

    path = tmp_path / "hepjepa2-S.safetensors"
    hub.save(_random_model(HepJepa2), str(path), "encoder")

    def fake_download(repo_id, filename, revision=None):
        if filename == "config.json":
            raise OSError("offline")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(hub, "WEIGHTS_DIR", str(tmp_path / "empty"))
    assert isinstance(hepjepa2.load("hepjepa2-S", repo_id="someone/hepjepa2"), HepJepa2)


def test_load_without_repository_fails_clearly(tmp_path, monkeypatch):
    import pytest

    from hepjepa2 import hub

    monkeypatch.setattr(hub, "WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(hub, "HF_REPO", "ORG/hepjepa2")
    with pytest.raises(FileNotFoundError, match="HEPJEPA2_HF_REPO"):
        hepjepa2.load("hepjepa2-D")


def test_float16_autocast_runs():
    """The networks run under float16 autocast (on a GPU) and agree with float32."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    p4, pf = toy_jets()
    model = _random_model(HepJepa2Tagger, num_classes=10).cuda()
    feats, mask = hepjepa2.make_inputs(p4, pf, max_particles=128)
    f, m = torch.from_numpy(feats).cuda(), torch.from_numpy(mask).cuda()
    ref = model(f, m)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(f, m)
        x = model.backbone.embed(f, m)
    assert torch.isfinite(out).all() and torch.isfinite(x).all()
    assert torch.allclose(out.float(), ref, atol=5e-2)
