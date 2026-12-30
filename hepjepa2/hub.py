"""Released networks and how to load them.

Every network is one ``.safetensors`` file whose metadata holds its ``Config`` (key ``config``, JSON) and its kind
(``encoder`` or ``tagger``). ``load`` accepts a released name or a path to such a file. For a released name it uses
the file in the local weights folder if there is one, and otherwise downloads it from the Hugging Face Hub (and caches
it; set ``HF_HUB_OFFLINE=1`` to use only the cache).
"""
from __future__ import annotations

import dataclasses
import json
import os

import torch

from .model import Config, HepJepa2, HepJepa2Tagger, LinearProbe

# name -> (file name, description). Inputs: "full" = 17 columns (kinematics + particle features), "kin" = 7 kinematic
# columns, "mass" = 18 columns (with particle masses); max_particles is the number of particles the network was
# trained with (make_inputs(..., max_particles=...)).
MODELS = {
    # pretrained encoders (frozen features; each file also holds the linear probe trained on 100M JetClass jets)
    "hepjepa2-S": ("hepjepa2-S.safetensors", "128 wide, 8 blocks; linear probe 80.21%"),
    "hepjepa2-S-distilled": ("hepjepa2-S-distilled.safetensors", "S distilled from W; linear probe 80.81%"),
    "hepjepa2-W": ("hepjepa2-W.safetensors", "512 wide, 8 blocks; linear probe 81.84%"),
    "hepjepa2-D": ("hepjepa2-D.safetensors", "256 wide, 16 blocks; linear probe 82.17%"),
    "hepjepa2-S-mass": ("hepjepa2-S-mass.safetensors", "S pretrained with particle masses; linear probe 80.45%"),
    "hepjepa2-W-mass": ("hepjepa2-W-mass.safetensors", "W pretrained with particle masses; linear probe 82.25%"),
    # kinematics-only encoders (four-momenta only), distilled from each encoder without labels
    "hepjepa2-S-kin": ("hepjepa2-S-kin.safetensors", "kinematics-only encoder distilled from S"),
    "hepjepa2-S-distilled-kin": ("hepjepa2-S-distilled-kin.safetensors", "kinematics-only, from S-distilled"),
    "hepjepa2-W-kin": ("hepjepa2-W-kin.safetensors", "kinematics-only encoder distilled from W"),
    "hepjepa2-D-kin": ("hepjepa2-D-kin.safetensors", "kinematics-only encoder distilled from D"),
    # JetClass taggers fine-tuned on 100M jets (128 particles per jet)
    "hepjepa2-S-jetclass": ("hepjepa2-S-jetclass.safetensors", "85.31% test accuracy, without masses"),
    "hepjepa2-S-distilled-jetclass": ("hepjepa2-S-distilled-jetclass.safetensors", "85.33%, without masses"),
    "hepjepa2-W-jetclass": ("hepjepa2-W-jetclass.safetensors", "85.61%, without masses"),
    "hepjepa2-D-jetclass": ("hepjepa2-D-jetclass.safetensors", "85.62%, without masses"),
    "hepjepa2-S-jetclass-mass": ("hepjepa2-S-jetclass-mass.safetensors", "86.17%, with masses"),
    "hepjepa2-S-distilled-jetclass-mass": ("hepjepa2-S-distilled-jetclass-mass.safetensors", "86.18%, with masses"),
    "hepjepa2-W-jetclass-mass": ("hepjepa2-W-jetclass-mass.safetensors", "86.51%, with masses"),
    "hepjepa2-D-jetclass-mass": ("hepjepa2-D-jetclass-mass.safetensors", "86.57%, with masses"),
}

WEIGHTS_DIR = os.environ.get("HEPJEPA2_WEIGHTS", os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights"))
# Hugging Face Hub repository holding all weight files (one repository, one file per network). Pin a revision (a tag
# such as "v0.1.0" or a commit hash) for reproducible results.
HF_REPO = os.environ.get("HEPJEPA2_HF_REPO", "jaibrdhn/hep-jepa2")
HF_REVISION = os.environ.get("HEPJEPA2_HF_REVISION", None)


def list_models() -> dict:
    return {k: v[1] for k, v in MODELS.items()}


def _resolve(name_or_path: str, weights_dir: str | None, repo_id: str | None, revision: str | None) -> str:
    if os.path.isfile(name_or_path):
        return name_or_path
    if name_or_path not in MODELS:
        raise KeyError(f"unknown network {name_or_path!r}; released: {', '.join(MODELS)}")
    filename = MODELS[name_or_path][0]
    local = os.path.join(weights_dir or WEIGHTS_DIR, filename)
    if os.path.isfile(local):
        return local
    if weights_dir is not None:
        raise FileNotFoundError(f"{local} not found")
    repo_id = repo_id or HF_REPO
    if repo_id.startswith("ORG/"):
        raise FileNotFoundError(f"{local} not found, and no Hugging Face repository is configured "
                                "(set HEPJEPA2_HF_REPO or pass repo_id)")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("downloading the weights needs huggingface_hub (pip install huggingface_hub)") from e
    path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision or HF_REVISION)
    # The Hugging Face Hub counts a model's downloads from the requests for its config.json (on its servers; nothing
    # else is sent). Fetch it too, so that each load from the Hub is counted. It is not needed to load the network,
    # so any failure (offline, an older revision without it) is ignored.
    try:
        hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision or HF_REVISION)
    except Exception:
        pass
    return path


def load(name_or_path: str, weights_dir: str | None = None, device: str | torch.device = "cpu",
         repo_id: str | None = None, revision: str | None = None):
    """Load a released network in eval mode: a HepJepa2 (encoder) or a HepJepa2Tagger (fine-tuned tagger).

    name_or_path: a released name (see list_models()) or the path of a weight file.
    weights_dir: look for the file only in this folder (no download).
    repo_id, revision: the Hugging Face repository and revision to download from (default HF_REPO, HF_REVISION).
    """
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = _resolve(name_or_path, weights_dir, repo_id, revision)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
    cfg = json.loads(meta["config"])
    config = Config(**{k: v for k, v in cfg.items() if k in {f.name for f in dataclasses.fields(Config)}})
    state = load_file(path)
    if meta["kind"] == "tagger":
        model = HepJepa2Tagger(config)
    else:
        model = HepJepa2(config)
        if any(k.startswith("probe.") for k in state):
            model.probe = LinearProbe(state["probe.linear.weight"].shape[1], state["probe.linear.weight"].shape[0])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def save(model, path: str, kind: str):
    """Write a network as a released weight file (used by the export script)."""
    from safetensors.torch import save_file

    meta = {"config": json.dumps(dataclasses.asdict(model.config)), "kind": kind, "format": "hepjepa2-v1"}
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path, metadata=meta)
