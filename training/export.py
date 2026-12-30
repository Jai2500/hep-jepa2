"""Write a pretraining checkpoint as a release weight file, loadable with hepjepa2.load(path).

    python training/export.py runs/S/last.pt hepjepa2-S-mine.safetensors
    python training/export.py runs/S/last.pt hepjepa2-S-mine-teacher.safetensors --teacher

The released encoders are the students at the end of pretraining. --teacher exports the moving-average teacher
instead (its transformer with the student's particle embedding, which the teacher shares).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hepjepa2.hub import save  # noqa: E402
from hepjepa2.model import HepJepa2  # noqa: E402
from training.model import PretrainConfig  # noqa: E402
from training.train import _typed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--teacher", action="store_true")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = _typed(PretrainConfig, ck["config"]["model"])
    state = ck["model"]
    source = "teacher." if args.teacher else "encoder."
    if not any(k.startswith(source) for k in state):
        raise SystemExit(f"{args.checkpoint} has no {source[:-1]} (a distillation run has no moving-average teacher)")
    weights = {k: v for k, v in state.items() if k.startswith("embedding.")}
    weights.update({"encoder." + k[len(source):]: v for k, v in state.items() if k.startswith(source)})
    which = "teacher" if args.teacher else "student"
    net = HepJepa2(cfg.encoder_config(pretraining_step=ck["step"], weights=which))
    net.load_state_dict(weights, strict=True)
    save(net, args.out, "encoder")
    print(f"step {ck['step']} {which} -> {args.out}: {net.config}")


if __name__ == "__main__":
    main()
