"""Pretrain HEP-JEPA2 on JetClass (plain PyTorch, DDP with torchrun, fp16 mixed precision).

    torchrun --standalone --nproc_per_node 8 -m training.train --config training/configs/S.yaml --out runs/S
    # resume
    torchrun --standalone --nproc_per_node 8 -m training.train --config training/configs/S.yaml --out runs/S --resume
    # override settings: --set train.batch_size=210 train.total_steps=300

Run from the repository root (the folder that holds hepjepa2/ and training/). ``batch_size`` is the global batch,
split over the ranks; the published recipes use 1680 jets per step (8 GPUs x 210) for 238092 steps, four passes over
the 100M JetClass training jets. The run writes ``last.pt`` (every ``save_every`` steps, for resuming) and
``log.jsonl`` to the output folder; ``training/export.py`` turns a checkpoint into a release weight file.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the release root, for hepjepa2

from training.data import JetClassTrees  # noqa: E402
from training.model import HepJepa2Pretraining, PretrainConfig  # noqa: E402

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class TrainConfig:
    data_dir: str = "data/JetClass/train_100M"  # ROOT files with their *_catree.npz trees
    batch_size: int = 1680  # global; per rank batch_size / world size
    total_steps: int = 238092
    max_steps: int | None = None  # stop after this many steps (to split a run over jobs); the schedules span total_steps
    lr: float = 1.0e-3
    min_lr: float = 1.0e-6
    warmup_steps: int = 18000
    weight_decay: float = 0.05  # on every parameter
    betas: tuple[float, float] = (0.9, 0.999)
    grad_clip: float = 2.0  # total gradient norm
    precision: str = "fp16"  # fp16: mixed precision with a gradient scaler, as trained; or fp32
    seed: int = 50
    num_workers: int = 8  # data-loader workers per rank
    files_per_chunk: int = 10
    max_particles: int = 80
    masses: bool = False  # inputs with particle masses (18 columns; set model.pair_mass_column: 17)
    log_every: int = 50
    save_every: int = 500
    keep_every: int = 0  # also keep step_<n>.pt every this many steps (0: only last.pt)


@dataclass
class RunConfig:
    model: PretrainConfig = field(default_factory=PretrainConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _typed(cls, values: dict):
    out = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in values.items():
        if k not in fields:
            raise KeyError(f"unknown setting {cls.__name__}.{k}")
        default = getattr(cls(), k)
        if isinstance(default, float) and isinstance(v, (str, int)):
            v = float(v)  # YAML reads 1e-3 as a string
        elif isinstance(default, tuple) and isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return cls(**out)


def load_config(path: str, overrides: list[str]) -> RunConfig:
    raw = yaml.safe_load(open(path)) or {}
    for o in overrides:
        key, value = o.split("=", 1)
        section, name = key.split(".", 1)
        raw.setdefault(section, {})[name] = yaml.safe_load(value)
    return RunConfig(model=_typed(PretrainConfig, raw.get("model", {})), train=_typed(TrainConfig, raw.get("train", {})))


def lr_factor(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up from 0, then a cosine decay to min_lr at total_steps."""
    if step < cfg.warmup_steps:
        return float(step) / float(max(1, cfg.warmup_steps))
    progress = float(step - cfg.warmup_steps) / float(max(1, cfg.total_steps - cfg.warmup_steps))
    floor = cfg.min_lr / cfg.lr
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)) * (1 - floor) + floor)


def load_codebook(path: str) -> torch.Tensor:
    from safetensors.torch import load_file
    return load_file(path if os.path.isabs(path) else os.path.join(PACKAGE_DIR, path))["centroids"]


def build_model(cfg: RunConfig, device) -> HepJepa2Pretraining:
    m = cfg.model
    codebook = load_codebook(m.codebook) if m.codebook else None
    teacher = None
    if m.distill_from:
        import hepjepa2
        teacher = hepjepa2.load(m.distill_from, device=device)
    return HepJepa2Pretraining(m, cfg.train.total_steps, cfg.train.seed, codebook, teacher).to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    tc = cfg.train

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if tc.masses != (cfg.model.pair_mass_column is not None):
        raise ValueError("train.masses (inputs with masses) and model.pair_mass_column (17) go together")
    if tc.batch_size % world:
        raise ValueError(f"batch_size {tc.batch_size} is not divisible by the {world} ranks")
    # The cuDNN attention backend fails to build plans for some shapes with an additive mask; the mem-efficient
    # backend is used instead (the same numbers).
    torch.backends.cuda.enable_cudnn_sdp(False)
    # Every rank uses the same seed (the same initial weights, and the masks and dropout are drawn from identical
    # streams), as in the training of the released networks.
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    random.seed(tc.seed)

    model = build_model(cfg, device)
    if distributed:  # BatchNorm statistics over the global batch, as in the training of the released networks
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tc.lr, betas=tc.betas, weight_decay=tc.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, tc))
    scaler = torch.amp.GradScaler("cuda", enabled=tc.precision == "fp16")

    os.makedirs(args.out, exist_ok=True)
    start = 0
    if args.resume:
        ck = torch.load(os.path.join(args.out, "last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"]
        if len(ck.get("rng", [])) == world:  # the random streams continue where they were
            torch.set_rng_state(ck["rng"][rank]["cpu"].cpu())
            torch.cuda.set_rng_state(ck["rng"][rank]["cuda"].cpu(), device)
    if rank == 0:
        n = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
        print(f"encoder {n(model.encoder):,} + embedding {n(model.embedding):,} parameters, predictor "
              f"{n(model.predictor):,}, input fusion {n(model.level_fuse):,}"
              + (f", codebook head {n(model.codebook_head):,}" if model.codebook_head is not None else ""), flush=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(dataclasses.asdict(cfg), f, indent=1)

    net = DistributedDataParallel(model, device_ids=[local_rank]) if distributed else model

    data = JetClassTrees(tc.data_dir, tc.batch_size // world, tc.seed, tc.files_per_chunk, tc.max_particles,
                         tc.masses, rank=rank, world_size=world, skip_batches=start)
    loader = DataLoader(data, batch_size=None, num_workers=tc.num_workers, pin_memory=True,
                        persistent_workers=tc.num_workers > 0, prefetch_factor=4 if tc.num_workers > 0 else None)

    model.train()
    sums, count, t0 = {}, 0, time.time()
    log = open(os.path.join(args.out, "log.jsonl"), "a") if rank == 0 else None
    batches = iter(loader)
    stop = min(tc.total_steps, tc.max_steps or tc.total_steps)
    for step in range(start, stop):
        feats, mask, tree = (torch.as_tensor(x).to(device, non_blocking=True) for x in next(batches))
        with torch.autocast("cuda", dtype=torch.float16, enabled=tc.precision == "fp16"):
            out = net(feats, mask, tree, step)
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        scaler.step(optimizer)  # skipped if the gradients are not finite
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        model.update_teacher(step)

        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + (v.detach() if torch.is_tensor(v) else v)
        count += 1
        done = step + 1
        if done % tc.log_every == 0 or done == stop:
            if distributed:  # the loss terms averaged over the ranks (the latent and codebook terms: global means)
                keys = [k for k, v in sums.items() if torch.is_tensor(v)]
                total = torch.stack([sums[k] for k in keys])
                dist.all_reduce(total)
                sums.update(zip(keys, total / world))
            rec = {"step": done, **{k: round(float(v) / count, 5) for k, v in sums.items()},
                   "lr": optimizer.param_groups[0]["lr"],
                   **({"teacher_momentum": round(model.teacher_momentum(step), 6)} if model.teacher is not None else {}),
                   "grad_norm": round(float(grad_norm), 4), "scale": scaler.get_scale() if scaler.is_enabled() else 1,
                   "steps_per_s": round(count / (time.time() - t0), 3)}
            if rank == 0:
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            sums, count, t0 = {}, 0, time.time()
        if done % tc.save_every == 0 or done == stop:
            save(args.out, done, cfg, model, optimizer, scheduler, scaler, tc.keep_every)
    if distributed:
        dist.destroy_process_group()


def save(out, step, cfg, model, optimizer, scheduler, scaler, keep_every):
    rng = [{"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}]
    if dist.is_initialized():
        rng = [None] * dist.get_world_size()
        dist.all_gather_object(rng, {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()})
        if dist.get_rank() != 0:
            return
    state = {"step": step, "config": dataclasses.asdict(cfg), "model": model.state_dict(), "rng": rng,
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}
    tmp = os.path.join(out, "last.pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(out, "last.pt"))
    if keep_every and step % keep_every == 0:
        torch.save(state, os.path.join(out, f"step_{step}.pt"))


if __name__ == "__main__":
    main()
