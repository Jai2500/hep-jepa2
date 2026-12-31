# HEP-JEPA2

[![arXiv](https://img.shields.io/badge/arXiv-2612.48890-b31b1b.svg)](https://arxiv.org/abs/2612.48890)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-weights-yellow)](https://huggingface.co/jaibrdhn/hep-jepa2)

Pretrained encoders and fine-tuned taggers for particle jets, from the paper *HEP-JEPA2: Dissecting Self-supervised Latent
Prediction for Collider Physics* (C. Neeraj, J. Bardhan, A. Tilak, S. Mitra).

* Paper: https://arxiv.org/abs/2612.48890
* Project page: https://hep-jepa.github.io/
* Code: https://github.com/Jai2500/hep-jepa2
* Weights: https://huggingface.co/jaibrdhn/hep-jepa2

HEP-JEPA2 is a joint-embedding predictive architecture: during pretraining, it hides whole emissions of a jet and
predicts their representation from the visible particles, without labels. The frozen encoder gives jet features that a
linear classifier reads with 80–82% accuracy on JetClass, and fine-tuned with all labels it matches the best supervised
taggers (86.6% with particle masses).

This package contains the networks in plain PyTorch, the input preprocessing, and the weights. It reproduces the
research code to float32 rounding (see *Verification*).

## Install

```bash
pip install -e .            # torch, numpy, safetensors, huggingface_hub
pip install -e ".[root]"    # + uproot, awkward to read JetClass ROOT files
```

The weights are on the Hugging Face Hub at [`jaibrdhn/hep-jepa2`](https://huggingface.co/jaibrdhn/hep-jepa2).
`hepjepa2.load("hepjepa2-D")` downloads a
network the first time and then uses the cached copy. To reproduce results exactly, pin a version:
`hepjepa2.load("hepjepa2-D", revision="v0.1.0")`. To work offline, set `HF_HUB_OFFLINE=1` after the first download,
or put the files in a folder and pass `weights_dir=` (or set `HEPJEPA2_WEIGHTS`). `SHA256SUMS` lists the checksums.
Each download from the Hub also requests the repository's small `config.json`, which the Hub uses to count downloads;
the package sends no other information.

## Quick start

```python
import torch, hepjepa2

p4, particle_features, labels = hepjepa2.read_jetclass("HToBB_120.root", n_jets=1000)

encoder = hepjepa2.load("hepjepa2-D")                         # frozen pretrained encoder
feats, mask = hepjepa2.make_inputs(p4, particle_features, max_particles=80)
feats, mask = torch.from_numpy(feats), torch.from_numpy(mask)
x = encoder.embed(feats, mask)          # (1000, 2048) jet features: max and mean of the last 4 blocks
probs = encoder.predict_proba(feats, mask)   # JetClass classes from the paper's linear probe
tokens = encoder(feats, mask).tokens         # (1000, N, 256) particle embeddings

tagger = hepjepa2.load("hepjepa2-D-jetclass-mass")            # fine-tuned JetClass tagger
feats, mask = hepjepa2.make_inputs(p4, particle_features, max_particles=128, masses=True)
probs = tagger.predict_proba(torch.from_numpy(feats), torch.from_numpy(mask))
```

`examples/` has a complete script for a JetClass file and one for jets given only as four-momenta.
Run the networks in float32 or float16, not bfloat16: the BatchNorm layers of the particle embedding have channels of
very small variance, which bfloat16 rounding degrades.

## Networks

| Name | What | Inputs | Particles | Result in the paper |
|---|---|---|---|---|
| `hepjepa2-S` | encoder, 128 wide, 8 blocks | 17 | 80 | linear probe 80.21% |
| `hepjepa2-S-distilled` | S distilled from W | 17 | 80 | linear probe 80.81% |
| `hepjepa2-W` | encoder, 512 wide, 8 blocks | 17 | 80 | linear probe 81.84% |
| `hepjepa2-D` | encoder, 256 wide, 16 blocks | 17 | 80 | linear probe 82.17% |
| `hepjepa2-S-mass`, `-W-mass` | pretrained with particle masses | 18 | 80 | linear probe 80.45%, 82.25% |
| `hepjepa2-{S,S-distilled,W,D}-kin` | kinematics-only encoders | 7 | 80 (applied to 128) | top tagging, LHC Olympics |
| `hepjepa2-{S,S-distilled,W,D}-jetclass` | taggers fine-tuned on 100M JetClass jets | 17 | 128 | 85.31, 85.33, 85.61, 85.62% |
| `hepjepa2-{S,S-distilled,W,D}-jetclass-mass` | the same with particle masses | 18 | 128 | 86.17, 86.18, 86.51, 86.57% |

Linear-probe accuracies are on the 5M JetClass validation jets, tagger accuracies on the 20M test jets. Each encoder
file includes the linear probe trained on its frozen features (`predict_proba`). The kinematics-only encoders were
distilled from each encoder on unlabeled JetClass jets: they read only the kinematic features and reproduce the full
encoder's hidden states, for datasets without particle identification or track parameters. `hepjepa2.list_models()`
prints the list.

## Inputs

`make_inputs(p4, particle_features, max_particles, masses)` turns particle four-momenta `(E, px, py, pz)` in GeV
(shape `(n_jets, n_particles, 4)`, rows with `E <= 0` are padding) into the inputs of the networks, exactly as the
training pipeline does. It keeps the `max_particles` particles of highest pT, in decreasing pT, and computes for each:

* 7 kinematic features relative to the jet (the sum of the kept particles): `d_eta, d_phi, ln pT, ln E,
  ln(pT/pT_jet), ln(E/E_jet), dR`, with `d_eta` and `d_phi` clipped to ±0.8;
* the 10 particle features of JetClass, in this order: `charge, isElectron, isMuon, isPhoton, isChargedHadron,
  isNeutralHadron, d0, dz, d0err, dzerr` (pass `d0`, `dz` as stored in JetClass; `tanh` is applied for you);
* with `masses=True`: massive particle energies and the particle mass as an 18th column (used only in the pairwise
  features of the attention).

Pass `particle_features=None` for the kinematics-only encoders. The networks pool only over valid particles, and
their outputs do not depend on the amount of padding.

## Verification

The weights were exported from the research checkpoints, and the release was compared with the research code on 20k
JetClass jets (2k per class), in float32:

* inputs: identical to the training loader (maximum difference 0);
* encoders: pooled features agree to a relative difference of 1e-7 to 3e-7, and the linear-probe predictions are
  identical, for all 10 encoders;
* taggers: logits agree to better than 1e-5, and the predictions are identical, for all 8 taggers;
* pretraining (`training/`): on a fixed batch, the loss terms agree to 1e-7 and the gradients to 3e-5 (float32
  round-off of the embedding layers) for S, W, D, S-mass, W-mass and S-distilled; with the research initial weights,
  seed and data, 800 steps of fp16 training track the research run to 2.4e-5 in the total loss.

## Training

`training/` pretrains the HEP-JEPA2 encoders from scratch on JetClass with the published recipes: S (128 wide,
8 blocks), W (512 wide, 8 blocks, QK-norm) and D (256 wide, 16 blocks, QK-norm without key bias). It is plain PyTorch
(DDP with `torchrun`, fp16 mixed precision) and uses the network definition of `hepjepa2.model`, so a trained encoder
is exported straight into the release format. Besides the packages of `hepjepa2` it needs `pyyaml`, and `fastjet`
(Python bindings) to precompute the clustering trees.

**1. Data and clustering trees.** Download JetClass and keep the training split `train_100M` (1000 ROOT files of
100k jets). Emission masking hides whole subtrees of each jet's Cambridge/Aachen clustering tree, which are computed
once and stored next to each ROOT file as `<stem>_catree.npz` (about 32 MB per file):

    python training/precompute_trees.py /path/to/JetClass/train_100M --workers 32

A file takes about two minutes on one core (about 30 core-hours for the training split); `--start/--end` select a
range of files, to spread the work over several jobs.

**2. Pretraining.** Run from the folder that holds `hepjepa2/` and `training/`:

    torchrun --standalone --nproc_per_node 8 training/train.py --config training/configs/S.yaml --out runs/S \
        --set train.data_dir=/path/to/JetClass/train_100M

`training/configs/{S,W,D}.yaml` list every setting of the three recipes; `--set section.key=value` overrides any of
them. `S-mass.yaml` and `W-mass.yaml` add the particle masses (in the energies and in the pairwise attention features,
not as a network input), and `S-distilled.yaml` trains S to predict the block outputs of the frozen released W encoder
(`distill_from: hepjepa2-W`, which needs the W weight file) instead of a moving-average teacher's.

`batch_size` is the global batch (1680 jets per step), split over the GPUs, and the schedule is 238092 steps, four
passes over the training jets. With fewer GPUs keep the global batch, so that the schedule, the learning rate and
the batch-normalization statistics stay those of the recipe (each GPU then holds 1680 / n jets). Every rank reads its
own share of the files with `train.num_workers` data-loader workers (8 by default), and no data are exchanged between
ranks. The run writes `log.jsonl` (the loss terms, learning rate, teacher momentum, gradient norm and speed every
`log_every` steps) and `last.pt` every `save_every` steps; `--resume` continues from `last.pt` at the same position of
the data stream. `train.max_steps` stops a run early (to split it over jobs with a time limit); the schedules still
span `total_steps`.

The loss is the sum of three terms: the latent loss on the hidden particles, the codebook loss (weight 1 decreasing
linearly to 0.1) and the visible self-distillation (weight 0.5). The codebook is the frozen k-means codebook of
`training/assets/jetclass_codebook_16384.safetensors`. `training/model.py` describes one training step; the paper's
methods appendix gives every setting and the training step as pseudo-code.

**3. Export.** A checkpoint becomes a weight file that `hepjepa2.load` reads like the released ones:

    python training/export.py runs/S/last.pt hepjepa2-S-mine.safetensors
    python -c "import hepjepa2; print(hepjepa2.load('hepjepa2-S-mine.safetensors'))"

The released encoders are the students (not the moving-average teachers) after 238000 of the 238092 steps;
`--teacher` exports the teacher instead. The linear-probe heads of the released files are not part of pretraining.

## Citation

If you use HEP-JEPA2, please cite [arXiv:2612.48890](https://arxiv.org/abs/2612.48890):

```bibtex
@article{neeraj2026hepjepa2,
  title         = {HEP-JEPA2: Dissecting Self-supervised Latent Prediction for Collider Physics},
  author        = {Neeraj, Cyrin and Bardhan, Jai and Tilak, Abhiram and Mitra, Subhadip},
  journal       = {arXiv preprint arXiv:2612.48890},
  eprint        = {2612.48890},
  archivePrefix = {arXiv},
  primaryClass  = {hep-ph},
  doi           = {10.48550/arXiv.2612.48890},
  year          = {2026}
}
```

## License

MIT (see `LICENSE` and `NOTICE`).
