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
