# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

This is a **research fork of NVIDIA Isaac-GR00T (N1.5)** used for ECCV ablation experiments. The upstream `Gr00tPolicy` / VLM-backbone + DiT-action-head architecture is preserved, but the repo's purpose is to compare training-method variants (`base`, `action_dit`, `action_dit_discrete_ctf`, `action_dit_discrete_ctf_early|late`) across embodiments (GR1 humanoid, Franka, OpenARM, SWX). The headline contribution being ablated is a **discrete coarse-to-fine (CTF) auxiliary loss** layered on top of QFormer + FLARE + flow-matching action DiT.

Upstream Isaac-GR00T docs (`README.md`, `pyproject.toml`, `SETUP.md`) describe the underlying model. The notes below cover what's specific to this fork.

## Environment

```bash
conda create -n gr00t python=3.10
conda activate gr00t
pip install --upgrade setuptools
pip install -e .[base]
pip install --no-build-isolation flash-attn==2.7.1.post4
```

`WANDB_API_KEY` and `HF_TOKEN` must be set in the shell before launching training.

## Two parallel package trees: `gr00t/model/` vs `gr00t/model_FINEACT/`

There are **two** model implementations and they are not interchangeable:

- `gr00t/model/` — the trimmed set of variants used by the executable scripts under `scripts/`. Contains paired files: a top-level model (`gr00t_n1_flare_qformer_action_dit_discrete_ctf{,_early,_late}.py`), a `policy_*.py` inference wrapper, and an `action_head/flow_matching_action_head_flare_qformer_action_dit_discrete_ctf{,_early,_late}.py`. All three filenames must match.
- `gr00t/model_FINEACT/` — a much larger experimental tree (`recursive`, `vlm_latent`, `vggt`, `siglip`, `mmdit`, `qwen3`, `trm_projector`, `mean`, `pi`, `cd_*`, etc.). It is imported only by `scripts_FINEACT/gr00t_finetune_flare_qformer_action_dit.py` and is the staging area for new ablations. Variants here may be experimental, half-finished, or unused.

When adding a new ablation, follow the `gr00t/model/` triplet convention: one model file + one policy file + one action-head file, all sharing the same suffix, imported by a matching script under `scripts/` (or `scripts_FINEACT/`).

Both trees share `gr00t/data/`, `gr00t/experiment/`, `gr00t/utils/`, `gr00t/serving/`, `gr00t/eval/`.

## Training entry points

Scripts use `tyro` for CLI args; run `--help` on any of them to see the full schema.

| Script | Model imported | Used by |
|---|---|---|
| `scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py` | `gr00t.model.gr00t_n1_flare_qformer_action_dit_discrete_ctf` | `combined_*_action_dit_discrete_ctf_*.sh` |
| `scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf_early.py` | `..._discrete_ctf_early` | `combined_*_discrete_ctf_early_*.sh` |
| `scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf_late.py` | `..._discrete_ctf_late` | `combined_*_discrete_ctf_late_*.sh` |
| `scripts_FINEACT/gr00t_finetune_flare_qformer_action_dit.py` | `gr00t.model_FINEACT.gr00t_n1_flare_qformer_action_dit` | `combined_*_action_dit_*` and `combined_*_base_*` |

Single-GPU vs multi-GPU dispatch happens inside the script: with `--num-gpus > 1` it re-launches itself under `torchrun` (`IS_TORCHRUN=1` guards re-entry). Don't wrap with `torchrun` yourself.

Common per-run flow when iterating locally:

```bash
# dry-run / inspect args
python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py --help

# single-GPU quick test (the script sets CUDA_VISIBLE_DEVICES=0 itself)
python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
  --dataset-path <PATH> --output-dir /tmp/gr00t \
  --data-config fourier_gr1_arms_waist_flare --embodiment-tag new_embodiment \
  --num-gpus 1 --batch-size 8 --max-steps 100 --save-steps 100
```

## Two-stage training (stage1 → stage2)

The core training recipe runs **two consecutive `python` invocations of the same script**, controlled by `--training-stage`:

- **stage1**: pretrain QFormer + DiT together with the auxiliary loss enabled (e.g. discrete CTF). `--num-reasoning-tokens 0`, `--qformer-loss-lambda 0`, `--openvla-discrete-action-loss-lambda 1.0`. No reasoning tokens are fed to DiT yet.
- **stage2**: load stage1 QFormer via `--qformer-checkpoint-path .../checkpoint-60000`, optionally `--freeze-qformer-stage2`, set `--num-reasoning-tokens 64`, `--qformer-loss-lambda 0.2`, disable the auxiliary loss (`--openvla-discrete-action-loss-lambda 0`). DiT now consumes QFormer reasoning tokens.

The `base` ablation (`combined_*_base_*.sh`) is a special case: stage2-only with `--no-use-qformer` (nothing to pretrain). See `sbatch_scripts/eccv/ablation/combined/*.sh` for canonical wirings — the headers of each sbatch file describe which method it implements.

`stage1_load_qformer_weights`, `freeze_qformer_stage2`, `keep_pretrained_action_head_when_no_load`, and `no_load_action_head` are the load/freeze knobs to be careful with — they determine whether the script reinitializes the action head, keeps GR00T pretrained weights, or loads from a stage1 checkpoint. The logic lives in `GR00T_N1_5.from_pretrained` (search for `training_stage == "stage2"`).

## Data configs

`DATA_CONFIG_MAP` in `gr00t/experiment/data_config.py` (~3934 lines) is the registry of dataset configs. Common picks in this repo's sbatch scripts: `fourier_gr1_arms_waist_flare`, `real_franka_joint`, `real_open_arm_joint`. Each `BaseDataConfig` exposes `modality_config()` and `transform()` consumed by `LeRobotSingleDataset`/`LeRobotMixtureDataset`. There is also a `data_config_v3.py` used by the `*_v3` dataset variants in `gr00t/data/`.

Discrete-action heads (CTF / OpenVLA-style) need normalization stats — pass `--openvla-modality-json-path` pointing at the dataset's `meta/modality.json`, plus matching `--openvla-action-keys` and per-dim `--openvla-per-step-action-min/max` lists. Mismatched dim counts will fail at model construction.

## Cluster (SLURM) layout

All canonical experiments are sbatch files in `sbatch_scripts/eccv/ablation/combined/`:

- `combined_gr1_100_60k_*_sbatch.sh` — GR1 humanoid, 100 demos, 60k steps
- `combined_gr1_300_60k_*_sbatch.sh` — 300 demos variant
- `franka/`, `openarm/`, `swx/` — other embodiments
- `stage2_*_sbatch.sh` — stage2-only runs that load a pre-existing stage1 checkpoint

The naming convention `combined_<embodiment>_<demos>_<steps>_<method>_seed<N>_sbatch.sh` is load-bearing — checkpoint dirs and W&B run names are derived from these tokens in-script. Partitions hardcoded to `sjw_alinlab,h100`; conda env activated from `/sjw_alinlab1/home/jungwook/miniconda3`.

There are no project-level `make test` / `pytest` targets wired up — `pytest` is listed as a dep but no test suite ships in this fork.

## Adding a new ablation variant

1. Copy the closest existing triplet under `gr00t/model/` (model + policy + action_head), rename with a new suffix, edit logic.
2. Copy the matching `scripts/gr00t_finetune_*.py`, update the single `from gr00t.model.gr00t_n1_... import GR00T_N1_5` line and any new tyro fields.
3. Copy the closest `sbatch_scripts/eccv/ablation/combined/*.sh`, update `STAGE1_CKPT_DIR` / `STAGE2_CKPT_DIR`, the script path, and the run name.
4. The model's `from_pretrained` reads ablation knobs out of `**kwargs` (see `gr00t_n1_flare_qformer_action_dit_discrete_ctf.py` lines ~309-410) and threads them into `action_head_cfg` before constructing `FlowmatchingActionHead`. Add new flags in the same pattern.

## House rules from the user's global config

- File writes/deletes/edits are only allowed under `/data/jungwook/`. Everything else (including the user's home conda env, shared datasets under `/storage1/`, `/sjw_alinlab1/`) is read-only — no `rm`, `>`, `sed -i`, etc.
- Do not kill processes you didn't start, do not run `scancel`/`kill`/`sudo`/`systemctl`. Verify ownership first; if unsure, ask.
