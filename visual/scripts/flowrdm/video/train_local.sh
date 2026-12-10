#!/usr/bin/env bash
# Single-machine launcher: the run logic of train_slurm.sbatch (run directory, generated YAMLs, resume) without Slurm.
# It runs `python -m visual_rl.train --nproc-per-node NPROC` on this machine. Use it for smoke tests: a recipe of the
# paper needs as many GPUs as its header states, so a single machine runs a copy with fewer prompts per rollout
# (a YAML that extends the recipe and sets sampling.prompts_per_rollout to NPROC / 2 for FlowRDM and DiffusionART).
#
#   FLOWRDM_ENV=/abs/env.sh CONFIG=/abs/small.yaml NPROC=4 TOTAL=2 bash scripts/flowrdm/video/train_local.sh
#
# env: as train_slurm.sbatch (FLOWRDM_ENV, CONFIG, TOTAL, SEED, CKPT_KEEP, DRY), plus
#   NPROC     GPUs to use (default: GPUS_PER_NODE from FLOWRDM_ENV, else 4); select devices with CUDA_VISIBLE_DEVICES
#   CHUNK     updates in this invocation (default: everything up to TOTAL)
#   RUN_NAME  default <config>_local: a checkpoint is tied to its world size, so a local run never shares a run
#             directory with a multi-node run of the same recipe and seed
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CONFIG:?set CONFIG to a recipe YAML}"
export FLOWRDM_LOCAL=1 RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)_local}"
exec bash "$here/train_slurm.sbatch"
