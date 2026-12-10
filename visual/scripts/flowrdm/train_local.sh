#!/usr/bin/env bash
# Single-machine launcher: the run logic of train_slurm.sbatch (run directory, generated YAMLs, resume) without Slurm.
# It runs `python -m visual_rl.train --nproc-per-node NPROC` on this machine. Use it for smoke tests and single-node
# runs; rerun the same command to resume from the latest checkpoint.
#
#   FLOWRDM_ENV=/abs/env.sh CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml NPROC=8 TOTAL=2 bash scripts/flowrdm/train_local.sh
#
# env: as train_slurm.sbatch (FLOWRDM_ENV, CONFIG, TOTAL, SEED, CKPT_KEEP, UPDATES_PER_ROLLOUT, DRY), plus
#   NPROC     GPUs to use (default: GPUS_PER_NODE from FLOWRDM_ENV, else 8); select devices with CUDA_VISIBLE_DEVICES
#   CHUNK     updates in this invocation (default: everything up to TOTAL)
#   RUN_NAME  default <config>_local: a checkpoint is tied to its world size, so a local run never shares a run
#             directory with a multi-node run of the same recipe and seed
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CONFIG:?set CONFIG to a recipe YAML, e.g. CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml}"
export FLOWRDM_LOCAL=1 RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)_local}"
exec bash "$here/train_slurm.sbatch"
