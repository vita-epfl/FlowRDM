# Launchers of the video recipes

| File | Use |
|---|---|
| `env.example.sh` | Site settings: copy, fill in, pass as `FLOWRDM_ENV` |
| `train_slurm.sbatch` | Multi-node training under Slurm, in chunks that resume and chain themselves |
| `train_local.sh` | The same run logic on one machine, for smoke tests |

A run lives in `$OUTPUT_ROOT/<RUN_NAME>_s<SEED>/`: `base.yaml` (the recipe with the run's name, seed and output
directory), one `chunk_<from>_<to>.yaml` per job, and `run/`, the trainer's output (`metrics.jsonl`, `evaluation/`,
`checkpoints/`, `flowrdm/` with the state of the cross-prompt term and of the velocity penalty, and for Cosmos3
`export/step-N`, the transformer as a diffusers model directory). Submitting the same command again after a job has
ended resumes from the latest checkpoint; `CHAIN_LEFT` queues the continuations in advance. `SEED` defaults to the
recipe's seed, which is the seed of the paper's run. `DRY=1` prints the generated files and the commands and
validates the recipe and the GPU layout without starting anything. The header of `train_slurm.sbatch` lists every
variable.

```bash
cd visual
FLOWRDM_ENV=/abs/env.sh CONFIG=configs/flowrdm/video/wan22_videoreward_flowrdm.yaml TOTAL=140 CHUNK=40 CHAIN_LEFT=3 \
  sbatch -A <account> -p <partition> -N 16 --gpus-per-node=4 -t 04:00:00 -o <log dir>/%x_%j.log \
  scripts/flowrdm/video/train_slurm.sbatch
```

The number of GPUs is part of a recipe: FlowRDM and DiffusionART put one prompt group on a pair of ranks, so they run
on twice as many GPUs as the recipe has prompts per rollout. `TOTAL` is the recipe's `training.max_updates`; `CHUNK`
is a multiple of the updates per rollout and is sized to the time limit of a job with the costs below (measured on
GB300 nodes with 4 GPUs; an evaluation and the loading of a checkpoint come on top).

| Recipes | GPUs | Updates (per rollout) | Seconds per update |
|---|---|---|---|
| `wan22_videoreward_flowrdm` | 64 | 140 (2) | 82 |
| `wan22_videoreward_art` | 64 | 200 (2) | 58 |
| `wan22_videoreward_grpo_fast` | 32 | 900 | 26 |
| `wan22_videoreward_nft` | 32 | 240 | 96 |
| `wan22_release_flowrdm` | 128 | 24 (4) | 208 |
| `wan22_release_art` | 128 | 24 (4) | 190 |
| `cosmos3_super_{flowrdm,latent,art}` | 128 | 8 (4) | 455 to 495 |
| `cosmos3_nano_{flowrdm,latent,art}` | 128 | 32 (4) | 132 to 148 |
| `cosmos3_nano_test_time_{flowrdm,latent,art}` | 64 | 6 (2) | 950 to 1000 |

A full-resume checkpoint holds the weights and the optimizer state of every rank (57 GB for Wan2.2, 170 GB for
Cosmos3-Nano and 716 GB for Cosmos3-Super); `CKPT_KEEP` bounds how many a run keeps.

`SRUN_ARGS` in the env file adds flags to the `srun` that starts one launcher per node (for example the flags of a
container), and `NODE_ENV` names a file that every node sources before it starts the trainer. The node rank is the
position of the host in the job's host list, which the batch script passes on, so a node needs no Slurm client.
