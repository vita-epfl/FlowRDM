# FlowRDM for video generation

Post-training of Wan2.2-TI2V-5B (text-to-video) and of Cosmos3-Nano and Cosmos3-Super (video-to-video, the world model)
with the recipes of the paper. The trainer is [DiffusionART](https://github.com/vanzll/DiffusionART) at commit
`b51e6ec`: the video runs use its FSDP video runner. This file describes the training code; the results of the paper
with the recipe of every row, the data preparation and the evaluation are in [`../video/README.md`](../video/README.md).

## What FlowRDM adds

A FlowRDM run is a DiffusionART run whose config has an `algorithm.options.flowrdm` block
([`settings.py`](src/visual_rl/flowrdm/video/settings.py) lists every option). DiffusionART's regression
(time-weighted velocity loss, trust-region mask) is kept; the block replaces the group direction by the matching
direction of every sample:

- **Representation.** Latent entries: the final latent, flattened, pooled over space and time segments, or pooled
  and averaged over time. Video entries: the hidden states of the video tokens after a block of the transformer that
  is being trained, read on the final sample re-noised to a noise level, as all tokens or pooled.
- **Direction.** Per entry the witness gradient with a Gaussian kernel, whose bandwidth is half the median
  within-group feature distance of the rollout, and with the regularized witness weights of
  `flowrdm.regularized_weights`. A latent entry is pulled back by the transpose of its pooling, a video entry by a
  vector-Jacobian product through the first blocks of the transformer. Every entry, then each of the two families,
  then the group is brought to unit root mean square. The linear kernel on the latent is DiffusionART's direction.
- **Loop.** A prompt group lies on a pair of ranks, which exchange what the direction of the whole group needs. A
  subset of the samples of a group and of the sampler steps is trained; every update takes whole prompt groups, and
  the ranks of an update can share its items.
- **Regularizers** of some recipes: a term away from the samples of the other prompts (Wan2.2 with VideoReward), a
  penalty on the deviation of the velocity from the base model with an adaptive weight (Wan2.2 at its release setting,
  Cosmos3), and a flow-matching term on samples of the base model (test time).

| Where | What |
|---|---|
| [`../flowrdm/`](../flowrdm) | The method as tensor functions; the video part uses the centered weights, the witness gradient with the regularized weights, the bandwidth and the normalisation |
| [`src/visual_rl/flowrdm/video/settings.py`](src/visual_rl/flowrdm/video/settings.py) | The `flowrdm` block of the video backends: every option and its meaning |
| [`src/visual_rl/flowrdm/video/representation.py`](src/visual_rl/flowrdm/video/representation.py) | Poolings and their transposes, the block prefix, the filters of the video-stream direction |
| [`src/visual_rl/flowrdm/video/directions.py`](src/visual_rl/flowrdm/video/directions.py) | Matching directions of a rollout on one rank, in phases with the exchanges of a pair of ranks |
| [`src/visual_rl/flowrdm/video/objective.py`](src/visual_rl/flowrdm/video/objective.py), [`windows.py`](src/visual_rl/flowrdm/video/windows.py) | The objective, the update windows and their sharing |
| [`src/visual_rl/flowrdm/video/penalty.py`](src/visual_rl/flowrdm/video/penalty.py), [`flow_matching.py`](src/visual_rl/flowrdm/video/flow_matching.py) | The velocity penalty and the flow-matching term |
| [`src/visual_rl/backends/wan22.py`](src/visual_rl/backends/wan22.py), `models/wan22.py`, `models/wan22_assets.py` | Wan2.2-TI2V-5B: adapter, cached text conditioning, the sampler of the release for rollouts and evaluation |
| [`src/visual_rl/backends/cosmos3.py`](src/visual_rl/backends/cosmos3.py), `models/cosmos3.py`, `models/cosmos3_assets.py` | Cosmos3 video-to-video: packed-sequence adapter, cached conditioning of the input clips, export of the trained transformer |
| [`src/visual_rl/rewards/physics.py`](src/visual_rl/rewards/physics.py) | The physics reward: the Physics-IQ score against a continuation, or the agreement with reference samples |
| [`src/visual_rl/rewards/video_multi.py`](src/visual_rl/rewards/video_multi.py), `hpsv3_frames.py` | HPSv3 on frames and the VideoReward scores as one reward |
| `src/visual_rl/backends/hunyuan.py`, `hunyuan_fsdp.py`, `training/update.py`, `config.py`, `evaluation/video.py`, `train.py`, `registry.py` | The DiffusionART files with hooks (268 lines added, and a notice at the top of each) |
| [`configs/flowrdm/video/`](configs/flowrdm/video) | The recipe of every reported row |
| [`scripts/flowrdm/video/`](scripts/flowrdm/video) | Slurm and single-machine launchers, env template |
| [`tests/test_flowrdm_video.py`](tests/test_flowrdm_video.py) | Tests |
| [`../video/VERIFICATION.md`](../video/VERIFICATION.md) | How this code was checked against the paper's runs |

## Recipes

| Experiment of the paper | Recipes in `configs/flowrdm/video/` | GPUs |
|---|---|---|
| Wan2.2 with VideoReward (curves and table) | `wan22_videoreward_{flowrdm,art}` | 64 |
| | `wan22_videoreward_{grpo_fast,nft}` | 32 |
| Wan2.2 at its release setting | `wan22_release_{flowrdm,art}` | 128 |
| Cosmos3-Super on simulated clips | `cosmos3_super_{flowrdm,latent,art}` | 128 |
| Cosmos3-Nano on simulated clips | `cosmos3_nano_{flowrdm,latent,art}` | 128 |
| Cosmos3-Nano at test time | `cosmos3_nano_test_time_{flowrdm,latent,art}` | 64 |

`flowrdm` is FlowRDM with latent and video entries, `latent` is FlowRDM with the latent entries alone, and `art` is
DiffusionART in the same loop (the linear kernel on the latent). The files that start with `_` hold what the recipes
of an experiment share.

## Setup

The video runs use DiffusionART's video environment ([`docs/video-installation.md`](docs/video-installation.md)) with
newer model libraries, and the `flowrdm` package (`pip install -e ..`). The paper's runs used Python 3.12 and
PyTorch 2.11 with:

| | Wan2.2 | Cosmos3 |
|---|---|---|
| diffusers | 0.35.1 | 0.42.0.dev0 (commit `73faca3`, which has the Cosmos3 pipeline) |
| transformers | 4.46.1 | 5.20.2 |
| accelerate | 1.0.1 | 1.15.0 |
| PyAV | 13.1.0 | 19.0.1 |
| further | DanceGRPO checkout and VideoReward as for the video recipes of DiffusionART ([`docs/paper-video.md`](docs/paper-video.md)); HPSv3 checkpoint for the release setting | opencv-python 4.11 for the physics reward |

Both need `ffmpeg` and `ffprobe` with libx264 on the path. Models, rewards and data are local paths that a recipe
reads from the environment; `scripts/flowrdm/video/env.example.sh` lists them. A recipe trains on prompts (and, for
Cosmos3, input clips) whose conditioning was cached once:

```bash
# Wan2.2: umT5 conditioning of a prompt manifest
python -m visual_rl.models.wan22_assets --manifest <prompts.jsonl> --sha256 <sha256> --model-root $WAN22_MODEL \
  --revision $WAN22_REVISION --output <dir>          # writes <dir>/prompts.jsonl, the manifest of the recipe
# Cosmos3: token ids and clean latents of the input clips of a source manifest (rows with metadata.clip)
python -m visual_rl.models.cosmos3_assets --manifest <prompts_src.jsonl> --sha256 <sha256> --model-root $COSMOS3_MODEL \
  --revision $COSMOS3_REVISION --output <dir> --num-frames 117 --cond-latent-frames 6     # simulated clips
#   test time (the benchmark's items): --num-frames 189 --cond-latent-frames 18
```

[`../video/README.md`](../video/README.md) gives the source manifest of every experiment.

## Run

```bash
cd visual
# validate a recipe and the layout without a GPU
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/video/wan22_videoreward_flowrdm.yaml TOTAL=140 CHUNK=40 DRY=1 NNODES=16 \
  bash scripts/flowrdm/video/train_slurm.sbatch

# Slurm, 16 nodes x 4 GPUs, 140 updates in jobs of 40 that chain themselves
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/video/wan22_videoreward_flowrdm.yaml TOTAL=140 CHUNK=40 CHAIN_LEFT=3 \
  sbatch -A <account> -p <partition> -N 16 --gpus-per-node=4 -t 04:00:00 scripts/flowrdm/video/train_slurm.sbatch
```

[`scripts/flowrdm/video/README.md`](scripts/flowrdm/video/README.md) has the GPUs, the updates and the cost of an
update for every recipe. A run writes `metrics.jsonl`, `evaluation/step-*/` (videos, per-video scores) where the
recipe evaluates, `checkpoints/`, and for Cosmos3 `export/step-*`, the trained transformer as a diffusers model
directory for sampling outside the trainer.

**GPUs and prompts.** A FlowRDM or DiffusionART recipe with `P` prompts per rollout runs on `2 P` GPUs: ranks `2g` and
`2g + 1` hold the two halves of the samples of prompt `g`, and `P` divides by the updates per rollout. This is the
layout of every run of the paper. The code also accepts a number of GPUs that divides `P`, where a GPU holds whole
prompt groups (their number a multiple of the updates per rollout, or one group per GPU).

**Logged values.** `flowrdm/discrepancy/<entry>` is the squared MMD of an entry, `flowrdm/window_items` and
`flowrdm/window_padding` count the trained items of an update and the passes that only keep the ranks in step,
`flowrdm/penalty_weight` and `flowrdm/penalty_deviation` follow the velocity penalty, and
`flowrdm/cross_prompt_weight` the cross-prompt term.

## Tests

```bash
PYTHONPATH=src:.. pytest tests/test_flowrdm_video.py   # CPU, about 15 seconds; the physics reward test needs OpenCV and PyAV
```
