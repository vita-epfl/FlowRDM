# FlowRDM for text-to-image generation

Post-training of SD3.5-Medium and FLUX.1-dev with the recipes of the paper (design-space study and text-to-image
generation). The trainer is [DiffusionART](https://github.com/vanzll/DiffusionART) at commit `b51e6ec`; its README,
docs and configs in this directory are unchanged and apply as written.

<p align="center">
  <img src="../assets/readme/text_to_image.jpg" width="100%" alt="Images of four prompts from the base model, DiffusionART, DiffusionNFT and FlowRDM. Top row, SD3.5-Medium: a photo of two pizzas; a photo of a white banana and a black elephant. Bottom row, FLUX.1-dev: a photo of a zebra right of a parking meter; a photo of a black hot dog.">
</p>
<p align="center"><sub><em>Four rewards, the same prompt and evaluation sample for every method. Top: SD3.5-Medium after 500 updates, the base model without classifier-free guidance. Bottom: FLUX.1-dev at the evaluations of the FLUX.1-dev table below.</em></sub></p>

## What FlowRDM adds

A FlowRDM run is a DiffusionART run whose config has an `algorithm.options.flowrdm` block. DiffusionART's regression
(time-weighted velocity loss, trust-region mask, two updates per rollout) is kept. The block replaces the group
direction by the matching direction of every sample and sets the training loop of the paper's runs:

- **Representation**: hidden states of the frozen base transformer itself, read on the final sample re-noised to a
  noise level (text stream = the prompt tokens, image stream = the image tokens), and optionally the flattened latent.
- **Direction**: per entry, the MMD witness gradient with a Gaussian kernel whose bandwidth is fixed at the first
  rollout; a vector-Jacobian product through the frozen transformer (one for all entries on SD3.5-Medium, one per
  entry with per-entry scaling on FLUX.1-dev); every group at unit root mean square.
- **Loop**: a stochastic training sampler, whole prompt groups per update window, optionally a subset of the sampler
  steps and of the samples of a group, group selection, and on FLUX.1-dev a KL term on the mean token.

| Where | What |
|---|---|
| [`../flowrdm/`](../flowrdm) | The method as tensor functions (weights, witness gradient, drifting field, normalisation, selection) |
| [`src/visual_rl/flowrdm/settings.py`](src/visual_rl/flowrdm/settings.py) | The `flowrdm` block: every option and its meaning |
| [`src/visual_rl/flowrdm/features.py`](src/visual_rl/flowrdm/features.py) | Transformer features and their pull-back (SD3 and FLUX) |
| [`src/visual_rl/flowrdm/directions.py`](src/visual_rl/flowrdm/directions.py) | Matching directions of a rollout |
| [`src/visual_rl/flowrdm/objective.py`](src/visual_rl/flowrdm/objective.py) | The objective and the update windows |
| [`src/visual_rl/flowrdm/adjoint.py`](src/visual_rl/flowrdm/adjoint.py), [`forward_process.py`](src/visual_rl/flowrdm/forward_process.py) | The two other gradient paths of the study |
| [`src/visual_rl/flowrdm/selection.py`](src/visual_rl/flowrdm/selection.py) | Group selection across rollouts |
| [`src/visual_rl/flowrdm/mean_token_kl.py`](src/visual_rl/flowrdm/mean_token_kl.py) | The KL term of the FLUX.1-dev recipe and its calibration |
| `src/visual_rl/backends/sd3.py`, `image_ddp.py` | The two DiffusionART files with hooks (85 lines added) |
| [`configs/flowrdm/`](configs/flowrdm) | The recipe of every reported row |
| [`scripts/flowrdm/`](scripts/flowrdm) | Slurm and single-machine launchers, env template; download of the released weights, image generation and evaluation with them |
| [`src/visual_rl/flowrdm/released.py`](src/visual_rl/flowrdm/released.py) | A released adapter in the policy of its recipe, and a training run's evaluation on it |
| [`tests/test_flowrdm.py`](tests/test_flowrdm.py), [`tests/test_flowrdm_weights.py`](tests/test_flowrdm_weights.py) | Tests |
| [`VERIFICATION.md`](VERIFICATION.md) | How this code was checked against the paper's runs |

## Results and recipes

Every number is the mean training reward on 2,212 evaluation images (four images for each of the 553 GenEval
evaluation prompts, 512 x 512, deterministic sampler: 40 steps without classifier-free guidance on SD3.5-Medium, 28
steps at guidance scale 3.5 on FLUX.1-dev). GPU hours are training compute on 24 H100 GPUs, without the evaluations.
All runs use seed 42.

### Design-space study: SD3.5-Medium, GenEval reward, 500 updates

"DiT text features" and "DiT image features" are the hidden states of the prompt tokens and of the image tokens of the
frozen transformer (the `text` and `image` entries of the representation).

| Configuration | GenEval | GPU h | Config |
|---|---|---|---|
| latent, linear kernel (ART direction) | 0.909 | 92 | `configs/flowrdm/study/latent_linear.yaml` |
| latent, Gaussian kernel | 0.918 | 93 | `configs/flowrdm/study/latent_gaussian.yaml` |
| DiT text features + latent, linear kernel | 0.931 | 115 | `configs/flowrdm/study/text_latent_linear.yaml` |
| DiT text features + latent, drifting field | 0.901 | 118 | `configs/flowrdm/study/text_latent_drifting.yaml` |
| DiT text features, Gaussian kernel, no latent | 0.905 | 118 | `configs/flowrdm/study/text_gaussian.yaml` |
| DiT text features + latent, Gaussian kernel (**FlowRDM**) | 0.941 | 116 | `configs/flowrdm/sd3_geneval_flowrdm.yaml` |
| DiT text + image features + latent, Gaussian kernel | 0.931 | 127 | `configs/flowrdm/study/text_image_latent_gaussian.yaml` |
| FlowRDM with group selection | **0.967** | 118 | `configs/flowrdm/sd3_geneval_flowrdm_selection.yaml` |
| adjoint pass through the sampler (50 updates) | 0.803 | 0.42 per update | `configs/flowrdm/study/adjoint.yaml` |
| the same features without the adjoint pass (50 updates) | 0.813 | | `configs/flowrdm/study/image_text_latent_gaussian_50.yaml` |
| forward process (re-noised final samples) | 0.924 | 141 | `configs/flowrdm/study/forward_process.yaml` |
| DiffusionART, released recipe | 0.924 | 97 | `configs/paper/image/sd3_geneval_art.yaml` |
| DiffusionNFT, released recipe | 0.965 | 204 | `configs/paper/image/sd3_geneval_nft_ema.yaml` |

### SD3.5-Medium, four rewards (GenEval, PickScore, CLIPScore, HPSv2.1 with equal weights)

| Method | Total reward | Config |
|---|---|---|
| SD3.5-Medium | 2.014 | |
| DiffusionART: best evaluation (200 updates) / at 128 GPU h | 3.100 / 2.993 | `configs/paper/image/sd3_multireward_art.yaml` |
| DiffusionNFT: best evaluation (200 updates) / at 128 GPU h | 3.121 / 3.110 | `configs/paper/image/sd3_multireward_nft_ema.yaml` |
| **FlowRDM**, 500 updates, 128 GPU h | **3.215** | `configs/flowrdm/sd3_multireward_flowrdm.yaml` |

### FLUX.1-dev, four rewards, the best evaluation of each run

| Method | Updates | GPU h | GenEval | PickScore | CLIPScore | HPSv2.1 | Total | Config |
|---|---|---|---|---|---|---|---|---|
| FLUX.1-dev | | | 0.654 | 23.45 | 28.29 | 0.304 | 2.803 | |
| DiffusionNFT | 50 | 39 | 0.797 | 23.55 | 29.87 | 0.296 | 2.995 | `configs/flowrdm/flux_multireward_nft.yaml` |
| DiffusionART | 600 | 302 | 0.756 | 24.07 | 32.24 | **0.350** | 3.106 | `configs/flowrdm/flux_multireward_art.yaml` |
| **FlowRDM** | 500 | 205 | **0.817** | **24.67** | **32.55** | 0.348 | **3.198** | `configs/flowrdm/flux_multireward_flowrdm.yaml` |

Without the KL term (`flowrdm.mean_token_kl: false`) FlowRDM reaches 3.188 after 500 updates.

### FLUX.1-dev, GenEval reward: group selection

| Method | GenEval, 300 to 650 updates | Config |
|---|---|---|
| FlowRDM | 0.955 to 0.970 | `configs/flowrdm/flux_geneval_flowrdm.yaml` |
| FlowRDM with group selection | 0.966 to 0.986 | `configs/flowrdm/flux_geneval_flowrdm_selection.yaml` |
| DiffusionART, released recipe (peak, 1000 updates) | 0.968 | `configs/paper/image/flux_geneval_art.yaml` |

## Setup

```bash
cd visual
uv sync --locked --python 3.10 --extra diffusers --extra image-rewards --extra hpsv2 --extra wandb   # DiffusionART's environment
uv pip install -e ..                                                       # the flowrdm package
cp scripts/flowrdm/env.example.sh /path/to/env.sh                          # fill in paths
```

`--extra hpsv2` is needed by the four-reward recipes ([`docs/multireward.md`](docs/multireward.md)). The GenEval reward
runs in a worker with its own environment; [`docs/geneval.md`](docs/geneval.md) builds it and the reward bundle. Prompt
manifests and model snapshots listed under `assets:` in a recipe are downloaded on first use; the gated weights need a
Hugging Face login. The recipes log to Weights & Biases like the released DiffusionART recipes: log in, or set
`WANDB_MODE=offline`, or extend a recipe with `runtime: {log: jsonl}` to write files only.

## Run

```bash
# validate a recipe without a GPU
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml TOTAL=500 CHUNK=100 DRY=1 NNODES=3 \
  bash scripts/flowrdm/train_slurm.sbatch

# Slurm, 3 nodes x 8 GPUs, 500 updates in jobs of 100 that chain themselves
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml TOTAL=500 CHUNK=100 CHAIN_LEFT=4 \
  sbatch -A <account> -p <partition> -N 3 -t 04:00:00 scripts/flowrdm/train_slurm.sbatch

# one machine with 8 GPUs
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml TOTAL=500 NPROC=8 \
  bash scripts/flowrdm/train_local.sh
```

Or DiffusionART's own entry point, `visual-rl --config <recipe>` under `torchrun`
([`docs/distributed-execution.md`](docs/distributed-execution.md)). A run evaluates every 50 updates and writes
`metrics.jsonl`, `evaluation/step-*/` (images, per-image rewards, `summary.json`) and `checkpoints/` to its output
directory.

**GPUs and prompts.** The recipes sample 48 prompts with 24 samples each per rollout. The number of GPUs must divide
48 so that each GPU holds whole prompt groups, and either a GPU holds an even number of prompts (24 GPUs: two) or
every GPU holds one prompt (48 GPUs). The paper's SD3.5-Medium runs used 24 GPUs; the FLUX.1-dev run of the table
used 48 GPUs, and its compute is stated for the 24-GPU layout (0.409 GPU hours per update).

**Cost per update** (24 H100 GPUs): FlowRDM 0.232 GPU hours on SD3.5-Medium with the GenEval reward, against 0.194
for DiffusionART and 0.408 for DiffusionNFT.

## Released weights

The policies of the FlowRDM rows above are released as LoRA adapters of the base model's transformer in the PEFT format,
one folder per recipe, each at the update of the reported evaluation. They are in the folder `image/` of the Hugging Face model
repository `epfl-vita/flowrdm-weights`. The repository is private: log in with `hf auth login` or set `HF_TOKEN`.

| Adapter | Base model | Recipe | Updates | Evaluation |
|---|---|---|---|---|
| `sd3_multireward_flowrdm` | SD3.5-Medium | `configs/flowrdm/sd3_multireward_flowrdm.yaml` | 500 | total reward 3.215 |
| `flux_multireward_flowrdm` | FLUX.1-dev | `configs/flowrdm/flux_multireward_flowrdm.yaml` | 500 | total reward 3.198 |
| `sd3_geneval_flowrdm` | SD3.5-Medium | `configs/flowrdm/sd3_geneval_flowrdm.yaml` | 500 | GenEval 0.941 |
| `sd3_geneval_flowrdm_selection` | SD3.5-Medium | `configs/flowrdm/sd3_geneval_flowrdm_selection.yaml` | 500 | GenEval 0.967 |

```bash
python scripts/flowrdm/weights.py list                              # the adapters and the evaluations stored with them
python scripts/flowrdm/weights.py download sd3_multireward_flowrdm  # -> weights/sd3_multireward_flowrdm/, every file checked by SHA256

# images for your prompts
python scripts/flowrdm/generate.py --weights weights/sd3_multireward_flowrdm --prompt "a photo of two pizzas" --samples 4 \
  --output samples/flowrdm
python scripts/flowrdm/generate.py --model sd3 --prompt "a photo of two pizzas" --samples 4 --output samples/base   # the base model, same noise

# the evaluation of the tables: the 2,212 evaluation images and the rewards of the recipe, one process per GPU
FLOWRDM_ENV=/path/to/env.sh CONFIG=configs/flowrdm/sd3_multireward_flowrdm.yaml \
  WEIGHTS=$PWD/weights/sd3_multireward_flowrdm bash scripts/flowrdm/evaluate.sh
```

**Generation.** `generate.py` attaches the adapter to the transformer of its base model and draws with the diffusers
pipeline of that model at the settings of the evaluations (512 x 512; SD3.5-Medium: 40 steps without classifier-free
guidance; FLUX.1-dev: 28 steps at guidance scale 3.5). It needs torch, diffusers and peft; the base model is read from
`--base`, from `SD3_MODEL` / `FLUX_MODEL` of the env file, or from Hugging Face at the revision the adapters were trained
on. The same in Python:

```python
import torch
from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
from peft import PeftModel

base, revision = "stabilityai/stable-diffusion-3.5-medium", "b940f670f0eda2d07fbb75229e779da1ad11eb80"
transformer = SD3Transformer2DModel.from_pretrained(base, subfolder="transformer", revision=revision, torch_dtype=torch.float16)
transformer = PeftModel.from_pretrained(transformer, "weights/sd3_multireward_flowrdm")
pipeline = StableDiffusion3Pipeline.from_pretrained(base, revision=revision, transformer=transformer, torch_dtype=torch.float16).to("cuda")
image = pipeline("a photo of two pizzas", height=512, width=512, num_inference_steps=40, guidance_scale=1.0, max_sequence_length=128).images[0]
```

**Evaluation.** `evaluate.sh` needs the training environment and the env file of the launchers (Setup above; the reward
models are downloaded as for training). It loads the adapter into the policy that the recipe builds and runs the
evaluation that a training run performs every 50 updates, so it writes the directory of a training run,
`$OUTPUT_ROOT/eval_<adapter>/run/evaluation/step-<update>/adapter/` with one image per row, `manifest.json` and
`summary.json`, and prints every reward next to the value that the training run stored for this adapter. `SHARDS` (default
24) is the number of GPUs of that training run: the rows are split and batched as the run split and batched them. Use
`SHARDS=48` for `flux_multireward_flowrdm`, which was trained on 48 GPUs. The split does not depend on the
number of GPUs of the machine that evaluates; on one node with 8 GPUs the evaluation of each released adapter gives the
images of the paper's run, file for file ([`VERIFICATION.md`](VERIFICATION.md), section 4). It also runs under Slurm on
one node; the header of the script has the command.

An adapter of your own run has the same format: `python -m visual_rl.export` writes it from a checkpoint
([`docs/model-export.md`](docs/model-export.md)), and `generate.py` and `evaluate.sh` take its folder.

## Tests

```bash
pytest tests/test_flowrdm.py tests/test_flowrdm_weights.py     # CPU, about a minute (needs the diffusers extra and pytest)
```
