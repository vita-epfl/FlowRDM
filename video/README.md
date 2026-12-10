# Video generation

The video experiments of the paper: text-to-video post-training of Wan2.2-TI2V-5B (with the VideoReward reward, and at
the setting of the Wan2.2 release), post-training of the world model Cosmos3 (video-to-video) on simulated clips, and
test-time reinforcement learning on Cosmos3-Nano.

All of them train on DiffusionART at commit `b51e6ec`, so the training code is in [`../visual/`](../visual/VIDEO.md):
the FlowRDM objective for video, the Wan2.2 and Cosmos3 backends, the rewards, the recipes and the launchers. This
folder holds what surrounds a training run: data preparation, sampling outside the trainer, and the evaluations that
produce the numbers of the paper.

| Here | What |
|---|---|
| [`wan22/`](wan22) | Wan2.2 with VideoReward: curves against training GPU hours and the paired comparisons |
| [`wan22_release/`](wan22_release) | Wan2.2 at its release setting: prompts, export for the released inference code, generation, pairwise judge, VideoScore2 |
| [`world_model/`](world_model) | Cosmos3: simulated clip set and references of the physics reward, test-time caches, samplers, weight averaging, Physics-IQ table and best-of-eight |
| [`weights.py`](weights.py), [`weights.json`](weights.json) | The released post-trained models: download and check; their evaluation is `evaluate.sh` in `wan22_release/` and `world_model/` |
| [`tests/`](tests) | CPU tests of these tools |
| [`VERIFICATION.md`](VERIFICATION.md) | How the code of the video part was checked against the paper's runs |
| [`../visual/VIDEO.md`](../visual/VIDEO.md) | The training code: what FlowRDM adds for video, environment, launch |

The choices of this task in the terms of the method are in [`docs/method.md`](../docs/method.md), "Choices per task".

## Results and recipes

Recipes are in [`../visual/configs/flowrdm/video/`](../visual/configs/flowrdm/video). Every post-trained row is one
training run with the seed of its recipe; the rows of the test-time table are means of two runs of a recipe.

### Wan2.2 with VideoReward (figure "Text-to-video post-training", appendix table)

81 frames at 480 x 832, 16-step sampler, no classifier-free guidance, full fine-tuning. Evaluation on 100 prompts
excluded from training with a 30-step sampler and one noise seed. VQ, MQ and TA are the normalized VideoReward scores,
Reward = 0.2 VQ + 0.1 MQ + 0.7 TA is the training reward. The rows are the last evaluation within 200 training GPU hours.

| Method | VQ | MQ | TA | Reward | Updates | GPUs | GPU h per update | Config |
|---|---|---|---|---|---|---|---|---|
| Wan2.2 | -1.05 | -0.98 | -1.82 | -1.59 | | | | |
| Flow-GRPO-Fast | -0.19 | -0.49 | -0.80 | -0.65 | 900 | 32 | 0.23 | `wan22_videoreward_grpo_fast.yaml` |
| DiffusionNFT | -1.00 | 0.22 | -2.41 | -1.87 | 240 | 32 | 0.85 | `wan22_videoreward_nft.yaml` |
| DiffusionART | 2.42 | **1.65** | -0.61 | 0.22 | 200 | 64 | 1.03 | `wan22_videoreward_art.yaml` |
| **FlowRDM** | **3.16** | 1.45 | **-0.37** | **0.52** | 140 | 64 | 1.45 | `wan22_videoreward_flowrdm.yaml` |

Paired over the 100 prompts, FlowRDM ends 0.29 above DiffusionART (95 % bootstrap interval 0.20 to 0.38) at 204
against 207 training GPU hours and passes DiffusionART's final reward after 105 GPU hours. After the same 140 updates
DiffusionART is at 0.07, 0.45 below FlowRDM (0.38 to 0.53). Flow-GRPO-Fast and DiffusionNFT use the settings of the
DiffusionART paper for HunyuanVideo.

### Wan2.2 at its release setting (table "Blind pairwise preference")

121 frames at 1280 x 704, 50 UniPC steps with shift 5, guidance 5 with the release's negative prompt, for the rollouts
and the evaluation; prompts of Movie Gen Video Bench through the prompt extension of the release, 875 for training and
128 for evaluation; reward 0.5 HPSv3 (content-free prompt) + 0.5 HPSv3 (the video's prompt) + VideoReward text
alignment, each in units of its standard deviation among base-model samples of one prompt; 24 updates on 128 GPUs.
Share of pairs (%) in which the judge prefers the first model, a tie as half, 95 % bootstrap interval in parentheses.

| Preferred | Overall | Visual | Motion | Text | Pairs | Config |
|---|---|---|---|---|---|---|
| FlowRDM over Wan2.2 | 78 (73 to 83) | 87 | 65 | 70 | 256: two seeds, the inference code released with Wan2.2 | `wan22_release_flowrdm.yaml` |
| FlowRDM over DiffusionART | 62 (53 to 70) | 60 | 49 | 64 | 128: the evaluation of the training loop, one noise per prompt | `wan22_release_flowrdm.yaml`, `wan22_release_art.yaml` |

VideoScore2 on the 256 videos of the first row: 4.52 to 4.78 in visual quality, 4.13 to 4.25 in text alignment, 4.10
to 4.33 in physical consistency (paired gains 0.26, 0.12, 0.22 with intervals 0.19 to 0.33, 0.04 to 0.20, 0.13 to
0.31). In the comparison of the second row the reward on the evaluation prompts rises by 1.62 for FlowRDM and by 1.07
for DiffusionART; the two runs of that comparison differ from these recipes in one setting
([`VERIFICATION.md`](VERIFICATION.md), section 2).

### Cosmos3 on simulated clips (table "Post-training of Cosmos3 on simulated clips", teaser)

336 simulated clips, 117 frames at 1280 x 720 with 21 input frames; reward: the Physics-IQ score against the simulated
continuation; 64 inputs with 16 samples per rollout, four updates per rollout, 128 GPUs. Physics-IQ (Verified,
video-to-video) with the inference code released with Cosmos3 and the official evaluator: means over four sampling
seeds, the Verified score with its standard deviation.

| Model | ST | S | WS | MSE | Verified | Updates | Config |
|---|---|---|---|---|---|---|---|
| Cosmos3-Super | 53.5 | 71.0 | 61.2 | 49.9 | 58.89 ± 1.43 | | |
| + DiffusionART | 63.3 | 72.5 | 63.6 | 54.3 | 63.42 ± 0.93 | 8 | `cosmos3_super_art.yaml` |
| + FlowRDM | **63.6** | 72.2 | 63.9 | 54.8 | 63.64 ± 0.68 | 8 | `cosmos3_super_flowrdm.yaml` |
| + FlowRDM, three runs averaged | **63.6** | **72.7** | **64.7** | **55.7** | **64.16 ± 0.48** | 8 | the two above and `cosmos3_super_latent.yaml` |
| Cosmos3-Nano | 52.6 | 67.4 | 57.3 | 45.9 | 55.79 ± 0.91 | | |
| + DiffusionART | 57.0 | 69.5 | 59.3 | 48.0 | 58.44 ± 0.93 | 32 | `cosmos3_nano_art.yaml` |
| + FlowRDM | **62.7** | 70.7 | 62.8 | 47.1 | 60.84 ± 0.24 | 32 | `cosmos3_nano_flowrdm.yaml` |
| + FlowRDM, three runs averaged | 60.7 | **71.0** | **62.9** | **48.8** | **60.86 ± 0.57** | 32 | the two above and `cosmos3_nano_latent.yaml` |

Paired over the 198 items (item scores averaged over the four seeds, 95 % bootstrap intervals): on Cosmos3-Nano FlowRDM
is 5.05 above the base model (3.79 to 6.37) and 2.40 above DiffusionART (1.47 to 3.36); on Cosmos3-Super FlowRDM is
4.74 above the base model (3.50 to 6.03), and the average is 5.27 above the base model (4.06 to 6.51) and 0.53 above
FlowRDM (0.05 to 1.04).

Best of eight samples per item for the weight-averaged models (`physics_iq.py best-of-n`: the sample that agrees most
with the other seven, without ground truth): **67.87** (Cosmos3-Super) and **63.39** (Cosmos3-Nano). The leaderboard
of Physics-IQ Verified lists 66.10 for its best entry, and 65.47 and 61.83 for the base models with best of eight.

### Cosmos3-Nano at test time (appendix table "Test-time post-training")

The prompts and input videos of the 198 Physics-IQ items; reward: agreement of a sample's motion masks with four
samples of the base model, no ground truth; flow-matching term on those samples; 32 inputs with 16 samples per
rollout, 6 updates on 64 GPUs. Sampled with the Cosmos3 pipeline of the diffusers library at one sampling seed (42);
mean of two training runs.

| Model | ST | S | WS | MSE | Verified | Config |
|---|---|---|---|---|---|---|
| Cosmos3-Nano | 51.3 | 70.8 | 60.8 | 46.1 | 57.24 | |
| + DiffusionART | 57.0 | 70.9 | 61.5 | 46.5 | 58.99 | `cosmos3_nano_test_time_art.yaml` |
| + FlowRDM, latents only | 55.2 | 71.3 | 62.4 | 49.2 | 59.53 | `cosmos3_nano_test_time_latent.yaml` |
| + FlowRDM | **62.0** | **72.6** | **64.5** | **50.1** | **62.30** | `cosmos3_nano_test_time_flowrdm.yaml` |

Paired over the 198 items, FlowRDM is 5.10 and 5.01 above the base model in the two training runs (3.34 to 6.83 and
3.26 to 6.75) and 4.09 and 2.53 above DiffusionART (2.64 to 5.57 and 1.14 to 3.99). The second run of a recipe is the
same recipe run again.

## Environment

Training: [`../visual/VIDEO.md`](../visual/VIDEO.md), "Setup". The tools of this folder run in the same environments
(`PYTHONPATH=visual/src` for those that use the physics reward) and call these releases, which are not part of the
repository:

| Used for | Release |
|---|---|
| Physics-IQ scores | the benchmark's code and data, [google-deepmind/physics-IQ-benchmark](https://github.com/google-deepmind/physics-IQ-benchmark) at commit `d3f3de1` (the Verified variant with the Cosmos3 entries), and the `descriptions.csv` of its Cosmos3 video-to-video entry |
| Cosmos3 sampling for the simulated-clip table and best-of-eight | the inference code released with Cosmos3, cosmos-framework at commit `e40831f`, in its own environment |
| Wan2.2 at its release setting, first row | the Wan2.2 release (code and the `Wan2.2-TI2V-5B` checkpoint), Qwen2.5-14B-Instruct for the prompt extension |
| Simulated clips | `nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes` (shard 00000 of the families bowling, dominoes, billiards, objects_falling, rolling_ramp_obstruct, towers: videos and captions) |
| Movie Gen Video Bench | [facebookresearch/MovieGenBench](https://github.com/facebookresearch/MovieGenBench), `benchmark/MovieGenVideoBenchWithTag.csv` |
| VideoScore2 | its released checkpoint and reference inference (qwen-vl-utils) |
| Prompts of the simulated clips, pairwise judge | GPT-6-Astra through the Codex command-line client |

## Released weights

Three post-trained models of the paper are in the folder `video/` of the weights repository `epfl-vita/flowrdm-weights` on the Hugging Face
Hub (`--repo` or `FLOWRDM_VIDEO_WEIGHTS` names another one). The repository is private: log in with `hf auth login` or
set `HF_TOKEN`. [`weights.json`](weights.json) is the manifest of that folder: every file with its size and
sha256, and per model the base model with the revision it was trained from.

| Model | Result of the paper | Files | Base model |
|---|---|---|---|
| `wan22_release` | FlowRDM over Wan2.2: 78 (73 to 83) | `wan22_release/flowrdm.safetensors`, 20.0 GB: the transformer after 24 updates under the parameter names of the Wan2.2 release; `wan22_release/evaluation_prompts.jsonl`: the 128 extended evaluation prompts | `Wan-AI/Wan2.2-TI2V-5B` |
| `cosmos3_nano` | Cosmos3-Nano + FlowRDM, three runs averaged: 60.86 ± 0.57, best of eight 63.39 | `cosmos3_nano/averaged/transformer/`, 30.3 GB: the transformer in the layout of the base model's `transformer` folder | `nvidia/Cosmos3-Nano` |
| `cosmos3_super` | Cosmos3-Super + FlowRDM, three runs averaged: 64.16 ± 0.48, best of eight 67.87 | `cosmos3_super/averaged/transformer/`, 128.0 GB: the transformer in the layout of the base model's `transformer` folder | `nvidia/Cosmos3-Super` |

```bash
# in video/, with huggingface_hub installed and an access token for the weights repository
python weights.py list
python weights.py download wan22_release cosmos3_nano --out <weights>     # compares every file with weights.json
python weights.py check wan22_release cosmos3_nano --out <weights>        # the same comparison without the network
python weights.py download cosmos3_super --out <weights>                  # the 27 files of Cosmos3-Super, 128 GB
```

The models are sampled with the inference code released with their base model ("Environment"), which reads the
other parts (text encoder, VAE) from the base model.

**Wan2.2.** `generate_released.py` loads the weights over the transformer of the base checkpoint; `evaluate.sh` is
the evaluation of the table's first row on the GPUs of one machine: the base model and the weights on the 128 prompts
with the seeds 0 and 1 (256 videos per model), VideoScore2 with its summary, and the pairs of the judge.

```bash
cd wan22_release
python generate_released.py --wan22 <checkout> --checkpoint <Wan2.2-TI2V-5B> --weights <weights>/wan22_release/flowrdm.safetensors \
  --prompts <weights>/wan22_release/evaluation_prompts.jsonl --out <dir> --seeds 0      # or any file of {"id", "prompt"} rows
WAN22_CODE=<checkout> WAN22_CHECKPOINT=<Wan2.2-TI2V-5B> WEIGHTS=<weights>/wan22_release OUT=<out> VIDEOSCORE2=<VideoScore2> bash evaluate.sh
python judge.py judge --pairs <out>/pairs.jsonl --out <out>/answers.jsonl && python judge.py summary <out>/answers.jsonl
```

The model was trained on prompts in the form that the prompt extension of the release gives them
(`prompts.py extend`). Where the flash-attn package of the release's requirements is not installed,
`generate_released.py` computes the release's attention call with torch (`sdpa_attention.py`); the videos of the
paper were generated this way.

**Cosmos3-Nano and Cosmos3-Super.** `evaluate.sh` is the protocol of the simulated-clip table on one machine: per sampling seed (0 to
3) the 198 Physics-IQ items through the released inference code with one process per GPU, the official evaluator,
and the row of the table. Its two stages can run in different jobs (`STAGES=sample` on the GPUs, `STAGES=score` on
CPU cores).

```bash
cd world_model
COSMOS_FRAMEWORK=<checkout> COSMOS_PYTHON=<python> COSMOS3_MODEL=<snapshot of Cosmos3-Nano> WEIGHTS=<weights>/cosmos3_nano/averaged \
  NAME=nano-averaged DESCRIPTIONS=descriptions.csv CLIPS=<conditioning clips> \
  PHYSICS_IQ=<checkout> PHYSICS_IQ_DATA=<data> PHYSICS_IQ_PYTHON=<python> OUT=<out> bash evaluate.sh
```

Cosmos3-Super: `COSMOS3_MODEL=<snapshot of Cosmos3-Super> WEIGHTS=<weights>/cosmos3_super/averaged NAME=super-averaged`
with the `descriptions.csv` of the benchmark's Cosmos3-Super entry; the rest is the same.

The row of the base model: `CHECKPOINT=<snapshot of Cosmos3-Nano> NAME=nano-base` in place of `WEIGHTS`. Best of
eight: `SEEDS="42 0 1 2 3 4 5 6"`, then `physics_iq.py best-of-n` on the eight evaluation names as in "Reproduce".

## Reproduce

`$V` is `configs/flowrdm/video`, relative to `visual/`; training commands are run in `visual/` with the launcher
([`../visual/scripts/flowrdm/video/README.md`](../visual/scripts/flowrdm/video/README.md)), tool commands in the
tool's folder. `FLOWRDM_ENV` is the site env file.

### Wan2.2 with VideoReward

```bash
# 1. prompts: the raw training and evaluation manifests of DiffusionART's video recipes (visual/docs/video-installation.md:
#    50,000 training prompts, the 100 VidProM evaluation prompts), conditioned for Wan2.2
python -m visual_rl.models.wan22_assets --manifest <raw train.jsonl> --sha256 <sha256> --model-root $WAN22_MODEL \
  --revision $WAN22_REVISION --output <wan22-train>           # and the same for the evaluation manifest
# 2. train (64 GPUs; 32 GPUs for grpo_fast and nft)
FLOWRDM_ENV=env.sh CONFIG=$V/wan22_videoreward_flowrdm.yaml TOTAL=140 CHUNK=40 CHAIN_LEFT=3 sbatch -N 16 ... scripts/flowrdm/video/train_slurm.sbatch
FLOWRDM_ENV=env.sh CONFIG=$V/wan22_videoreward_art.yaml TOTAL=200 CHUNK=60 CHAIN_LEFT=3 sbatch -N 16 ... scripts/flowrdm/video/train_slurm.sbatch
FLOWRDM_ENV=env.sh CONFIG=$V/wan22_videoreward_grpo_fast.yaml TOTAL=900 CHUNK=300 CHAIN_LEFT=2 sbatch -N 8 ... scripts/flowrdm/video/train_slurm.sbatch
FLOWRDM_ENV=env.sh CONFIG=$V/wan22_videoreward_nft.yaml TOTAL=240 CHUNK=80 CHAIN_LEFT=2 sbatch -N 8 ... scripts/flowrdm/video/train_slurm.sbatch
# 3. the table, the paired differences and the curves (the runs evaluate themselves every 20 or 40 updates)
python wan22/curves.py FlowRDM=<run> DiffusionART=<run> Flow-GRPO-Fast=<run> DiffusionNFT=<run> --csv curves.csv
```

### Wan2.2 at its release setting

```bash
cd wan22_release
# 1. prompts: split, prompt extension (the paper: 4 shards, batch 8, seed 0), source manifests, conditioning
python prompts.py split --benchmark MovieGenVideoBenchWithTag.csv --out <prompts>
python prompts.py extend --wan22 <Wan2.2 checkout> --model <Qwen2.5-14B-Instruct> --src <prompts>/train_raw.jsonl --out <prompts>/train_ext.jsonl --shard 0 --shards 4
python prompts.py manifest --src <prompts>/train_ext.jsonl --out <prompts>/train_src.jsonl       # then wan22_assets as above
# 2. train (128 GPUs): wan22_release_flowrdm, and wan22_release_art for the second row
FLOWRDM_ENV=env.sh CONFIG=$V/wan22_release_flowrdm.yaml TOTAL=24 CHUNK=8 CHAIN_LEFT=2 sbatch -N 32 ... scripts/flowrdm/video/train_slurm.sbatch
# 3. first row: export the checkpoint after 24 updates, generate with the released code (seeds 0 and 1), judge, VideoScore2
python export_weights.py merge <run>/checkpoints/step-000000024-* merged.safetensors --snapshot $WAN22_MODEL
python export_weights.py rename merged.safetensors flowrdm.safetensors
python generate_released.py --wan22 <checkout> --checkpoint <Wan2.2-TI2V-5B> --prompts <prompts>/evaluation_ext.jsonl --out gen/base --seeds 0 1
python generate_released.py --wan22 <checkout> --checkpoint <Wan2.2-TI2V-5B> --prompts <prompts>/evaluation_ext.jsonl --out gen/flowrdm --seeds 0 1 --weights flowrdm.safetensors
python judge.py pairs --prompts <prompts>/evaluation_ext.jsonl --x gen/flowrdm --y gen/base --seeds 0 1 --out pairs.jsonl
python judge.py judge --pairs pairs.jsonl --out answers.jsonl && python judge.py summary answers.jsonl
python videoscore2.py score --model <VideoScore2> --prompts <prompts>/evaluation_ext.jsonl --videos gen/flowrdm --out vs2_flowrdm.jsonl
python videoscore2.py score --model <VideoScore2> --prompts <prompts>/evaluation_ext.jsonl --videos gen/base --out vs2_base_a.jsonl   # and --seed 1 -> vs2_base_b.jsonl
python videoscore2.py summary --model-scores vs2_flowrdm.jsonl --base-scores vs2_base_a.jsonl vs2_base_b.jsonl
# 4. second row: the evaluations of the FlowRDM run and of the DiffusionART run after 24 updates
python judge.py pairs --x <flowrdm run> --x-step 24 --y <art run> --y-step 24 --out pairs.jsonl     # then judge and summary
```

### Cosmos3 on simulated clips

```bash
cd world_model
# 1. clips with their continuation references, prompts, conditioning (once per model: Nano and Super)
PYTHONPATH=../../visual/src python simulated_clips.py --source <scenes> --out <set> --runs 100 --train 80 --val 6 --settled 4 --settled-val 1 \
  --families bowling dominoes billiards objects_falling rolling_ramp_obstruct towers --train-per-family objects_falling=24 rolling_ramp_obstruct=24 towers=24
python inputs_manifest.py --descriptions descriptions.csv --clips <24 fps take-1 conditioning clips> --out <items>/prompts_src.jsonl   # the format examples
python clip_prompts.py --data <set> --examples <items>/prompts_src.jsonl --apply
python -m visual_rl.models.cosmos3_assets --manifest <set>/prompts_src.train.up.jsonl --sha256 <sha256> --model-root $COSMOS3_MODEL \
  --revision $COSMOS3_REVISION --output <set>/cond --num-frames 117 --cond-latent-frames 6
#    env: COSMOS3_TRAIN_MANIFEST=<set>/cond/prompts.jsonl, COSMOS3_REFERENCE=<set>/truth
# 2. train three runs per model (128 GPUs): flowrdm, latent, art; Super 8 updates, Nano 32
FLOWRDM_ENV=env.sh CONFIG=$V/cosmos3_nano_flowrdm.yaml TOTAL=32 CHUNK=16 CHAIN_LEFT=1 sbatch -N 32 ... scripts/flowrdm/video/train_slurm.sbatch
# 3. average the three exports after the last update; make an export loadable by the released inference code
python average_weights.py <average> <flowrdm run>/export/step-000000032 <latent run>/export/step-000000032 <art run>/export/step-000000032
python released_view.py <average or export> <view> --base $COSMOS3_MODEL
# 4. sample the 198 items with the released inference code, one run per sampling seed (0 to 3; 42 and 0 to 6 for best of eight)
python released_inputs.py --descriptions descriptions.csv --clips <conditioning clips> --out <run>/inputs --seed 0 --shards <GPUs>
INPUTS=<run>/inputs CHECKPOINT=<view> OUT=<run> COSMOS_FRAMEWORK=<checkout> COSMOS_PYTHON=<python> srun --ntasks-per-node=<GPUs> bash released_generate.sh
# 5. score <run>/5s with the official evaluator under an evaluation name, then the table and best of eight
python physiq/run_physics_iq.py --input_folders <inputs>/<name> --output_folder <results> --descriptions_file descriptions/best_practice/descriptions_base.csv --benchmark_base_folder <data>
python physics_iq.py table --benchmark <checkout> --results <results> --descriptions descriptions.csv "Cosmos3-Nano=<base>-s{seed}" "DiffusionART=<art>-s{seed}" "FlowRDM=<flowrdm>-s{seed}" "averaged=<average>-s{seed}" --pair FlowRDM DiffusionART
python physics_iq.py best-of-n --benchmark <checkout> --data <data>/physics-IQ-benchmark-verified --results <results> --inputs <inputs> --descriptions descriptions.csv \
  --runs <average>-s42 <average>-s0 ... <average>-s6 --out picks.json --pick-out <picked>      # then score <picked>/5s with the evaluator
#    the selection reads the generated videos and the evaluator's masks of them alone: per metric the rank of each
#    sample's mean agreement with the other samples, then the sample with the largest sum of the four ranks
```

### Cosmos3-Nano at test time

```bash
cd world_model
# 1. the benchmark's items as inputs, and four samples of the base model for each (seeds 0 to 3) with their latents
python inputs_manifest.py --descriptions descriptions.csv --clips <conditioning clips> --out <items>/prompts_src.jsonl
python -m visual_rl.models.cosmos3_assets --manifest <items>/prompts_src.jsonl --sha256 <sha256> --model-root $COSMOS3_MODEL \
  --revision $COSMOS3_REVISION --output <items>/cond --num-frames 189 --cond-latent-frames 18
srun --ntasks-per-node=<GPUs> python generate_diffusers.py --model $COSMOS3_MODEL --descriptions descriptions.csv --cond-videos <conditioning clips> --out <base>-s0 --seed 0 --save-latents
PYTHONPATH=../../visual/src python reference_cache.py agreement --manifest <items>/cond/prompts.jsonl --out <masks> --samples <base>-s0/5s <base>-s1/5s <base>-s2/5s <base>-s3/5s
python sample_cache.py --runs <base>-s0 <base>-s1 <base>-s2 <base>-s3 --manifest <items>/cond/prompts.jsonl --revision $COSMOS3_REVISION --out <samples>
#    env: COSMOS3_TRAIN_MANIFEST=<items>/cond/prompts.jsonl, COSMOS3_REFERENCE=<masks>, COSMOS3_BASE_SAMPLES=<samples>
# 2. train (64 GPUs, 6 updates), each recipe twice
FLOWRDM_ENV=env.sh CONFIG=$V/cosmos3_nano_test_time_flowrdm.yaml TOTAL=6 CHUNK=6 sbatch -N 16 ... scripts/flowrdm/video/train_slurm.sbatch
# 3. sample the export with the diffusers pipeline at seed 42, score with the evaluator, table over the two runs
srun --ntasks-per-node=<GPUs> python generate_diffusers.py --model <run>/export/step-000000006 --descriptions descriptions.csv --cond-videos <conditioning clips> --out <gen> --seed 42
python physics_iq.py table --benchmark <checkout> --results <results> --descriptions descriptions.csv "Cosmos3-Nano=<base>-s42" "FlowRDM=<run 1>,<run 2>" "DiffusionART=<run 1>,<run 2>"
```

## Tests

```bash
PYTHONPATH=visual/src python -m pytest video/tests     # from the repository root; CPU, about half a minute
```
