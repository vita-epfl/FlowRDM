# Verification of the video code

The results of the paper were produced with research code that carried many more options and is kept outside this
repository. This file records how the code of the video part (the training code in `visual/` and the tools in this
folder) was checked against it and against the files of the paper's runs.

## 1. The same toy run in both codes

A recipe at toy size (three rollouts on CPU processes under FSDP, a tiny transformer, 2 to 4 prompts with 4 or 8
samples, a deterministic reward on the final latents) was run in the research code and in this code, with
the options written in each code's own names. Compared: every parameter of every rank after every update and every
logged value of every update that both codes log.

| Model | Ranks | Case | Result |
|---|---|---|---|
| stub of the runner's own backend | 4 | latent and video entries, Gaussian kernel, regularized witness weights, the cross-prompt term (the Wan2.2 VideoReward recipe) | equal |
| | 4 | DiffusionART in the same loop (linear kernel on the latent) | equal |
| | 8 | the velocity penalty with its adaptation, four updates per rollout, shared windows, the filters of the video-stream direction (the release-setting and world-model recipes) | equal |
| | 8 | the same with the latent entries alone; the same with the linear kernel | equal |
| | 4 | the penalty with two updates per rollout, no shared windows (the test-time recipes) | equal |
| | 2 | two whole prompt groups per rank; one whole group per rank | equal |
| tiny Wan2.2 transformer | 4 | no guidance, Euler rollouts: FlowRDM with both families and the cross-prompt term; DiffusionART | equal |
| | 8 | guidance 5, UniPC rollouts, the precision of the release, the penalty, shared windows: FlowRDM; DiffusionART | equal |
| | 2 | Flow-GRPO-Fast; DiffusionNFT, with the algorithm options of the paper's runs | equal |
| stub of the Cosmos3 packed-sequence transformer | 8 | Cosmos3-Super recipe: both families, the penalty, shared windows, split guidance | equal |
| | 8 | Cosmos3-Nano recipes: FlowRDM, latent entries alone, DiffusionART | equal |
| | 4 | test-time recipes with the flow-matching term on stored samples: FlowRDM; DiffusionART; latent entries with a microbatch of two | equal |

"Equal" means a maximum absolute difference of 0 in every parameter and every logged value, in all 21 cases. The
mechanisms are active in these runs: the cross-prompt term has a non-zero weight, the penalty weight moves down and
up, items are shared between ranks, and the video-stream entries are pulled back through the transformer.

The physics reward was compared on the reference caches of the paper's runs: six clips scored against the
continuations of simulated clips and six against the masks of base-model samples give the same rewards in both
codes (difference 0).

## 2. The recipes against the settings of the paper's runs

Every run of the paper stored its resolved configuration. Each of the 15 recipes in `visual/configs/flowrdm/video/`
was loaded as the trainer loads it and compared with the stored configuration of its run: the `flowrdm` block after
translating the research option names and filling in the research defaults on both sides, the other sections (model,
reward, data, sampling, optimizer, evaluation) leaf by leaf. Options of the research code that this code fixes hold
the fixed value in every run. Fourteen recipes agree with their runs in every value, and so do the three second runs
of the test-time table with their recipes.

The two runs of the comparison of FlowRDM with DiffusionART at the release setting (second row of the preference
table) were trained with `velocity_penalty.target: 0.12`. The recipes of the release setting hold 0.24, the value of
the run of the first row, for both methods; `wan22_release_flowrdm.yaml` and `wan22_release_art.yaml` agree with
those two runs in every other value. In all: 19 comparisons, 17 without a difference and 2 with this one.

A changed value in a recipe is reported by the comparison (checked with altered copies). Not compared, because they
describe one launch and not the recipe: the name and output directory of a run and the schedule of checkpoints and of
the jobs that a run was split into.

## 3. The real models against the paper's runs

A recipe was started on the paper's GPU layout with the paper's seed and compared with the first updates of the
paper's run. Differences are relative.

| Recipe | GPUs | Evaluation at update 0 | Rewards of the first rollout | Discrepancies of the entries | Loss, update 1 | Loss, update 2 |
|---|---|---|---|---|---|---|
| `wan22_videoreward_flowrdm` | 64 | equal (100 prompts, all scores) | equal (all scores) | 7 entries, at most 3e-16 | 5.2e-8 | 1.8e-3 |
| `wan22_release_flowrdm` | 128 | equal (128 prompts, all five scores) | equal (all five scores) | 7 entries, at most 3e-16 | 3.3e-7 | 6.3e-4 |
| `cosmos3_nano_flowrdm` | 128 | none in the recipe | equal | 7 entries, at most 2e-16 | 2e-7 to 4e-6 | 4e-4 to 5e-3 |
| `cosmos3_nano_test_time_flowrdm` | 64 | none in the recipe | equal | 7 entries, at most 2e-16 | 3.4e-7 | 6.4e-3 |

The counts of trained items, padding passes, shared items (672 of 896 per update in the release-setting run) and
pull-backs equal the paper run's in every update, and so does the flow-matching loss of the test-time run at update 1.

After the first update two runs of one code, recipe and seed no longer agree to more digits. The reference is the
research code itself: three further runs of it with the Cosmos3-Nano recipe differ from the paper's run by 1e-6 to
4e-6 in the loss of update 1 and by 8e-4 to 4e-3 in that of update 2; the two training runs of a test-time recipe,
which have one seed, differ by 8e-7 and by 4e-4 to 1.4e-2, with equal rewards in the first rollout and 0.4247
against 0.4255 in the second.

**Later updates.** The test-time run reaches the second rollout with reward 0.4253 (0.4247 and 0.4255 in the paper's
two runs), the penalty weight goes from 1 to 0.667 as in the paper's run, and the losses of updates 3 and 4 differ by
2e-3 and 4e-3. The row of `cosmos3_nano_flowrdm` holds nine runs of this code, compared here with the three further
runs of the research code, all against the paper's run:

| Value | This code | Research code |
|---|---|---|
| Loss, update 3 | 7e-3 to 4e-2 | 1e-2 to 4e-2 |
| Loss, update 4 | 2e-4 to 5e-3 | 1e-3 to 6e-3 |
| Gradient norm before clipping, updates 1, 2 and 4 | at most 2e-3, 6e-3 and 7e-2 | at most 2e-3, 2e-2 and 5e-2 |
| Gradient norm before clipping, update 3 (289 in the paper's run) | 245 to 303 in seven runs; 1019 and 1729 in two | 258 to 322 |

Update 3 follows the first two optimizer steps: the loss rises to between 3.3 and 3.5 and is back at 0.96 at
update 4. Its gradient norm is a property of the weights that the two steps leave: evaluated again at the same
weights it is reproduced to 3e-4. These weights depend on the rounding of the two steps. In two jobs of each code,
updates 1 and 2 were carried out again from the initial weights with the same items, and the gradient of update 3
was evaluated after each repetition:

| Code | Repetitions | Loss, update 3 | Gradient norm before clipping, update 3 |
|---|---|---|---|
| This code | 24 | 3.34 to 3.49 | 230 to 284 in 22 repetitions; 776 and 4884 in two |
| Research code | 24 | 3.32 to 3.50 | 231 to 311 in 23 repetitions; 882 in one |

In the three repetitions with a large norm, the losses of the items differ from those of another repetition as they
do between two of the others (medians of 0.3 to 6%), and every item has a larger gradient (2.6, 2.9 and 16 times at
the median of the 830 items). The additional gradient lies in the weights that the text stream passes before
layer 16: the token embedding, layers 0 to 14, and the query and key projections of layer 15. The weights of the
generation stream and of layers 16 to 35 have the gradient of the other repetitions. The values 1019 and 1729 of the
table above lie in this range, and the two runs agree with the other runs in every other value of the four updates.

Two of the nine runs continued through the second rollout (updates 5 to 8); the further runs of the research code
stop before it. In both, the penalty weight goes from 1 to 0.667 on 3,347 penalty items, as in the paper's run.

| Run of this code | Reward of the second rollout (0.4348 in the paper's run) | Loss, updates 5 to 8 |
|---|---|---|
| gradient norm 261 at update 3 | 0.4338 | 2e-4, 5e-3, 2e-4, 1.1e-2 |
| gradient norm 1019 at update 3 | 0.4374 | 1e-3, 1.7e-2, 2.5e-2, 3.7e-2 |

With a recorder on the loss of every pass, a run of each code evaluates the same 896 items with the same weights in
each of the four updates. The losses per item differ by at most 6e-4 at update 1 and by a median of 2e-2 at update 3,
and the mask of the regression differs in 3 of 847 items at update 2, in none at update 3 and in 4 of 834 at
update 4.

**Launcher.** `visual/scripts/flowrdm/video/train_slurm.sbatch` was run on two nodes with the Wan2.2 FlowRDM recipe
at four prompts per rollout: a first job trained updates 1 and 2 and wrote a checkpoint, queued its continuation
itself, and the continuation resumed and trained updates 3 and 4.

## 4. The tools against the files of the paper's runs

| Tool | Check | Result |
|---|---|---|
| `wan22/curves.py` | the four runs of the VideoReward experiment | the 67 evaluation rows (GPU hours, reward, VQ, MQ, TA) equal the paper's data; table rows, paired differences, cost per update and the crossing at 105 GPU hours as in the paper |
| `wan22_release/prompts.py` | split and source manifests | the 128 evaluation and 875 training rows and both source manifests equal those of the paper's runs |
| `wan22_release/export_weights.py` | a 128-rank checkpoint of a paper run | the merged weights (825 tensors) and the renamed weights equal the files that the paper's videos were generated from |
| `wan22_release/judge.py` | pair construction, A / B assignment and summary on the paper's answers | pairs equal (256 and 128), assignment equal, 78 (73 to 83) / 87 / 65 / 70 and 62 (53 to 70) / 60 / 49 / 64 |
| `wan22_release/videoscore2.py` | summary on the paper's score files | 4.52 to 4.78, 4.13 to 4.25, 4.10 to 4.33 with the paper's intervals |
| `world_model/simulated_clips.py` | the first 8 simulation runs of two scene families, built again | 30 clips of the paper's set: manifest rows, clip files (SHA-256) and continuation references equal |
| `world_model/reference_cache.py` | 6 inputs with 4 base-model samples each | equal to the paper's references |
| `world_model/inputs_manifest.py` | the 198 items | equal to the paper's source manifest |
| `world_model/sample_cache.py` | the four base-model sample runs | the 32 shards (rows and latents) and the manifest equal those that the test-time runs read |
| `world_model/generate_diffusers.py` | four items at seed 0 on one GPU each | latents and scored frames identical to the paper's base-model samples |
| `world_model/released_inputs.py`, `released_view.py` | a run of the paper | the 198 input rows and the root index of the view equal |
| `world_model/average_weights.py` | toy exports through this script and the research script | identical shards |
| `world_model/physics_iq.py table` | the evaluator's outputs of the paper's runs | every row of the two Cosmos3 tables and every paired difference as in the paper |
| `world_model/physics_iq.py best-of-n` | the eight runs of each averaged model, and three further sets of eight runs of the averaged Cosmos3-Super, through this script and the research script | the same pick in 198 of 198 items of every set, with equal rank sums: 67.87 (Cosmos3-Super) and 63.39 (Cosmos3-Nano) |

`clip_prompts.py`, `released_generate.sh`, `generate_released.py`, the judging call of `judge.py` and the scoring
call of `videoscore2.py` wrap a model call or the released inference code; their text (instructions, settings) is
that of the scripts that produced the paper's files, and what they feed and consume is covered by the rows above. Section 5
runs `released_generate.sh`, `generate_released.py` and the scoring call on the released weights.

## 5. The released weights

The files of the weights repository (`weights.json`) are the export of the Wan2.2 run from which the paper's videos
were generated and the averaged Cosmos3-Nano and Cosmos3-Super transformers of the paper's table.

| Check | Result |
|---|---|
| the repository after the upload | size and sha256 of its 38 files equal those of the paper's files |
| `weights.py download` of the models on a second machine, `check`, `download` again | every file equals `weights.json` (the 11 files, 50.3 GB, of Wan2.2 and Cosmos3-Nano; the 27 files, 128.0 GB, of Cosmos3-Super); `check` of the 38 files passes; the second download fetches nothing |
| `wan22_release/evaluate.sh` on the downloaded Wan2.2 weights: the first four evaluation prompts, seeds 0 and 1, base model and weights on four GPUs, VideoScore2 | the 8 videos of the base model and the 8 of the weights are the same files as the paper's; the VideoScore2 answers and scores of the 8 videos of the weights equal those of the paper's score file |
| `world_model/evaluate.sh` on the downloaded Cosmos3-Nano average: the 198 items at sampling seed 0 on four GPUs, the official evaluator | Verified 61.06 against 61.09 of the paper's run at this seed; per item the scores differ by 0.39 on average. 12 of the 198 clips are the same files as the paper's (the items of two of its 32 sampling processes); of every sixth clip the others have a PSNR of 35.8 dB or more against the paper's, median 43.1 dB |
| `world_model/evaluate.sh` on the downloaded Cosmos3-Super average, sampling seed 0: the input rows of `released_inputs.py` and the view of `released_view.py` | the rows of the 198 items equal those of the paper's run, and the view has the same index of weights as the paper's |
| `world_model/evaluate.sh` on the downloaded Cosmos3-Super average: the 198 items at sampling seed 0 on four GPUs, the official evaluator | Verified 63.59 against 63.54 of the paper's run at this seed; per item the scores differ by 0.68 on average. 18 of the 198 clips are the same files as the paper's (the items of six of its 64 sampling processes); of every sixth clip the others have a PSNR of 28.7 dB or more against the paper's, median 42.7 dB |

The Wan2.2 videos were generated on a machine without flash-attn, through `sdpa_attention.py`, as the paper's.

## 6. Tests

`visual/tests/test_flowrdm_video.py` (18 tests, among them a toy run on one process and one under FSDP with split
groups), `video/tests/test_video_tools.py` (19 tests) and `tests/test_method.py` (22 tests, one of them for the
regularized witness weights) pass.

The tests that `visual/tests` had before this change were run on the unchanged tree and on this branch in the
environment of the Wan2.2 runs. Of 2,832 tests, 2,803 pass and 27 fail on both trees (tests of the FLUX, SD3,
MiniMax-H3 and Wan2.1 modules and one of the tracker export). The other two failed once each, one on each tree,
in the parallel runs and pass in three repeats on both trees.
