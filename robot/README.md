# FlowRDM for robot control

Manipulation fine-tuning and humanoid motion tracking from scratch (paper, Sec. 5.4 and App. F, "Robot manipulation"
and "Humanoid motion tracking"). Both run in the released code of FPO++,
[amazon-far/fpo-control](https://github.com/amazon-far/fpo-control) at commit `8f460e4`, with the policy update
replaced by FlowRDM. That code is not part of this repository: the files here attach to a checkout of it.

## What FlowRDM adds

At each state of a rollout the policy draws eight samples in addition to the executed one. The executed sample
receives its generalized advantage estimate as the reward; the others receive zero and need no environment step.

- **Manipulation** (chunks of 16 actions). The representation is the normalized chunk and the kernel is linear, so
  the group direction is `A (x_e - mean of the other eight)`. The velocity at one cached point per drawn chunk is
  regressed toward the cached velocity shifted against `eta g`. The value loss leaves out the steps after an episode
  end; FlowRDM clears these marks at every iteration, and the released loop keeps the marks of earlier iterations.
- **Motion tracking** (single actions). Each sample is held out of its own group and gets its own
  direction, with a kernel that adds a quadratic term per action dimension: the first term moves the mean of the
  policy at the state, the second changes its spread. The velocity target adds the trajectory correction
  `(1 - t) J eta g`, and the step size `eta` follows the change measured at held-out states.

| Where | What |
|---|---|
| [`../flowrdm/`](../flowrdm) | The method as tensor functions; `witness_gradient_at` is the witness gradient at a held-out sample, with the degree-two kernel |
| [`flowrdm_robot/directions.py`](flowrdm_robot/directions.py) | `chunk_direction`, `held_out_parts` and `held_out_directions`: the vectorized directions of the training loops (torch only) |
| [`flowrdm_robot/update.py`](flowrdm_robot/update.py) | Sampler with a cached step, reward with its own trace, trajectory correction, scaled regression loss, step-size rule (torch only) |
| [`manipulation/flowrdm_hooks.py`](manipulation/flowrdm_hooks.py) | FlowRDM as the policy term of the released fine-tuning loop |
| [`manipulation/apply_flowrdm.py`](manipulation/apply_flowrdm.py) | Writes `finetune_flowrdm.py` into a checkout of fpo-control: the released script with two options and five calls of the hooks |
| [`manipulation/success_rates.py`](manipulation/success_rates.py) | The statistic of the manipulation table from the training logs |
| [`isaaclab/flowrdm_algorithm.py`](isaaclab/flowrdm_algorithm.py) | `FlowRDM`, a subclass of the released `FPO` learner that overrides `update` |
| [`isaaclab/train.py`](isaaclab/train.py), [`evaluate.py`](isaaclab/evaluate.py) | Training of FPO++ or FlowRDM with the released runner, and the two evaluations of saved checkpoints |
| [`isaaclab/train_ppo.py`](isaaclab/train_ppo.py), [`evaluate_ppo.py`](isaaclab/evaluate_ppo.py) | The Gaussian PPO baseline of motion tracking |
| [`isaaclab/common.py`](isaaclab/common.py) | Runs over several jobs, the per-iteration log, the evaluation of tracking on uniform start phases |
| [`recipes/`](recipes) | The command of every reported row, and the evaluation of a saved manipulation policy |
| [`manipulation/evaluate.py`](manipulation/evaluate.py) | The evaluation that the fine-tuning loop runs during training, on a saved policy |
| [`weights.py`](weights.py) | The weights of the paper's runs: download with a check against their manifest, and loading |
| [`tests/`](tests) | Tests: the tensor functions, the Isaac Lab learner at toy size, the manipulation hooks, the helpers of the scripts and the weights of the paper's runs |
| [`VERIFICATION.md`](VERIFICATION.md) | How this code was checked against the paper's runs |
| [`NOTICE`](NOTICE), [`licenses/`](licenses) | The projects that the adapted files come from, and their licences |

## Results and recipes

### Manipulation fine-tuning on the suite of FPO++

Can and Square from RoboMimic, Box Cleanup, Tray Lift and Threading from DexMimicGen; each task starts from the
image-based flow-matching policy that FPO++ releases for it. Success rate of the in-training evaluation (200 episodes,
sampler started from zero noise) averaged over the last 40% of the step range, with the standard error over three
seeds (0, 1, 2). "Reported" is the mean curve of the FPO++ paper over the same window; the re-run is FPO++ in the same
loop with its released settings. The settings of every task are those of the released benchmark; FlowRDM adds the step
size `eta` and the scale of the sampler's initial noise, and runs in one process.

| Task | Steps | FPO++ reported | FPO++ re-run | **FlowRDM** | `eta` | Noise scale | Recipe |
|---|---|---|---|---|---|---|---|
| Can | 5.0M | 0.95 | 0.939 ± 0.003 | **0.986 ± 0.001** | 0.6 | 0.30 | `recipes/manipulation.sh can <method> <seed>` |
| Square | 8.0M | 0.54 | 0.550 ± 0.002 | **0.637 ± 0.008** | 0.35 | 1.50 | `recipes/manipulation.sh square <method> <seed>` |
| Box Cleanup | 5.0M | 1.00 | 0.994 ± 0.005 | **1.000 ± 0.000** | 0.6 | 0.73 | `recipes/manipulation.sh box_cleanup <method> <seed>` |
| Tray Lift | 4.3M | 0.95 | 0.932 ± 0.007 | **0.937 ± 0.009** | 0.6 | 0.92 | `recipes/manipulation.sh tray_lift <method> <seed>` |
| Threading | 8.0M | 0.89 | 0.852 ± 0.020 | **0.923 ± 0.012** | 0.6 | 0.66 | `recipes/manipulation.sh threading <method> <seed>` |

`<method>` is `flowrdm` or `fpo`. The evaluations of the Box Cleanup re-runs end at 77 to 87% of the range. An
iteration is 1,600 steps on 30 environments; a run of the paper uses one A100 GPU for about 10 hours on Square with
the default episode reset, 14 hours on Threading and 16 hours on Box Cleanup. These runs evaluate with the zero-noise
pass only; the evaluation of the released script adds a pass with random sampling and videos.
`manipulation/success_rates.py` computes the table entry of a task from the logs of its three runs.

### Humanoid motion tracking from scratch

Unitree G1, `Tracking-Flat-G1-v0` of BeyondMimic, seven motions of LAFAN1 retargeted to the G1, one policy per motion,
4,096 environments, three seeds (0, 1, 2) per method. Return of the evaluation on uniform start phases
(`isaaclab/evaluate.py --protocol uniform_start`: one episode in each of 4,096 environments, the same start phases for
every checkpoint and method, sampler started from zero noise or mean action of PPO, observation noise and pushes on),
mean of three seeds. PPO is the Gaussian PPO of RSL-RL with the configuration that BeyondMimic releases for the task,
FPO++ its released configuration.

| Motion (file) | PPO, 295M | FPO++, 295M | **FlowRDM**, 295M | **FlowRDM**, 197M |
|---|---|---|---|---|
| Walk (`walk1_subject1`) | 41.8 | 42.7 | **43.8** | 43.2 |
| Run (`run1_subject2`) | 35.9 | 37.2 | **38.1** | 37.4 |
| Dance 1 (`dance1_subject1`) | 26.7 | 26.3 | **30.1** | 28.3 |
| Dance 2 (`dance1_subject2`) | 32.0 | 33.3 | **36.9** | 35.5 |
| Fight (`fight1_subject2`) | 28.3 | 27.6 | **33.0** | 31.0 |
| Jumps (`jumps1_subject1`) | 35.0 | 36.0 | **38.2** | 37.3 |
| Mean of the six above | 33.3 | 33.9 | **36.7** | 35.5 |
| Fall and get up (`fallAndGetUp1_subject1`) | 19.1 | 10.6 (one seed; the other two diverge) | **30.2** | 26.5 |
| Mean of all seven | 31.3 | | **35.7** | 34.2 |

Recipe of every cell: `recipes/tracking.sh train <motion file> <method> <seed>` with `<method>` in `flowrdm`, `fpo`,
`ppo`, then `recipes/tracking.sh evaluate ...` once per checkpoint. The checkpoints are those after 500, 1,000 and
1,500 iterations of the flow policies (48 steps per iteration) and after 1,000, 2,000 and 3,000 of PPO (24 steps).
On the six motions, 94% of the episodes of FlowRDM reach the time limit, against 89% for PPO and 86% for FPO++
(`share_full_length` in `evaluation.jsonl`), and the mean training return of FlowRDM (`Train/mean_reward` in
`metrics.jsonl`) reaches the value that FPO++ has after 295M steps within 140M to 180M steps, 1.6 to 2.1 times fewer.
Every run uses one GPU.

## Setup

1. Check out fpo-control at `8f460e4415a2a6debfbeb689093f5e36140bd178` and set it up with its own scripts:
   `manipulation_experiments/setup_env.sh` (and its base policies) for manipulation,
   `isaaclab_experiments/setup_env.sh` (Isaac Sim 4.5.0 and the Isaac Lab commit it pins) for the humanoid tasks. For
   motion tracking it also installs `whole_body_tracking` at commit `cd65172` and
   `isaaclab_experiments/whole_body_tracking_reference_data/download_lafan_data.py` writes the seven motion files.
2. In the manipulation environment: `pip install -e .` at the root of this repository (the `flowrdm` package), then
   `python robot/manipulation/apply_flowrdm.py <fpo-control>/manipulation_experiments`.
3. Copy [`env.example.sh`](env.example.sh), fill in the paths, and source it.

## Run

```bash
bash robot/recipes/manipulation.sh can flowrdm 0                    # one manipulation run
python robot/manipulation/success_rates.py --last-iteration 104 <log of seed 0> <log of seed 1> <log of seed 2>

bash robot/recipes/tracking.sh train dance1_subject2 flowrdm 0      # tracking; repeat the command to continue a run
bash robot/recipes/tracking.sh evaluate dance1_subject2 flowrdm 0   # one checkpoint per call
```

`isaaclab/train.py` documents its options and `isaaclab/flowrdm_algorithm.py` the fields of `FlowRDMCfg`; the recipes
show the values of each task.

## Weights of the paper's runs

The folder `robot/` of the weight repository
[`epfl-vita/flowrdm-weights`](https://huggingface.co/epfl-vita/flowrdm-weights) on the Hugging Face Hub holds the policies of
both tables, 4.9 GB, as run folders of the recipes: a downloaded file is where
the recipes read it. The repository is private; the commands below need a login on an account that has access
(`hf auth login`, with older versions of huggingface_hub `huggingface-cli login`, or `HF_TOKEN`). The card of
the folder lists the terms of the simulators, motion data and base policies that the policies were trained with.

| Part | Files | Policies |
|---|---|---|
| Motion tracking | `tracking/<motion file>_<method>_s<seed>/model_<iteration>.pt` | The 84 checkpoints of the table: FlowRDM after 1,000 and 1,500 iterations, FPO++ after 1,500, PPO after 3,000; seven motions, seeds 0, 1, 2 |
| Manipulation | `manipulation/<task>_<method>_s<seed>/checkpoints/step_<steps>/policy/` | 30 policies: FlowRDM and the FPO++ re-run, five tasks, seeds 0, 1, 2; of each run the last policy saved at or before the last evaluation of the reported step range |

`manifest.json` of the repository lists every file with its size, sha256, motion or task, method, seed, iteration and
the evaluation stored for it.

```bash
pip install huggingface_hub                                              # after the setup above
export RUNS=/path/to/weights                                             # a run directory of its own, see below
python robot/weights.py list --part tracking --motion dance1_subject2    # the files, each with its stored evaluation
python robot/weights.py download --part tracking --motion dance1_subject2 --method flowrdm --seed 0
bash robot/recipes/tracking.sh evaluate dance1_subject2 flowrdm 0        # one checkpoint per call

python robot/weights.py download --part manipulation --task can --method flowrdm --seed 0
bash robot/recipes/manipulation_evaluate.sh can flowrdm 0                # 200 episodes, as the evaluations during training
```

`weights.py download` writes into `$RUNS` and checks every file against the sha256 of the manifest. Use a run
directory of its own: a run of the same motion or task, method and seed has files of the same names. The download
lists the files that exist and differ and downloads nothing (`--replace` overwrites them), and training in a folder
with downloaded checkpoints overwrites them.

- **Motion tracking.** `tracking.sh evaluate` returns the stored value of a checkpoint (`evaluation.mean_return` in
  the manifest, `mean_return` in `evaluation.jsonl`): to the last digit on an A100 GPU for the four checkpoints of
  [`VERIFICATION.md`](VERIFICATION.md), section 5. Two FPO++ checkpoints of Fall and get up are those of the diverged
  runs and are marked in the manifest; one has non-finite weights and no stored return.
- **Manipulation.** A table entry is the mean of the evaluations during training over the last 40% of the step range,
  so one policy gives one point of that range. `manipulation_evaluate.sh` runs that evaluation on a saved policy, a
  downloaded one or one of a run of `manipulation.sh`: the first 200 finished episodes on 30 environments, success
  rate = successes / episodes, with the episode reset of `manipulation.sh`. The manifest has this success rate at the
  policy's iteration (`success_rate_in_training`) and, for 21 of the 30 policies, an evaluation over 2,000 episodes
  with its episode reset (`success_rate_2000_episodes`). The stored evaluations of the Threading policies of FlowRDM
  used the soft reset, which `FLOWRDM_SOFT_RESET=1` selects.

In Python, with `robot/` on the path, `weights.tracking_checkpoint(path)` returns a tracking checkpoint (the weights
that the evaluation uses, the observation statistics and the training state; tensors and plain values only).
`weights.manipulation_policy(folder)` returns a manipulation policy as a `FlowMatchingPolicy` of fpo-control, whose
`manipulation_experiments` folder has to be on the path as well; its docstring says what to call before the policy
plays.

## Tests

```bash
pytest robot/tests               # CPU, about a minute (needs torch, numpy, pytest and the flowrdm package;
                                 # the tests that load a saved manipulation policy are skipped without safetensors)
```

The tests cover the directions against the `flowrdm` package, the reward, the cached sampler, the trajectory
correction, the loss and the step-size rule; they train a small flow policy from scratch on a one-step task with
`isaaclab/flowrdm_algorithm.FlowRDM` on stand-ins for the released learner, policy and storage, and run the
manipulation hooks on a policy object with the interface of the released one. For the weights of the paper's runs they
cover the selection of files, the download with its check against the manifest, the two loaders and the evaluation of a
saved manipulation policy on stand-ins for the released environment and rollout loop.
