# Verification of the robot code

The robot results of the paper were produced with research code that carried many more options and is kept outside
this repository. This file records how the code in this directory was checked against it and against the stored runs
of the paper.

## 1. The same toy run in both codes

**Motion tracking.** The research update and `isaaclab/flowrdm_algorithm.FlowRDM` were run on the
released `FPO`, `ActorCritic` and `RolloutStorage` classes of fpo-control, on a CPU and without a simulator: the same
random rollout storage (observations, actions, rewards, episode ends), the released return computation, then
`update`, for three iterations from the same seed. Compared after every iteration: all weights of the policy, the
policy and value losses, the step size, and the measured change at the held-out states.

| Settings | Toy size | Result |
|---|---|---|
| motion tracking: `spread_coefficient=0.0625,reward_clip=1.0,reward_trace=0.9,shift_target=0.06`, action perturbation 0.1 | 128 environments x 48 steps, 16 sampler steps, 3 epochs of 6 minibatches | equal |

"Equal" means a maximum absolute difference of 0 in every weight and every logged value.

**Manipulation.** The hooks of `manipulation/flowrdm_hooks.py` were compared with the functions of the research code
on a policy object with the interface of the released flow policy (velocity network, time encoder, observation
encoder, action buffers), on a CPU:

| What | Result |
|---|---|
| rollout with noise scale 0.3: actions and sampler paths of 40 calls of `select_action` | equal |
| groups of 200 chunks: chunks with a group, held-out groups, cached sampler states and velocities, directions, loss scale | equal |
| gradient that `add_gradient` adds for a minibatch against the scaled gradient of the research regression loss | equal |

The script that `apply_flowrdm.py` writes differs from the released `finetune_online_rl.py` in the import, the two
options, the construction of the hooks with its check, and the five calls, and in no other line (`diff`).

## 2. The recipes against the settings of the paper's runs

- **Isaac Lab.** The recorded command lines of the paper's runs name, in the research option names: the kernel with
  the quadratic term and the trajectory correction, which are the only forms in `FlowRDM`; the largest change of the
  step size per iteration (1.25), which is fixed in `flowrdm_robot.adapt_step_size` together with the exponent 0.5 and
  the bounds 0.03 and 30; and the fields of `FlowRDMCfg`. Of these the start value 1 of the step size, the 8 samples
  and the 2,048 held-out states are the defaults, and the recipes set the spread coefficient, the reward clip, the
  reward trace and the shift target. The settings in the table of section 1 are those of the recipe, and they are the
  recorded settings. The task, the number of environments, the steps per iteration and the released configuration are
  the same in the recipe and in the runs.
- **Manipulation.** The arguments of `recipes/manipulation.sh` were compared with the launcher of the paper's runs,
  which holds the arguments of every task (base policy, discount, clip coefficient, gradient-norm limit, Huber delta,
  clamps) and those common to all tasks (steps per iteration, environments, sampler steps, chunk length, advantage
  trace, evaluation episodes, checkpoint interval), and with the recorded command line of each of the 15 FlowRDM
  runs, which holds the step size and the noise scale. They agree. The FPO++ runs of the paper have the same
  arguments without the two FlowRDM options. Three settings differ. The Tray Lift recipe trains for the 4.3M steps
  (90 iterations) that the paper reports, and the paper's runs were started for 8.0M steps; the learning rate is
  constant, so the first 90 iterations are the same. The Square runs of FPO++ saved a checkpoint every 40 iterations,
  and the recipe every 20. The FlowRDM runs of the paper also evaluated at iterations 5, 15 and 25 and at the last
  iteration, which lie outside the window of the table.

## 3. The real simulators against the paper's runs

The launchers of `recipes/` were started on one A100 GPU with the task, seed and settings of the runs of the paper
listed below, ended after their first iterations, and compared with the stored records of those runs.

### Isaac Lab: motion tracking

The runs of the paper store every logged scalar of every iteration in full precision: the training return and
episode length, the losses, the reward terms and tracking errors of the task and, for FlowRDM, the step size, the
measured and the requested change, the spread of the samples and the fit of the regression.

| Recipe | Iterations | Series | Values compared | Values that differ |
|---|---|---|---|---|
| `tracking.sh train walk1_subject1 flowrdm 0` | 16 | 37 | 590 | 0 |
| `tracking.sh train walk1_subject1 fpo 0` | 21 | 41 | 859 | 0 |
| `tracking.sh train walk1_subject1 ppo 0` | 91 | 33 | 3,001 | 0 |

The evaluations were run on checkpoints of the paper's runs and compared with the paper's evaluation of the same
checkpoint.

| Recipe and checkpoint | Compared | Return | Values that differ |
|---|---|---|---|
| `tracking.sh evaluate walk1_subject1 flowrdm 0`, iteration 1,500 | mean and standard deviation of the return, mean length, share of full-length episodes, mean start phase | 43.645 | 0 |
| `tracking.sh evaluate dance1_subject2 flowrdm 0`, iteration 1,500 | the same five values | 36.625 | 0 |
| `tracking.sh evaluate walk1_subject1 ppo 0`, iteration 3,000 | the same five values | 41.757 | 0 |

The return of a tracking pass depends in its second decimal on the loops that ran before it in the process: on the
Walk checkpoint of FlowRDM, a pass in a fresh process gives 43.734, and a second and a third pass in the same process
give 43.649 and 43.639, with the same start phases. The scripts therefore run before the pass what the evaluations
of the paper ran before it, two calls of the released evaluation (for PPO, twice its episode loop with the mean
action and with sampled actions).

Runs over several jobs, on Walk. With `tracking.sh train`, a FlowRDM job that its deadline ended after iteration 14
was continued by the same command at iteration 15 with the stored step size. A PPO job that was killed at iteration
130, after the state of iteration 99 was written, was continued at iteration 100; `metrics.jsonl` then holds one line
for each of the iterations 0 to 182. A FlowRDM run of 12 iterations (`train.py --max_iterations 12 --chain`) whose
first job its deadline ended after iteration 9 was finished by the second job, and
`evaluate.py --protocol released --every 5` evaluated its checkpoints of iterations 0, 5 and 10 and its last one.

### Manipulation

**The hooks on the released policies.** On the released base policies of Square (noise scale 1.50, step size 0.35)
and Can (noise scale 0.30, step size 0.6), on a GPU and without the simulator, the hooks and the functions of the
research code received the same observations, executed chunks, advantages and seeds.

| What | Result |
|---|---|
| actions and sampler paths of 40 calls of `select_action` for 30 environments | equal |
| groups of 600 chunks: chunks with a group, held-out groups, cached sampler states and velocities, directions, loss scale | equal |
| gradient that `add_gradient` adds for a minibatch against the scaled gradient of the research regression loss | equal |

"Equal" is a maximum absolute difference of 0, as in section 1.

**The simulator.** The manipulation simulation is not repeatable from a seed: two runs of the same code with the same
seed differ from the first rollout on (on Can, three runs of this code with seed 0 start at 63.1, 75.1 and 70.0%).
The first iterations of the recipes are therefore set next to those of the paper's runs. In the first iteration the
policy is the base policy and only the critic is trained; the first policy update is in iteration 2.

*Can, FlowRDM.* `manipulation.sh can flowrdm 1`, ended after its evaluation at iteration 10, next to the three runs of
the paper.

| Iteration | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Training success rate, %: this code | 66.5 | 68.7 | 76.4 | 72.3 | 77.5 | 77.5 | 78.7 | 81.0 | 72.3 | 76.3 |
| paper, seed 0 | 76.8 | 71.2 | 72.5 | 68.6 | 76.6 | 78.8 | 78.8 | 76.4 | 82.3 | 78.2 |
| paper, seed 1 | 73.8 | 68.5 | 77.2 | 70.8 | 79.2 | 75.1 | 82.3 | 79.5 | 82.3 | 83.3 |
| paper, seed 2 | 71.4 | 74.5 | 70.2 | 76.7 | 70.4 | 82.5 | 83.5 | 82.5 | 85.3 | 88.1 |
| RMS of the direction: this code | 0.312 | 0.314 | 0.294 | 0.276 | 0.278 | 0.264 | 0.282 | 0.275 | 0.258 | 0.266 |
| paper, seed 0 | 0.318 | 0.299 | 0.280 | 0.275 | 0.288 | 0.280 | 0.255 | 0.267 | 0.274 | 0.256 |
| paper, seed 1 | 0.314 | 0.309 | 0.286 | 0.270 | 0.273 | 0.266 | 0.260 | 0.264 | 0.271 | 0.247 |
| paper, seed 2 | 0.316 | 0.308 | 0.286 | 0.284 | 0.272 | 0.275 | 0.264 | 0.270 | 0.267 | 0.265 |

| Zero-noise evaluation (200 episodes), % | After iteration 1 | After iteration 10 |
|---|---|---|
| this code | 77.5 | 91.0 |
| paper, seeds 0 / 1 / 2 | 80.5 / 75.0 / 78.0 | 89.0 / 93.0 / 91.0 |

The run forms 2,775 to 2,813 groups per iteration, and the runs of the paper 2,768 to 2,812. Two further runs of this
code evaluate at 83.5 and 78.5% after iteration 1.

The first rollout of Can over more runs (base policy at noise scale 0.30, about 200 episodes each):

| Code | Runs | Success rate, % | Groups | RMS of the direction |
|---|---|---|---|---|
| this code | 9, seeds 0 to 3 | 63.1 to 75.1, mean 69.9 | 2,802 to 2,815 | 0.312 to 0.318 |
| research code, run again | 4, seeds 0 to 3 | 66.0 to 74.3, mean 70.6 | 2,808 to 2,813 | 0.307 to 0.317 |
| research code, the three runs of the paper | 3 | 71.4 to 76.8, mean 74.0 | 2,802 to 2,808 | 0.314 to 0.318 |

*Can, FPO++.* `manipulation.sh can fpo 0`, four iterations, next to the three FPO++ runs of the paper: training
success rate 8.0, 10.0, 7.3 and 11.8% against 6.0 to 10.6%; policy loss of iterations 2 and 3, -0.0075 and -0.0074
against -0.0062 to -0.0088; zero-noise evaluation after iteration 1, 73.5% against 77.0 to 78.5%.

*Square, FlowRDM.* `manipulation.sh square flowrdm 0` runs with the soft reset; the first iterations of the paper's
runs use the default reset. The first iteration (base policy at noise scale 1.50, about 125 episodes):

| Code | Reset | Runs | Success rate, % | Groups | RMS of the direction |
|---|---|---|---|---|---|
| this code | default | 8 | 20.3 to 37.2, mean 29.6 | 2,925 to 2,957 | 0.269 to 0.339, mean 0.309 |
| this code | soft | 4 | 27.2 to 34.4, mean 31.5 | 2,919 to 2,944 | 0.302 to 0.319, mean 0.310 |
| research code, run again | default | 5 | 22.1 to 33.1, mean 29.9 | 2,926 to 2,953 | 0.277 to 0.334, mean 0.314 |

The rollout of this code collects 454 to 546 steps per second with the default reset and 847 to 882 with the soft
reset.

The recipe run, iterations 1 to 4, next to the three runs of the paper: training success rate 32.5, 23.6, 31.2 and
31.2% against 19.0 to 36.9%; RMS of the direction 0.306, 0.381, 0.386 and 0.420 against 0.321 to 0.330, 0.369 to
0.389, 0.362 to 0.404 and 0.370 to 0.378; zero-noise evaluation after iteration 1, 40.0% against 39.0 to 42.5%.
`manipulation.sh square fpo 0` starts at a training success rate of 39.8%, and the FPO++ runs of the paper at 30.4,
42.1 and 36.4%.

## 4. What differs from the paper's runs

- **Jobs.** The paper's runs were trained in jobs of at most four hours. The Isaac Lab runs continue as with
  `--chain`: the simulation starts from fresh episodes at every continuation. The manipulation runs restored the full
  training state between jobs; `finetune_flowrdm.py` trains a run in one job, as the released script does.
- **Manipulation, evaluation.** The paper's runs evaluate with the sampler started from zero noise only. The released
  script, and with it `finetune_flowrdm.py`, also evaluates with random sampling and records videos at every
  evaluation; the table uses the zero-noise evaluation.
- **Manipulation, episode resets.** A run of `finetune_flowrdm.py` has one reset mode. The paper's Square runs use
  robosuite's soft reset from iteration 31 of 167, and the recipe sets `FLOWRDM_SOFT_RESET=1` for the whole run. The
  paper's Threading runs use the soft reset from iteration 131 of 167, where 7 of the 13 evaluations of the table
  window lie, and the recipe uses the default reset for the whole run. The other tasks use the default reset.
- **Manipulation, evaluations of Threading.** The paper's Threading runs evaluate every 10 iterations up to iteration
  100 and every 5 from there; the recipe evaluates every 5 iterations, which adds the evaluation at iteration 105 to
  the 13 of the table window.
- **Manipulation, value loss.** The FlowRDM runs clear the marks of the steps that the value loss leaves out at every
  iteration; the FPO++ runs keep the marks of earlier iterations, as the released loop does. `finetune_flowrdm.py`
  does the same in both cases.
- **Manipulation, random streams.** The research code fitted a network for diagnostics in every iteration, which does
  not enter the update but draws from the random stream of the groups. This code draws the same quantities in the
  same order without those draws, so its groups use other noise than the paper's runs.

## 5. The weights of the paper's runs

The files of the weight repository are the files of the paper's runs: each was copied with its sha256 taken at the
source and at the copy, and every file on the Hub equals the copy (commit `71131f6` of the weight repository: the 114
weight files by the sha256 that the Hub records, the 30 `config.json` files by their git blob id). All 84 tracking
checkpoints load with `torch.load(..., weights_only=True)`. In the four checkpoints of flow policies that were
compared (three of FlowRDM, one of FPO++), the actor entries of `model_state_dict` equal the averaged weights of
`ema_state_dict`.

The checks below start from an empty run directory: `weights.py download` from the Hub, then the recipe.

- **Download.** A second download keeps the files. With a file of the same name and other content in the run
  directory, `download` names the file and downloads nothing; `--replace` overwrites it, and `check` passes again.
- **Motion tracking.** `recipes/tracking.sh evaluate` on four downloaded checkpoints returns the value stored in the
  manifest to the last digit, on an A100 GPU:

  | Checkpoint | `mean_return` of the recipe | Stored |
  |---|---|---|
  | Dance 2, FlowRDM, seed 0, 1,000 iterations | 35.3156623840332 | 35.3156623840332 |
  | Dance 2, FlowRDM, seed 0, 1,500 iterations | 36.62517166137695 | 36.62517166137695 |
  | Run, FPO++, seed 1, 1,500 iterations | 37.0384521484375 | 37.0384521484375 |
  | Walk, PPO, seed 0, 3,000 iterations | 41.75653839111328 | 41.75653839111328 |

  `share_full_length` is equal as well.
- **Manipulation.** `weights.manipulation_policy` builds the FlowRDM policies of Can (seed 0) and Tray Lift (seed 2);
  every tensor of the policy object equals the tensor of `model.safetensors`. `recipes/manipulation_evaluate.sh` with
  its 200 episodes:

  | Policy of FlowRDM | Successes in 200 episodes (reset of the recipe) | Stored: evaluation during training | Stored: 2,000 episodes (soft reset) |
  |---|---|---|---|
  | Can, seed 0, 4.80M steps | 197 (0.985), default reset | 0.990 | 0.9815 |
  | Square, seed 0, 7.68M steps | 129 (0.645), soft reset | 0.700 | 0.637 |
  | Tray Lift, seed 2, 3.84M steps | 185 (0.925), default reset | 0.900 | 0.906 |

  The simulation is not repeatable from a seed, so these evaluations agree with the stored ones within sampling noise.
- **The evaluation of the training loop.** The recipe calls `_run_rollouts` of `finetune_online_rl.py`, the function
  behind the table. `eval_checkpoint.py` of fpo-control reports the mean over the environments of each environment's
  success rate, and it stops with an error when its video recording is off or when an environment has finished no
  episode once the requested number is reached.

## 6. Tests

`tests/test_robot.py` (12 tests), `tests/test_learner.py` (2 tests), `tests/test_loops.py` (8 tests),
`tests/test_weights.py` (8 tests) and `../tests/test_method.py` (22 tests) pass.
