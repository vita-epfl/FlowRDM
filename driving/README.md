# FlowRDM for closed-loop driving

Post-training of the flow-matching trajectory expert of a driving policy with a frozen vision-language backbone
(paper, Sec. 5.3 and App. F, "Closed-loop driving"). The base policy of the paper, an Alpamayo-like vision-language-action policy
with 2B parameters trained on proprietary driving data, and its training code are not public. This folder holds the
method as code against an interface, the recipe of every reported row, and a toy world and policy that run the whole
round on a CPU. It also holds the results of the post-training on the public Alpamayo2-Edge, with the code that
loads its post-trained weights.

## The round

| Step | Paper | Code |
|---|---|---|
| States: shortly before closed-loop failures of the policy in simulation | Sec. 5.3 | the simulator; see "Interface", States |
| Group: 16 plans sampled from one conditioning with a 10-step stochastic sampler (noise level 0.7), chains cached | App. F | [`sampler.sample_group`](flowrdm_driving/sampler.py) |
| The vehicle controller executes every plan from the state, without replanning | Sec. 5.3 | the simulator |
| Reward: 1 for a plan without a failure that keeps 95% of the recorded progress, 0 for a collision, a road departure, a corridor exit or a stall | Sec. 5.3, App. F | [`groups.replay_outcome`, `groups.plan_rewards`](flowrdm_driving/groups.py) |
| Group selection: the states whose groups contain both outcomes | Sec. 3.2 | [`groups.has_both_outcomes`](flowrdm_driving/groups.py) |
| Representation: arc length and lateral offset along the route at eight horizons | Sec. 5.3 | [`frenet.frenet_features`](flowrdm_driving/frenet.py) |
| Group direction: witness values with the linear kernel, their covariance with the actions, unit root mean square | Eq. (6) | [`directions.group_directions`](flowrdm_driving/directions.py) through `flowrdm.centered_weights`, `witness_values`, `group_direction`, `normalize_group_rms` |
| Regression toward the velocity of the base policy plus the direction (step size 1), at one cached state per plan, weighted by the noise level, inside the trust region | Eq. (7), App. F | [`losses.flowrdm_loss`](flowrdm_driving/losses.py) through `flowrdm.regression_loss` |
| One pass over the scored plans: 101 updates of 256 plans, AdamW, warm-up and cosine | App. F | [`train.py`](flowrdm_driving/train.py), [`rows.py`](flowrdm_driving/rows.py) |
| Closed-loop evaluation: scenario score and distance per at-fault event | Sec. 5.3 | the simulator; [`metrics.py`](flowrdm_driving/metrics.py) |

The other files: [`losses.py`](flowrdm_driving/losses.py) also has the losses of DiffusionNFT, Flow-GRPO, FPO++ and
flow matching as the paper runs them; [`build_directions.py`](flowrdm_driving/build_directions.py) writes the
directions of a recipe; [`policy.py`](flowrdm_driving/policy.py) is the interface of a policy;
[`toy.py`](flowrdm_driving/toy.py) is the toy world and policy;
[`public_base.py`](flowrdm_driving/public_base.py) builds and loads the post-trained checkpoints of the public
Alpamayo2-Edge; [`recipes/`](recipes) has one file per reported row; [`tests/`](tests) has the tests;
[`VERIFICATION.md`](VERIFICATION.md) records how this code was checked against the paper's runs.

## Results and recipes

Closed loop on 441 held-out scenarios, one rollout each, in [AlpaSim](https://github.com/NVlabs/alpasim): the policy
replans at 2 Hz with a 10-step deterministic sampler at initial-noise temperature 0.5, draws six candidate plans and
executes the one closest to the route. Score is the mean scenario score; km/AF is the distance per scenario with an
at-fault collision or a road departure; the other columns count scenarios with a road departure, an at-fault collision
and a rear-end collision by another vehicle. Every post-trained row is the run with the higher score of two training
seeds (44 and 45); the base policy and Alpamayo 1.5 are the highest-scoring of three evaluations. Post-training uses
1,788 pre-failure states in 920 training scenarios, disjoint from the evaluation scenarios, with 25,662 scored plans
(8,289 passing, 17,373 failing). A run takes about 40 minutes on 8 GPUs.

| Method | Score | km/AF | Off-road | Collision | Rear-end | Config |
|---|---|---|---|---|---|---|
| Alpamayo 1.5 (10B), public checkpoint | 0.794 | 1.59 | 28 | 24 | 32 | evaluation only |
| Base policy (2B) | 0.840 | 1.89 | 30 | 15 | 23 | |
| Flow-GRPO | 0.832 | 1.80 | 36 | 11 | 19 | [`recipes/flow_grpo.yaml`](recipes/flow_grpo.yaml) |
| FPO++ | 0.836 | 1.98 | 34 | 9 | 29 | [`recipes/fpo.yaml`](recipes/fpo.yaml) |
| DiffusionNFT | 0.832 | 1.75 | 34 | 14 | 27 | [`recipes/nft.yaml`](recipes/nft.yaml) |
| **FlowRDM**: Frenet, linear kernel | **0.879** | **2.75** | 25 | 7 | 25 | [`recipes/flowrdm.yaml`](recipes/flowrdm.yaml) |
| Gaussian kernel | 0.845 | 2.21 | 29 | 10 | 25 | [`recipes/gaussian_kernel.yaml`](recipes/gaussian_kernel.yaml) |
| Rewards as witness | 0.850 | 2.12 | 26 | 14 | 34 | [`recipes/rewards_as_witness.yaml`](recipes/rewards_as_witness.yaml) |
| Cartesian waypoints | 0.854 | 2.35 | 27 | 10 | 23 | [`recipes/cartesian_waypoints.yaml`](recipes/cartesian_waypoints.yaml) |
| Passing plans only | 0.857 | 2.27 | 28 | 10 | 21 | [`recipes/passing_plans_only.yaml`](recipes/passing_plans_only.yaml) |

Group formation (App. F), in the same protocol:

| Groups and training target | Score | km/AF | Off-road | Collision | Rear-end | Config |
|---|---|---|---|---|---|---|
| **FlowRDM**: pre-failure states | **0.879** | **2.75** | 25 | 7 | 25 | [`recipes/flowrdm.yaml`](recipes/flowrdm.yaml) |
| States on recorded trajectories | 0.839 | 2.00 | 30 | 12 | 43 | `recipes/flowrdm.yaml` on a library of 1,788 groups at these states |
| States on rollouts without a failure | 0.841 | 1.91 | 33 | 12 | 32 | `recipes/flowrdm.yaml` on a library of 1,788 groups at these states |
| Recorded trajectory as target | 0.577 | 0.53 | 69 | 44 | 70 | [`recipes/recorded_trajectory_target.yaml`](recipes/recorded_trajectory_target.yaml) |

Of the scored plans, 32% pass at the pre-failure states, 54% at the states on recorded trajectories and 57% at the
states on rollouts without a failure. With the recorded trajectory as target the route progress is 0.67, against 0.90
for the base policy.

## Post-training of the public Alpamayo2-Edge

The post-training applied to a public policy, [nvidia/Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge)
at revision `b92b6aa326bd3e2235db28f248ad5a30b5890e64`: the vision-language backbone is frozen and the flow-matching
trajectory expert (199M parameters) is post-trained. These results are not in the paper; the base policy and the
protocol differ from the tables above. The post-trained weights are in a weight repository, and
[`public_base.py`](flowrdm_driving/public_base.py) builds a checkpoint from them and loads it. The training code of
this round is not in this folder; "The round on this policy" lists its settings.

### Results

Closed loop in AlpaSim (commit `58d2559`) with its released preset `alpamayo2_edge_public_2601`: three rollouts per
scenario, six candidate plans per policy call, of which the one closest laterally to the previous plan is executed.
Score is the mean rollout score: 0 for a rollout that leaves the corridor or the road or has an at-fault collision,
otherwise the route progress divided by 0.8, at most 1. An at-fault incident is a rollout with a road departure or an
at-fault collision; km per at-fault incident is AlpaSim's statistic, mean ± standard deviation over the three rollout
sets. Every post-trained checkpoint is the average of the expert weights of three training seeds. The hold-out
checkpoints are trained on a library that has no state of the 875 scenarios of the official suite and 42% fewer
states.

Official suite of the preset, 875 scenarios (2,625 rollouts), preset unchanged:

| Checkpoint | Score | km per at-fault incident | At-fault incidents |
|---|---|---|---|
| Alpamayo2-Edge, two evaluations | 0.9216 / 0.9213 | 12.33 ± 2.41 / 11.45 ± 1.99 | 41 / 44 |
| **FlowRDM**, seeds 43 to 45 (`posttrained_seeds43-45`) | **0.9474** | 16.87 ± 1.69 | 30 |
| **FlowRDM**, seeds 46 to 48 (`posttrained_seeds46-48`) | **0.9527** | 17.60 ± 1.97 | 29 |
| Hold-out, seeds 43 to 45 (`heldout_seeds43-45`) | 0.9280 | 10.77 ± 1.07 | 46 |
| Hold-out, seeds 46 to 48 (`heldout_seeds46-48`) | 0.9344 | 17.55 ± 3.46 | 29 |

The library of the FlowRDM checkpoints holds states of 482 of these 875 scenarios: states shortly before failures in
49 of them and one state without a failure in 433 more. On those 49 the score rises from 0.365 to 0.740 (hold-out:
0.507), on the other 826 from 0.954 to 0.962 (both base evaluations and both seed groups pooled). AlpaSim's note on
the model gives 12.99 ± 0.63 km per at-fault incident for the base with this preset.

Validation set of the AlpaSim challenge, 441 scenarios (1,323 rollouts), and a development set of 367 scenarios
(1,101 rollouts), the scenarios of the challenge training set whose clip id has a crc32 divisible by 5. Neither
contributes training states; the training settings were chosen on the validation set. The released navigation
instructions cover the official suite only. On these two sets the instruction is AlpaSim's geometry source (a turn is
announced when the heading of the route changes by more than 30° within 5 to 40 m), with one change of the runtime
(`nav_route.py`): once the route is used up, "Continue straight" is sent, where the released code sends no
instruction and the driver stops the rollout.

| Validation | Score | km per at-fault incident | At-fault incidents |
|---|---|---|---|
| Alpamayo2-Edge, four evaluations | 0.8912 / 0.8899 / 0.8885 / 0.8942 | 8.17 ± 0.85 / 6.50 ± 1.88 / 8.21 ± 2.27 / 8.14 ± 2.57 | 32 / 42 / 33 / 34 |
| **FlowRDM**, seeds 43 to 45 | **0.9132** | 7.07 ± 1.10 | 38 |
| **FlowRDM**, seeds 46 to 48 | **0.9176** | 7.38 ± 0.62 | 36 |
| Hold-out, seeds 43 to 45 | 0.8999 | 5.64 ± 0.21 | 46 |
| Hold-out, seeds 46 to 48 | 0.9110 | 7.63 ± 1.30 | 35 |

| Development | Score | km per at-fault incident | At-fault incidents |
|---|---|---|---|
| Alpamayo2-Edge, two evaluations | 0.9172 / 0.9101 | – / 9.14 ± 1.35 | 23 / 25 |
| **FlowRDM**, seeds 43 to 45 | **0.9244** | 8.90 ± 1.12 | 26 |
| **FlowRDM**, seeds 46 to 48 | **0.9267** | 10.20 ± 2.21 | 23 |

The first development evaluation of the base is the development part of a pass over the challenge training set,
which has no km per at-fault incident of its own.

Score difference to the base with both seed groups pooled, and its 95% interval from resampling scenarios:

| Evaluation | FlowRDM | Hold-out |
|---|---|---|
| Official suite | +0.0286 [+0.0180, +0.0398] | +0.0098 [+0.0004, +0.0193] |
| Validation | +0.0245 [+0.0083, +0.0413] | +0.0145 [−0.0022, +0.0320] |
| Development | +0.0119 [−0.0035, +0.0281] | |

### The round on this policy

| Step | What |
|---|---|
| States | Alpamayo2-Edge drives 1,393 scenarios of the challenge training set in closed loop with the geometry navigation; 552 of them are also in the official suite. The simulator is entered again 2 to 8 s before each lateral corridor exit, 4 or 8 times per state. The 760 states (117 scenarios) whose plans differ in their sideways distance from the recorded path (standard deviation of at least 0.3 m, one plan at least 3 m off) are kept, with 1,021 further states, one per scenario, where the policy passes. The hold-out library has 445 states (68 scenarios) and 588 states of these two kinds |
| Group | The six candidate plans of the first policy call of every entry (24 or 48 plans), with their sampling chains |
| Reward | Minus the plan's largest sideways distance from the recorded path, at most 8 m |
| Group direction | Covariance of the reward with the action over the plans of the state (the form of "Rewards as witness" in the table of "Results and recipes", with a graded reward), the acceleration channel set to zero, unit root mean square: the direction changes the steering and keeps the speed profile |
| Update | Regression toward the velocity of the base policy plus the direction (step size 1), weighted by the noise level, inside the trust region (KL 1e-5); at the states where the base policy passes, regression toward the velocity of the base policy with weight 10. 101 updates of 32 + 32 states, each with four states of the sampling chain of one plan (128 + 128 rows), AdamW, learning rate 4e-4, warm-up and cosine |
| Average | Three training seeds; the expert weights are averaged |

A training run takes about 14 minutes on 8 GPUs, or about 22 minutes on 4.

### Weights

The folder `driving/` of the weight repository
[`epfl-vita/flowrdm-weights`](https://huggingface.co/epfl-vita/flowrdm-weights) on the Hugging Face Hub holds the four checkpoints of the tables. Each is one file of 1.03 GB, the shard `00001.safetensors` of the
public checkpoint with its 237 expert tensors post-trained and its six backbone tensors as in the base; `manifest.json`
lists the files with their sha256, and those of the base revision. The repository is private; the command below needs
a login on an account that has access (`hf auth login`, with older versions of huggingface_hub `huggingface-cli
login`, or `HF_TOKEN`).

```bash
pip install huggingface_hub safetensors                      # after the setup below
python -m flowrdm_driving.public_base --name posttrained_seeds43-45 --out /path/to/checkpoints --load
```

The command downloads the base at the revision above, puts the post-trained shard in the place of the base's, checks
every file against the manifest and, with `--load`, loads the directory with `alpamayo2_edge.checkpoint.load_model` of
the released code ([NVlabs/alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge), which has to be installed).
`/path/to/checkpoints/posttrained_seeds43-45` is then a checkpoint in the public layout; its two weight shards are
hard links to the Hub cache where the file system allows it (5.3 GB of copies otherwise), the other files are
copies. AlpaSim evaluates it on the official suite with

```bash
uv run alpasim_wizard deploy=<target> topology=<layout> +exp/presets=alpamayo2_edge_public_2601 wizard.log_dir=<dir> \
  defines.drivers=/path/to/checkpoints driver.model.checkpoint_path=/mnt/drivers/posttrained_seeds43-45
```

(the wizard mounts `defines.drivers` at `/mnt/drivers` in the driver container). In Python,
`public_base.assemble(name, out)` returns the directory, `public_base.load(directory)` the policy and
`public_base.expert_tensors(directory)` the post-trained tensors. The base is released under the OpenMDW-1.1 licence,
a copy of which is in the weight repository.

## Interface

**Policy.** `flowrdm_driving.train` post-trains any policy that implements
[`policy.ExpertPolicy`](flowrdm_driving/policy.py): the conditioning of the expert at a state, the velocity of the
expert and of its frozen copy at a sampler state, the parameters of the expert, and saving. The expert works on
normalized actions of shape `(64, 2)`, 64 steps of acceleration and curvature at 10 Hz, with the flow time as the data
fraction (0 noise, 1 action). The action space of the policy turns an action into the plan positions that the
features use. The public Alpamayo 1.5 (10B), which the paper evaluates in the same protocol, is a policy of this
kind: a vision-language backbone with a flow-matching trajectory expert.

**Simulator.** Two things come from the simulator and are not in this folder: the replay of a plan by the vehicle
controller from a state against the map and the logged agents, which yields the flags and distances that
`groups.replay_outcome` takes, and the closed-loop evaluation, which yields per rollout the values that
`metrics.summarize` takes. The paper uses AlpaSim for both.

**States.** A state is a time of a scenario with the observations that the policy needs there. The states of the
paper lie shortly before the failures of closed-loop rollouts, of the base policy and of other policies of the same
family, in the training scenarios. The two other libraries of the group-formation table take their states at fixed
times along replays of the recorded trajectories, and every 5 s along rollouts of the base policy that end without a
failure; each keeps 1,788 groups with both outcomes.

**Library.** The groups are stored one file per state, `<library>/groups/<state>.npz`, with the fields listed in
[`rows.py`](flowrdm_driving/rows.py): the sampling chains, the plan positions, the rewards, and the route as a
polyline in the frame of the state. `python -m flowrdm_driving.build_directions` adds the directions of a recipe.

## Setup

```bash
pip install -e .                 # at the repository root: the flowrdm package (needs torch)
pip install numpy pyyaml pytest
export PYTHONPATH=$PWD/driving:$PYTHONPATH
```

## Run

```bash
# the whole round on the toy world: groups, rewards, directions, 100 updates, share of passing plans before and after
python -m flowrdm_driving.toy --out /path/to/toy

# scales of the features on a library (the paper: arc scale 0.776, bandwidth 3.96 m), then the directions of a recipe
python -m flowrdm_driving.build_directions --library /path/to/library --fit-scales
python -m flowrdm_driving.build_directions --library /path/to/library --name frenet_linear --features frenet \
  --kernel linear --arc-scale 0.7756988321518206

# the 101 updates of a recipe; <module>:<factory> returns the policy (the toy one: flowrdm_driving.toy:policy)
python -m flowrdm_driving.train --recipe driving/recipes/flowrdm.yaml --library /path/to/library \
  --policy <module>:<factory> --out /path/to/run --seed 44
# the same on 8 GPUs with 32 plans each
torchrun --nproc_per_node 8 -m flowrdm_driving.train --recipe driving/recipes/flowrdm.yaml --library /path/to/library \
  --policy <module>:<factory> --out /path/to/run --seed 44
```

A run writes `recipe.json`, `train_log.jsonl` (loss, change of the velocity from the base policy, share of plans
without a loss, learning rate and gradient norm of every update) and the policy after the last update.

## Tests

```bash
pytest driving/tests             # CPU, about two minutes; the test of expert_tensors is skipped without safetensors
```
