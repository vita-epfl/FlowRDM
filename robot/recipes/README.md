# Recipes of the robot experiments

One launcher per experiment, and the evaluation of a saved manipulation policy; each takes the task or motion, the
method and the seed, and the launchers hold the settings of every reported row. They read the site settings of
[`../env.example.sh`](../env.example.sh).

| File | Experiment | Methods | What it runs |
|---|---|---|---|
| [`manipulation.sh`](manipulation.sh) | Manipulation fine-tuning (Can, Square, Box Cleanup, Tray Lift, Threading) | `flowrdm`, `fpo` | `finetune_flowrdm.py` in the fpo-control checkout with the released settings of the task; FlowRDM adds `--flowrdm_step_size` and `--flowrdm_noise_scale` |
| [`manipulation_evaluate.sh`](manipulation_evaluate.sh) | Success rate of a saved manipulation policy, of a run of `manipulation.sh` or downloaded with `../weights.py` | `flowrdm`, `fpo` | `manipulation/evaluate.py` on `checkpoints/step_<steps>` of the run: the evaluation of the fine-tuning loop, 200 episodes on 30 environments, sampler started from zero noise |
| [`tracking.sh`](tracking.sh) | Motion tracking from scratch (`Tracking-Flat-G1-v0`, seven motions) | `flowrdm`, `fpo`, `ppo` | `isaaclab/train.py` or `train_ppo.py` to 295M steps; `evaluate` runs the evaluation on uniform start phases, one checkpoint per call |

Settings of FlowRDM per experiment (`FlowRDMCfg` in `isaaclab/flowrdm_algorithm.py`; the options of
`manipulation/flowrdm_hooks.py`):

| Experiment | Settings |
|---|---|
| Manipulation | step size 0.6 (Square 0.35); noise scale 0.30 Can, 1.50 Square, 0.73 Box Cleanup, 0.92 Tray Lift, 0.66 Threading |
| Motion tracking | `spread_coefficient=0.0625,reward_clip=1.0,reward_trace=0.9,shift_target=0.06` |

The Square recipe of FlowRDM sets `FLOWRDM_SOFT_RESET=1`: robosuite keeps the compiled simulation between episodes.
