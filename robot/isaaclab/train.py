# Adapted from isaaclab_fpo/scripts/train.py of amazon-far/fpo-control at commit 8f460e4, which is adapted from Isaac Lab:
# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a flow policy in Isaac Lab with FPO++ or FlowRDM (motion tracking).

    python train.py --task Tracking-Flat-G1-v0 --headless --seed 0 --max_iterations 1501 --run_dir <dir> \
        --algo flowrdm --flowrdm spread_coefficient=0.0625,reward_clip=1.0,reward_trace=0.9,shift_target=0.06 \
        env.commands.motion.motion_file=<file.npz> agent.enable_post_training_eval=False

Environment, runner, rollout, value function, optimizer, EMA, checkpoints and logging are the released ones of
``isaaclab_fpo``. This script adds to the released ``train.py``:

    --run_dir       the log directory of the run, in place of ``logs/isaaclab_fpo/<experiment>/<time stamp>``.
    --algo          ``fpo`` leaves the runner as released (FPO++); ``flowrdm`` replaces the runner's algorithm object by
                    ``flowrdm_algorithm.FlowRDM``, a subclass of the released ``FPO`` that overrides ``update``.
    --flowrdm       fields of ``FlowRDMCfg`` as ``name=value,...``.
    metrics.jsonl   the scalars of every iteration, one line each, next to the TensorBoard files.
    --chain         a run that does not fit one job is trained in several. Every ``--state_every`` iterations, and when
                    ``--deadline`` (epoch seconds) has passed, which ends the job, the training state is written to
                    ``<run_dir>/resume_state.pt``: policy, optimizer, EMA, observation normalizers, the learner's
                    counters and learning rate, the step size of FlowRDM, the environment's step counter and, on the
                    tracking task, the failure statistics of the start-phase sampler. With ``--chain`` a run directory
                    that holds this file continues at the iteration after the state, and the lines of
                    ``metrics.jsonl`` from that iteration on are written again. The simulation starts from fresh
                    episodes.
    DONE            written to the run directory after the last iteration.

Positional arguments ``agent.<field>=<value>`` and ``env.<field>=<value>`` override the task configuration, as in the
released script, e.g. ``env.commands.motion.motion_file=<file.npz>`` on the tracking task.
"""

import argparse
import sys

import viser  # noqa: F401  (imported before Isaac Sim, as in the released script)

from isaaclab.app import AppLauncher

from isaaclab_fpo import cli_args  # isort: skip

argv = sys.argv.copy()

parser = argparse.ArgumentParser(description="Train a flow policy with FPO++ or FlowRDM.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed of the environment and the learner.")
parser.add_argument("--max_iterations", type=int, default=None, help="Training iterations of the run, over all its jobs.")
parser.add_argument("--run_dir", type=str, required=True, help="Log directory of the run.")
parser.add_argument("--algo", choices=["fpo", "flowrdm"], default="fpo")
parser.add_argument("--flowrdm", default="", help="FlowRDMCfg fields, e.g. spread_coefficient=0.5,shift_target=0.03")
parser.add_argument("--chain", action="store_true", help="Continue from <run_dir>/resume_state.pt if it exists.")
parser.add_argument("--deadline", type=float, default=0.0, help="Epoch seconds after which the job stops at the next iteration (0: never).")
parser.add_argument("--state_every", type=int, default=50, help="Iterations between two writes of resume_state.pt.")
cli_args.add_fpo_args(parser)
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
if args.resume or args.load_run or args.checkpoint or args.logger not in (None, "tensorboard"):
    parser.error("this script logs to TensorBoard and continues a run with --chain; "
                 "--resume, --load_run, --checkpoint and other loggers are not used")
sys.argv = [sys.argv[0]] + overrides

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab_fpo.patches import apply_isaaclab_patches

apply_isaaclab_patches()

import dataclasses
import json
import os
import time

import gymnasium as gym
import torch

from isaaclab_fpo.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.io import dump_pickle, dump_yaml

from isaaclab_fpo import FpoRslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401

try:
    import whole_body_tracking  # noqa: F401  (registers the tracking task)
except ImportError:
    pass
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # common and flowrdm_algorithm; the flowrdm_robot package
import common  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

START = time.time()


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    agent_cfg = cli_args.parse_fpo_cfg(args.task, args)
    agent_overrides, env_overrides = common.config_overrides(overrides)
    if agent_overrides:
        agent_cfg.from_dict(agent_overrides)
    if env_overrides:
        env_cfg.from_dict(env_overrides)
    agent_cfg.max_iterations = args.max_iterations if args.max_iterations is not None else agent_cfg.max_iterations
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device

    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(os.path.join(run_dir, "params"), exist_ok=True)
    state_path = os.path.join(run_dir, "resume_state.pt")
    resuming = args.chain and os.path.exists(state_path)
    if os.path.exists(os.path.join(run_dir, "DONE")):
        raise SystemExit(f"{run_dir} holds a finished run")
    if os.path.exists(os.path.join(run_dir, "metrics.jsonl")) and not resuming:
        raise SystemExit(f"{run_dir} already holds a run and no state to continue from")

    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = FpoRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    sys.argv = argv
    runner = OnPolicyRunner(env, agent_cfg, log_dir=run_dir, device=agent_cfg.device)

    flowrdm_cfg = None
    if args.algo == "flowrdm":
        import flowrdm_algorithm

        fields = {field.name for field in dataclasses.fields(flowrdm_algorithm.FlowRDMCfg)}
        values = {}
        for item in filter(None, args.flowrdm.split(",")):
            name, _, value = item.partition("=")
            if name not in fields:
                raise KeyError(f"unknown FlowRDMCfg field: {name}")
            values[name] = common.literal(value)
        flowrdm_cfg = flowrdm_algorithm.FlowRDMCfg(**values)
        storage = runner.alg.storage
        num_obs = storage.observations.shape[-1]
        num_privileged = num_obs if storage.privileged_observations is None else storage.privileged_observations.shape[-1]
        algorithm = flowrdm_algorithm.FlowRDM(runner.alg.policy, cfg=agent_cfg.algorithm, device=runner.device,
                                              multi_gpu_cfg=runner.multi_gpu_cfg, flowrdm=flowrdm_cfg)
        algorithm.init_storage(env.num_envs, runner.num_steps_per_env, [num_obs], [num_privileged], [env.num_actions])
        runner.alg = algorithm

    first = 0
    if resuming:
        first = common.load_state(runner, env, state_path)
        common.restart_episodes(env)
        common.drop_metrics_from(run_dir, first)
        print(f"[train] continuing {run_dir} at iteration {first}", flush=True)
    total = agent_cfg.max_iterations
    if first >= total:
        raise SystemExit(f"nothing to do: {first} of {total} iterations are trained")

    runner.writer = common.jsonl_writer(run_dir, START)
    runner.logger_type = "tensorboard"
    if not resuming:
        dump_yaml(os.path.join(run_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(run_dir, "params", "agent.yaml"), agent_cfg)
        dump_pickle(os.path.join(run_dir, "params", "env.pkl"), env_cfg)
        dump_pickle(os.path.join(run_dir, "params", "agent.pkl"), agent_cfg)
    with open(os.path.join(run_dir, "params", "jobs.jsonl"), "a") as f:  # one line per job of the run
        f.write(json.dumps({"argv": argv, "task": args.task, "seed": agent_cfg.seed, "algo": args.algo,
                            "flowrdm": None if flowrdm_cfg is None else dataclasses.asdict(flowrdm_cfg), "num_envs": env.num_envs,
                            "num_steps_per_env": runner.num_steps_per_env, "max_iterations": total, "first_iteration": first,
                            "torch": torch.__version__}) + "\n")
    print(f"[train] algo={args.algo} flowrdm={flowrdm_cfg} envs={env.num_envs} iterations {first}..{total - 1}", flush=True)

    common.keep_state_while_learning(runner, env, run_dir=run_dir, total=total, state_every=args.state_every, deadline=args.deadline)
    try:
        runner.learn(num_learning_iterations=total - first, init_at_random_ep_len=True)
    except common.JobEnd as end:
        runner.writer.close()
        print(f"[train] JOB_END after iteration {end.args[0]} of {total - 1}; state in {state_path}", flush=True)
        env.close()
        return
    with open(os.path.join(run_dir, "DONE"), "w") as f:
        f.write(f"{runner.current_learning_iteration + 1} iterations\n")
    print(f"[train] RUN_DONE {runner.current_learning_iteration + 1} iterations", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
