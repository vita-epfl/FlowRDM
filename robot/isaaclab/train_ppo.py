# Adapted from scripts/rsl_rl/train.py of HybridRobotics/whole_body_tracking at commit cd65172 (BeyondMimic, MIT), which
# is adapted from Isaac Lab:
# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Gaussian PPO baseline of motion tracking: BeyondMimic's released configuration, as a run over several jobs.

    python train_ppo.py --task Tracking-Flat-G1-v0 --headless --seed 0 --max_iterations 3001 --run_dir <dir> --chain \
        env.commands.motion.motion_file=<file.npz> agent.save_interval=1000

The learner is the PPO of RSL-RL with the agent configuration that ``whole_body_tracking`` registers for the task
(``G1FlatPPORunnerCfg``), unchanged: what BeyondMimic's ``scripts/rsl_rl/train.py`` runs. This script differs from it in
three points, none of which changes the learner: the motion is a local file in place of a registry artifact, with the
plain ``OnPolicyRunner`` of RSL-RL; the run directory, ``metrics.jsonl`` and ``DONE`` are those of ``train.py``; and
``--chain``, ``--deadline`` and ``--state_every`` continue a run over several jobs as ``train.py`` does.

One PPO iteration collects 24 steps per environment and one iteration of the flow policies 48, so 3,000 PPO iterations
are the 295M environment steps of 1,500 iterations of FPO++ and FlowRDM. The checkpoint ``model_3000.pt`` is written
after the 3,001st iteration.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

argv = sys.argv.copy()
parser = argparse.ArgumentParser(description="Gaussian PPO with BeyondMimic's released configuration.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None, help="Training iterations of the run, over all its jobs.")
parser.add_argument("--run_dir", type=str, required=True, help="Log directory of the run.")
parser.add_argument("--chain", action="store_true", help="Continue from <run_dir>/resume_state.pt if it exists.")
parser.add_argument("--deadline", type=float, default=0.0, help="Epoch seconds after which the job stops at the next iteration (0: never).")
parser.add_argument("--state_every", type=int, default=50, help="Iterations between two writes of resume_state.pt.")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
sys.argv = [sys.argv[0]] + overrides
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import json
import os
import time

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import whole_body_tracking.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

START = time.time()


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    common.set_overrides(overrides, agent_cfg, env_cfg)
    if args.seed is not None:
        agent_cfg.seed = args.seed
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.device is not None:
        agent_cfg.device = args.device
    agent_cfg.logger = "tensorboard"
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
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=run_dir, device=agent_cfg.device)

    first = 0
    if resuming:
        first = common.load_state(runner, env, state_path)
        common.restart_episodes(env)
        common.drop_metrics_from(run_dir, first)
        print(f"[train_ppo] continuing {run_dir} at iteration {first}", flush=True)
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
        f.write(json.dumps({"argv": argv, "task": args.task, "seed": agent_cfg.seed, "algo": "ppo", "num_envs": env.num_envs,
                            "num_steps_per_env": runner.num_steps_per_env, "max_iterations": total, "first_iteration": first,
                            "torch": torch.__version__}) + "\n")
    print(f"[train_ppo] envs={env.num_envs} steps_per_env={runner.num_steps_per_env} iterations {first}..{total - 1}", flush=True)

    common.keep_state_while_learning(runner, env, run_dir=run_dir, total=total, state_every=args.state_every, deadline=args.deadline)
    try:
        runner.learn(num_learning_iterations=total - first, init_at_random_ep_len=True)
    except common.JobEnd as end:
        runner.writer.close()
        print(f"[train_ppo] JOB_END after iteration {end.args[0]} of {total - 1}; state in {state_path}", flush=True)
        env.close()
        return
    runner.writer.close()
    with open(os.path.join(run_dir, "DONE"), "w") as f:
        f.write(f"{runner.current_learning_iteration + 1} iterations\n")
    print(f"[train_ppo] RUN_DONE {runner.current_learning_iteration + 1} iterations", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
