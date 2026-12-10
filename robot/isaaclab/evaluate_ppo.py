# Adapted from scripts/rsl_rl/play.py of HybridRobotics/whole_body_tracking at commit cd65172 (BeyondMimic), MIT licence
# (../licenses/whole_body_tracking-MIT.txt).

"""Evaluate the checkpoints of a Gaussian PPO run (``train_ppo.py``) on the start phases of ``evaluate.py``.

    python evaluate_ppo.py --task Tracking-Flat-G1-v0 --headless --ckpt_dir <run_dir> --out <file.jsonl> --every 1000 \
        env.commands.motion.motion_file=<file.npz>

``common.uniform_start_episodes`` with the mean action of the policy: one episode in each of the 4,096 environments from
the start phases that ``evaluate.py --protocol uniform_start`` gives the flow policies. One checkpoint per call: the
first one without a line in ``--out``. Before the pass the episode loop of the released evaluation runs twice with the
mean action and with sampled actions.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate checkpoints of the Gaussian PPO baseline.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--ckpt_dir", type=str, required=True, help="Directory with model_<iteration>.pt.")
parser.add_argument("--out", type=str, required=True, help="Output file, one JSON line per checkpoint.")
parser.add_argument("--every", type=int, default=1000, help="Evaluate the checkpoints at multiples of this iteration count.")
parser.add_argument("--first", type=int, default=0, help="Skip the checkpoints before this iteration.")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
if not os.path.isdir(args.ckpt_dir):
    parser.error(f"--ckpt_dir {args.ckpt_dir} is not a directory")
sys.argv = [sys.argv[0]] + overrides
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import json
import time

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import whole_body_tracking.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    common.set_overrides(overrides, agent_cfg, env_cfg)
    agent_cfg.seed = args.seed
    if args.device is not None:
        agent_cfg.device = args.device
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    done = common.evaluated(args.out)
    saved = common.checkpoints(args.ckpt_dir, every=args.every, first=args.first)
    todo = [(it, path) for it, path in saved if it not in done]
    print(f"[evaluate_ppo] {len(todo)} of {len(saved)} checkpoints of {args.ckpt_dir} are not evaluated yet", flush=True)
    for iteration, path in todo[:1]:
        start = time.time()
        loaded = torch.load(path, map_location=runner.device, weights_only=False)
        runner.alg.policy.load_state_dict(loaded["model_state_dict"])
        if runner.empirical_normalization:
            runner.obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
            runner.privileged_obs_normalizer.load_state_dict(loaded["privileged_obs_norm_state_dict"])
        runner.eval_mode()
        def mean_action(obs):
            return runner.alg.policy.act_inference(runner.obs_normalizer(obs))

        def sampled_action(obs):
            return runner.alg.policy.act(runner.obs_normalizer(obs))

        for _ in range(2):
            common.first_episodes(env, mean_action, runner.device)
            common.first_episodes(env, sampled_action, runner.device)
        result = common.uniform_start_episodes(env, mean_action, runner.device, agent_cfg.seed)
        row = {"it": iteration, "protocol": "uniform_start", "seed": agent_cfg.seed, "num_envs": env.num_envs, **result,
               "seconds": round(time.time() - start, 1)}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("[evaluate_ppo] " + json.dumps(row), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
