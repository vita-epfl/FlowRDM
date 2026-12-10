"""A toy world and a toy policy: the whole round of the driving experiment on a CPU in about a minute.

    python -m flowrdm_driving.toy --out <dir>

The vehicle drives at 10 m/s along a road of constant curvature, 1.5 m wide to each side of the route. A plan is 64
steps of acceleration and curvature at 10 Hz and is executed exactly. The base policy, a small flow-matching expert
conditioned on the curvature of the road, steers with a bias, so part of its plans leave the road. The script forms
groups with the stochastic sampler, scores the plans, builds the Frenet directions, post-trains the expert for 100
updates with the FlowRDM loss, and prints the share of passing plans before and after.

Everything here is a stand-in for the simulator and the policy of the paper; the functions it calls are the ones a
real policy uses.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch

from . import frenet
from .build_directions import build as build_directions
from .groups import has_both_outcomes, plan_rewards, replay_outcome
from .sampler import sample_group, sample_plan
from .train import Recipe, train

ACCEL_STD, CURVATURE_STD = 0.7, 0.008  # units of the normalized action
SPEED, DT, STEPS = 10.0, 0.1, 64
HALF_WIDTH_M = 1.5
ROUTE_BEHIND_M, ROUTE_AHEAD_M = 30, 150


def plan_positions(actions, speed=SPEED):
    """Positions ``(K, 64, 2)`` of plans ``(K, 64, 2)`` in the frame of the state, by a unicycle model."""
    accel, curvature = actions[..., 0] * ACCEL_STD, actions[..., 1] * CURVATURE_STD
    v = torch.full((len(actions),), float(speed), dtype=actions.dtype)
    heading = torch.zeros_like(v)
    position = torch.zeros(len(actions), 2, dtype=actions.dtype)
    points = []
    for k in range(actions.shape[1]):
        v = (v + accel[:, k] * DT).clamp_min(0.0)
        heading = heading + v * curvature[:, k] * DT
        position = position + v[:, None] * DT * torch.stack([heading.cos(), heading.sin()], 1)
        points.append(position)
    return torch.stack(points, 1)


def route_polyline(curvature):
    """The route as a polyline ``(P, 2)`` through the origin with heading +x, one point per metre."""
    s = torch.arange(-ROUTE_BEHIND_M, ROUTE_AHEAD_M + 1, dtype=torch.float64)
    if abs(curvature) < 1e-9:
        return torch.stack([s, torch.zeros_like(s)], 1)
    return torch.stack([torch.sin(curvature * s) / curvature, (1.0 - torch.cos(curvature * s)) / curvature], 1)


class World:
    """States named ``state_000``, ...; each is a road of its own curvature (in 1/m)."""

    def __init__(self, count, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.curvature = {f"state_{i:03d}": float(c) for i, c in enumerate(0.004 * (2 * torch.rand(count, generator=generator) - 1))}

    def states(self):
        return sorted(self.curvature)

    def replay(self, state, plans_xy):
        """Outcome and progress of each plan: a road departure where a plan is more than 1.5 m from the route."""
        route = route_polyline(self.curvature[state])
        center = frenet.ego_arc(route, float(ROUTE_BEHIND_M))
        ahead = torch.tensor([min(frenet.AHEAD_M, frenet.REACH_M + frenet.REACH_SPEED * DT * (k + 1)) for k in range(STEPS)],
                             dtype=torch.float64).repeat(len(plans_xy))
        s, d = frenet.project(plans_xy.double().reshape(-1, 2), route, center, ahead)
        s, d = s.reshape(len(plans_xy), STEPS), d.reshape(len(plans_xy), STEPS)
        recorded_arc = SPEED * DT * STEPS
        outcomes, progress = [], []
        for k in range(len(plans_xy)):
            arc = float(s[k, -1] - center)
            outcomes.append(replay_outcome(collision=False, road_departure=bool((d[k].abs() > HALF_WIDTH_M).any()), corridor_exit=False,
                                           plan_arc_m=arc, recorded_arc_m=recorded_arc))
            progress.append(arc / recorded_arc)
        return outcomes, progress


class Policy(torch.nn.Module):
    """A flow-matching expert conditioned on the curvature of the road; the stand-in for the backbone is a lookup."""

    def __init__(self, world, width=256):
        super().__init__()
        self.world = world
        self.expert = torch.nn.Sequential(torch.nn.Linear(2 + 2 * STEPS, width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                          torch.nn.SiLU(), torch.nn.Linear(width, 2 * STEPS))
        self.reference = None

    def freeze_reference(self):
        """Keep the current expert as the base policy."""
        self.reference = copy.deepcopy(self.expert).requires_grad_(False)

    def condition(self, state):
        return torch.tensor([self.world.curvature[state] / CURVATURE_STD], dtype=torch.float32)

    def velocity(self, condition, x, t, *, reference=False):
        net = self.reference if reference else self.expert
        inputs = torch.cat([condition.to(x).expand(len(x), 1), t.to(x).reshape(-1, 1), x.flatten(1)], 1)
        return net(inputs).reshape(x.shape)

    def expert_parameters(self):
        return self.expert.parameters()

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        torch.save(self.expert.state_dict(), os.path.join(directory, "expert.pt"))


def pretrain(policy, steps=1500, bias=0.08, spread=0.08, seed=0):
    """Flow matching on plans that follow the road with a steering bias and a spread, both in normalized curvature."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(policy.expert.parameters(), lr=1e-3)
    states = policy.world.states()
    for _ in range(steps):
        batch = [states[int(i)] for i in torch.randint(0, len(states), (64,), generator=generator)]
        condition = torch.stack([policy.condition(state) for state in batch])
        curvature = condition + bias + spread * torch.randn(64, 1, generator=generator)
        target = torch.stack([0.01 * torch.randn(64, STEPS, generator=generator),
                              curvature.expand(64, STEPS) + 0.01 * torch.randn(64, STEPS, generator=generator)], -1)
        noise = torch.randn(target.shape, generator=generator)
        t = torch.rand(64, generator=generator)
        x = t[:, None, None] * target + (1 - t[:, None, None]) * noise
        inputs = torch.cat([condition, t[:, None], x.flatten(1)], 1)
        loss = (policy.expert(inputs).reshape(x.shape) - (target - noise)).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    policy.freeze_reference()


def build_library(policy, path, plans=16, seed=0):
    """Sample a group at every state, score its plans, and keep the states with both outcomes."""
    os.makedirs(os.path.join(path, "groups"), exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    kept = 0
    for state in policy.world.states():
        condition = policy.condition(state)
        chain, times = sample_group(lambda x, t: policy.velocity(condition, x, t), torch.randn(plans, STEPS, 2, generator=generator),
                                    generator=generator)
        plans_xy = plan_positions(chain[:, -1])
        rewards = plan_rewards(*policy.world.replay(state, plans_xy))
        if not has_both_outcomes(rewards):
            continue
        recorded = torch.stack([torch.zeros(STEPS), torch.full((STEPS,), policy.world.curvature[state] / CURVATURE_STD)], -1)
        np.savez(os.path.join(path, "groups", state + ".npz"), chain=chain.numpy(), times=times.numpy(), plan_xy=plans_xy.numpy(),
                 rewards=rewards.numpy(), route=route_polyline(policy.world.curvature[state]).numpy(), route_near=float(ROUTE_BEHIND_M),
                 recorded=recorded.numpy())  # the recorded trajectory follows the road at constant speed
        kept += 1
    return kept


@torch.no_grad()
def passing_share(policy, plans=16, seed=1, reference=False):
    """Share of passing plans over all states, with the deterministic sampler from the same noise for both policies."""
    generator = torch.Generator().manual_seed(seed)
    passed = total = 0
    for state in policy.world.states():
        condition = policy.condition(state)
        noise = torch.randn(plans, STEPS, 2, generator=generator)
        action = sample_plan(lambda x, t: policy.velocity(condition, x, t, reference=reference), noise)
        outcomes, progress = policy.world.replay(state, plan_positions(action))
        passed += sum(outcome == "safe" and share >= 0.95 for outcome, share in zip(outcomes, progress))
        total += plans
    return passed / total


def run(out, states=48, updates=100, rows_per_update=64, learning_rate=1.0e-5, seed=0):
    """The whole round. The expert of the toy policy is a small network, so its learning rate is lower than the paper's."""
    torch.manual_seed(seed)
    policy = Policy(World(states, seed))
    pretrain(policy, seed=seed)
    library = os.path.join(out, "library")
    kept = build_library(policy, library, seed=seed)
    build_directions(library, "frenet_linear")
    recipe = Recipe(method="flowrdm", directions="frenet_linear", updates=updates, rows_per_update=rows_per_update,
                    learning_rate=learning_rate)
    train(policy, library, recipe, os.path.join(out, "run"), seed)
    return {"states_with_both_outcomes": kept, "passing_share_base": passing_share(policy, reference=True),
            "passing_share_post_trained": passing_share(policy)}


def policy(device):
    """Factory for ``flowrdm_driving.train --policy flowrdm_driving.toy:policy``: the pretrained toy policy of ``run``."""
    torch.manual_seed(0)
    toy = Policy(World(48, 0))
    pretrain(toy)
    return toy.to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.out, seed=args.seed), indent=1))


if __name__ == "__main__":
    main()
