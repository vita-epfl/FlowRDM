"""FlowRDM on a two-dimensional flow model, in about a minute on a CPU.

A small velocity network is trained by flow matching on a ring of eight Gaussians. The reward is 1 for samples in the
right half plane and 0 elsewhere. Each round samples a group, weights it by reward, takes the MMD witness gradient with a
Gaussian kernel on the samples themselves (identity representation) and fits the shifted velocity targets.

    python examples/toy_2d.py
"""

import argparse
import math

import torch

import flowrdm


def ring(n, generator):
    angle = torch.randint(0, 8, (n,), generator=generator) * (math.pi / 4)
    return 2.0 * torch.stack([angle.cos(), angle.sin()], 1) + 0.15 * torch.randn(n, 2, generator=generator)


class Velocity(torch.nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, t[:, None]], 1))


@torch.no_grad()
def sample(model, noise, times):
    """Euler steps x_{n-1} = x_n + (t_{n-1} - t_n) v(x_n, t_n) from t = 1 to t = 0; returns the sample and the cached states."""
    x, states = noise, []
    for t, t_next in zip(times[:-1], times[1:]):
        states.append(x)
        x = x + (t_next - t) * model(x, t.expand(len(x)))
    return x, torch.stack(states, 1)  # (K, 2), (K, N, 2)


def reward(x):
    return (x[:, 0] > 0).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--group", type=int, default=256, help="samples per round")
    parser.add_argument("--steps", type=int, default=10, help="sampler steps")
    parser.add_argument("--step-size", type=float, default=0.3, help="eta")
    parser.add_argument("--kernel", default="gaussian", choices=flowrdm.KERNELS)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    model = Velocity()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(3000):  # flow matching: x_t = (1 - t) x_0 + t eps, velocity eps - x_0
        x0, eps, t = ring(512, generator), torch.randn(512, 2, generator=generator), torch.rand(512, generator=generator)
        loss = (model((1 - t[:, None]) * x0 + t[:, None] * eps, t) - (eps - x0)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    times = torch.linspace(1.0, 0.0, args.steps + 1)
    groups = torch.zeros(args.group, dtype=torch.long)  # one condition: the whole round is one group
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    bandwidth = None
    for round_index in range(args.rounds + 1):
        x, states = sample(model, torch.randn(args.group, 2, generator=generator), times)
        r = reward(x)
        print(f"round {round_index:2d}  mean reward {float(r.mean()):.3f}")
        if round_index == args.rounds:
            break
        alpha, active = flowrdm.centered_weights(r, groups, 1)
        if not bool(active.any()):
            continue  # equal rewards: the group carries no direction
        if bandwidth is None and args.kernel == "gaussian":  # fixed at the first round
            bandwidth = flowrdm.median_bandwidth(x, groups, 1, multiplier=0.5)
        d, _ = flowrdm.witness_gradient(x, alpha, groups, 1, kernel=args.kernel, bandwidth=bandwidth)
        g, _ = flowrdm.normalize_group_rms(d.float(), groups, 1, active)  # identity representation: g = d
        flat_states = states.reshape(-1, 2)
        flat_times = times[:-1].repeat(args.group)
        with torch.no_grad():
            old = model(flat_states, flat_times)
        directions = g[:, None, :].expand(-1, args.steps, -1).reshape(-1, 2)
        for _ in range(20):
            loss = flowrdm.regression_loss(model(flat_states, flat_times), old, directions, flat_times, step_size=args.step_size).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    main()
