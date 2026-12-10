"""Group selection: spend the samples of the next round on conditions with unequal rewards (paper, Sec. 3.2)."""

import math

import torch


@torch.no_grad()
def group_balance(rewards, group_count, samples_per_group):
    """Which groups carry a direction, and how evenly the rewards of each split around their mean.

    Args:
        rewards: ``(group_count * samples_per_group,)`` rewards, the samples of a group in consecutive positions.

    Returns:
        ``active`` ``(group_count,)`` bool, true when the rewards of the group are not all equal, and ``balance``
        ``(group_count,)`` float64, the effective number of samples behind the group's centered weights
        ``(sum_k |r_k - mean r|)^2 / sum_k (r_k - mean r)^2``: 1 when a single sample differs from the rest, ``K``
        when the rewards split evenly into two values. Zero for inactive groups.
    """
    r = torch.as_tensor(rewards).detach().double().cpu().reshape(group_count, samples_per_group)
    active = r.amax(1) > r.amin(1)
    deviation = r - r.mean(1, keepdim=True)
    squares = deviation.square().sum(1)
    balance = torch.where(active & (squares > 0), deviation.abs().sum(1).square() / squares.clamp_min(1e-300),
                          torch.zeros(group_count, dtype=torch.float64))
    return active, balance


@torch.no_grad()
def select_groups(rewards, group_count, samples_per_group, *, generator=None, power=1.0):
    """The groups whose conditions are sampled again in the next round.

    ``count = min(#active, #inactive)`` active groups are drawn without replacement with probability proportional to
    ``balance ** power``: every slot that an equal-reward group used in this round goes to a condition known to have
    unequal rewards. While every group is active, nothing is carried over.

    Returns:
        ``ranking``, the active groups in draw order, and ``count``. Carry over the first ``count`` groups of the
        ranking; when two groups share a condition, skip the second and continue down the ranking.
    """
    active, balance = group_balance(rewards, group_count, samples_per_group)
    n_active = int(active.sum())
    count = min(n_active, group_count - n_active)
    u = torch.rand(group_count, generator=generator, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
    gumbel = -torch.log(-torch.log(u))
    ranking = sorted((i for i in range(group_count) if bool(active[i])),
                     key=lambda i: -(float(power) * math.log(max(float(balance[i]), 1e-300)) + float(gumbel[i])))
    return ranking, count
