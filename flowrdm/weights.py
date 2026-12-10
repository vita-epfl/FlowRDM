"""Centered weights of a group: the reward-weighted group minus the group itself (paper, Sec. 3.3 and App. C)."""

import torch

SCALES = ("mad", "count", "none")


def _check_groups(rewards, groups, group_count):
    if isinstance(group_count, bool) or not isinstance(group_count, int) or group_count < 1:
        raise ValueError("group_count must be a positive integer")
    if rewards.numel() != groups.numel():
        raise ValueError("one reward and one group index per sample")
    if groups.dtype not in (torch.int32, torch.int64):
        raise ValueError("groups must be integer indices")
    if (groups < 0).any() or (groups >= group_count).any():
        raise ValueError("group index out of range")
    if not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite")


@torch.no_grad()
def centered_weights(rewards, groups, group_count, *, scale="mad"):
    """First-order centered weights ``alpha`` and the mask of the groups that carry a direction.

    Within every group the weights are proportional to ``r_k - mean(r)`` and sum to zero. ``scale`` sets the positive
    factor of each group:

    * ``"mad"``:   ``alpha_k = (r_k - mean r) / ((K - 1) * s)``, ``s`` the mean absolute deviation of the group's rewards
      (the weights of the image experiments; ``sum_k alpha_k x_k`` is then DiffusionART's covariance signal).
    * ``"count"``: ``alpha_k = (r_k - mean r) / K``, the first-order form of ``softmax(r / beta) - 1 / K`` at ``beta = 1``.
      Use it when the rewards have one scale across groups (an advantage) and the direction should keep its length.
    * ``"none"``:  ``alpha_k = r_k - mean r``.

    A group whose rewards are all equal has ``alpha = 0`` and is inactive: reweighting leaves it unchanged, so it carries
    no direction.

    Args:
        rewards: ``(N,)`` rewards.
        groups: ``(N,)`` integer group index of every sample, in ``[0, group_count)``.
        group_count: number of groups.

    Returns:
        ``alpha`` ``(N,)`` float64 and ``active`` ``(group_count,)`` bool.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    r = rewards.detach().double().reshape(-1)
    _check_groups(r, groups.reshape(-1), group_count)
    g = groups.reshape(-1).long()
    counts = torch.bincount(g, minlength=group_count).double()
    maxima = r.new_full((group_count,), -torch.inf).scatter_reduce_(0, g, r, reduce="amax")
    minima = r.new_full((group_count,), torch.inf).scatter_reduce_(0, g, r, reduce="amin")
    active = (counts > 1) & (maxima > minima)
    means = r.new_zeros(group_count).index_add_(0, g, r) / counts.clamp_min(1)
    centered = r - means[g]
    if scale == "count":
        alpha = centered / counts[g].clamp_min(1)
    elif scale == "mad":
        mad = r.new_zeros(group_count).index_add_(0, g, centered.abs()) / counts.clamp_min(1)
        alpha = centered / ((counts[g] - 1).clamp_min(1) * torch.where(mad[g] > 0, mad[g], 1.0))
    else:
        alpha = centered
    return torch.where(active[g], alpha, 0.0), active
