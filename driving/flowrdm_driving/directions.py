"""Group directions of the driving experiment (paper, Sec. 5.3 and App. F), through the ``flowrdm`` package.

The kernel is linear in the features, so the witness function of a group is the projection of the features onto the
difference between the mean features of its passing and of its failing plans, and every plan of the group has the same
witness gradient. The group form of the matching direction (paper, Eq. 6) carries it to the actions without a
derivative of the representation: the covariance over the group between the witness values and the actions, rescaled
to unit root mean square.
"""

import flowrdm

def group_directions(actions, rewards, groups, group_count, *, features=None, kernel="linear", bandwidth=None,
                     rewards_as_witness=False):
    """One direction per group, carried by each of its plans.

    Args:
        actions: ``(N, 64, 2)`` normalized actions (acceleration and curvature) of the scored plans.
        rewards: ``(N,)`` 1 for a passing plan, 0 for a failing plan.
        groups: ``(N,)`` integer index of the state of every plan.
        group_count: number of states.
        features: ``(N, D)`` features of the plans (``frenet_features`` or ``cartesian_features``).
        kernel: ``"linear"`` or ``"gaussian"``, the kernel of the MMD witness in the features.
        bandwidth: the Gaussian bandwidth, in feature units.
        rewards_as_witness: use the reward of each plan in place of its witness value; needs no features and no kernel
            (the ablation "Rewards as witness").

    Returns:
        ``directions`` ``(N, 64, 2)`` float64 with unit root mean square in every group that has both outcomes and zero
        elsewhere, and ``active`` ``(group_count,)`` bool.
    """
    alpha, active = flowrdm.centered_weights(rewards, groups, group_count)
    if rewards_as_witness:
        values = rewards.double()
    else:
        if features is None:
            raise ValueError("the witness needs the features of the plans")
        values = flowrdm.witness_values(features, alpha, groups, group_count, kernel=kernel, bandwidth=bandwidth)
    directions = flowrdm.group_direction(values, actions.double(), groups, group_count)
    directions, scale = flowrdm.normalize_group_rms(directions, groups, group_count, active)
    return directions, active & (scale > 0)


def feature_bandwidth(features, groups, group_count, *, multiplier=0.6):
    """Bandwidth of the Gaussian-kernel ablation: ``multiplier`` times the median within-group feature distance of
    samples of the base policy, then kept fixed (3.96 m in the paper)."""
    return flowrdm.median_bandwidth(features, groups, group_count, multiplier=multiplier)
