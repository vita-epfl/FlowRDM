"""Groups of the driving experiment: plans executed from one state, their rewards, and group selection (paper, Sec. 5.3).

At a state the policy samples K plans from one conditioning, and the vehicle controller of the simulator executes each
plan from that state without replanning, against the map and the logged agents. The outcome of this replay scores the
plan. A group is used when it contains both outcomes.
"""

import torch

import flowrdm

FAILURES = ("collision", "road_departure", "corridor_exit", "stall")
SAFE_PROGRESS = 0.8     # a plan without a failure is safe when it keeps this share of the recorded progress ...
STALL_PROGRESS = 0.5    # ... and stalls below this share; in between it is left out
PARKED_M = 3.0          # a plan is also safe where it and the recorded trajectory both move less than this
KEEP_PROGRESS = 0.95    # a safe plan passes when it keeps this share of the recorded progress


def replay_outcome(*, collision, road_departure, corridor_exit, plan_arc_m, recorded_arc_m, valid=True):
    """Outcome of one executed plan: ``"safe"``, one of ``FAILURES``, or ``None`` for a plan that is left out.

    Args:
        collision: the executed path collides with a logged agent (a contact from behind by another agent does not count).
        road_departure: the footprint leaves the road where the recorded trajectory stays on it.
        corridor_exit: the executed path is 3.5 m or more from the recorded route.
        plan_arc_m: distance driven by the executed path over the 6.4 s.
        recorded_arc_m: distance of the recorded trajectory over the same time.
        valid: false for a replay that cannot be scored: an executed path with an acceleration above 50 m/s^2, or a
            collision with an agent that the cameras of the policy never saw at the state. A plan that left the
            road or the corridor before such a collision is valid and fails with that failure.
    """
    if not valid:
        return None
    if collision:
        return "collision"
    if road_departure:
        return "road_departure"
    if corridor_exit:
        return "corridor_exit"
    if plan_arc_m <= PARKED_M and recorded_arc_m <= PARKED_M:
        return "safe"
    if recorded_arc_m <= 0:
        return None  # no recorded progress to compare with
    progress = plan_arc_m / recorded_arc_m
    if progress >= SAFE_PROGRESS:
        return "safe"
    return "stall" if progress < STALL_PROGRESS else None


def plan_rewards(outcomes, progress):
    """Rewards of the plans of one state: 1 for a passing plan, 0 for a failing plan, NaN for a plan that is left out.

    A safe plan passes when it keeps at least 95% of the recorded progress. In a state where no safe plan does, every
    safe plan passes. Safe plans that do not pass and plans without an outcome are left out.

    Args:
        outcomes: per plan ``"safe"``, one of ``FAILURES`` or ``None``.
        progress: per plan the distance driven over the recorded distance.

    Returns:
        ``(K,)`` float64.
    """
    rewards = torch.full((len(outcomes),), float("nan"), dtype=torch.float64)
    safe = [k for k, outcome in enumerate(outcomes) if outcome == "safe"]
    keeping = [k for k in safe if progress[k] >= KEEP_PROGRESS]
    for k in keeping or safe:
        rewards[k] = 1.0
    for k, outcome in enumerate(outcomes):
        if outcome in FAILURES:
            rewards[k] = 0.0
    return rewards


def has_both_outcomes(rewards):
    """Group selection: a state is kept when its group has a passing and a failing plan, that is, when the centered
    weights of its scored plans are not all zero."""
    scored = rewards[~torch.isnan(rewards)]
    if len(scored) == 0:
        return False
    return bool(flowrdm.centered_weights(scored, torch.zeros(len(scored), dtype=torch.long), 1)[1][0])


def centered_advantages(rewards, groups, group_count, *, clip=5.0):
    """Advantage of the policy-gradient baselines (Flow-GRPO and FPO++): the reward minus the mean reward of its group,
    divided by the standard deviation of all rewards, clipped at ``clip``."""
    r = rewards.double()
    g = groups.long()
    counts = torch.bincount(g, minlength=group_count).double().clamp_min(1)
    means = r.new_zeros(group_count).index_add_(0, g, r) / counts
    return ((r - means[g]) / (r.std(unbiased=False) + 1e-4)).clamp(-clip, clip)
