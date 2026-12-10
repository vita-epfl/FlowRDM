"""Closed-loop metrics of the driving experiment (paper, Sec. 5.3).

The simulator reports per rollout whether the policy caused a collision, left the road or left the corridor of 4 m
around the recorded route, its route progress, and the distance driven.
"""


def scenario_score(*, at_fault_collision, road_departure, corridor_exit, progress, recorded_distance_m=None,
                   saturation=0.8, short_route_m=5.0):
    """Score of one scenario: 0 on an at-fault collision, a road departure or a corridor exit; otherwise the route
    progress divided by ``saturation`` and capped at 1. A scenario whose recorded route is shorter than
    ``short_route_m`` scores 1 without a failure, as in the evaluation of the simulator."""
    if at_fault_collision or road_departure or corridor_exit:
        return 0.0
    if recorded_distance_m is not None and recorded_distance_m < short_route_m:
        return 1.0
    return min(min(max(progress, 0.0), 1.0) / saturation, 1.0)


def summarize(rollouts):
    """The columns of the result table from one rollout per scenario.

    Args:
        rollouts: dictionaries with ``score``, ``distance_m`` and the flags ``road_departure``, ``at_fault_collision``
            and ``rear_end_collision`` (struck from behind by another vehicle; not at fault).

    Returns:
        ``score`` (mean scenario score), ``km_per_at_fault_event`` (total distance over the number of scenarios with
        an at-fault collision or a road departure) and the three counts.
    """
    at_fault = sum(1 for r in rollouts if r["road_departure"] or r["at_fault_collision"])
    distance_km = sum(r["distance_m"] for r in rollouts) / 1000.0
    return {
        "scenarios": len(rollouts),
        "score": sum(r["score"] for r in rollouts) / len(rollouts),
        "km_per_at_fault_event": distance_km / at_fault if at_fault else float("inf"),
        "road_departure": sum(1 for r in rollouts if r["road_departure"]),
        "at_fault_collision": sum(1 for r in rollouts if r["at_fault_collision"]),
        "rear_end_collision": sum(1 for r in rollouts if r["rear_end_collision"]),
    }
