"""The representation of the driving experiment: a plan in the Frenet frame of the route (paper, Sec. 5.3 and App. F).

A plan is 64 positions at 10 Hz in the frame of the vehicle at the state (x forward, y left, origin at the vehicle).
The route is the recorded trajectory of the scenario as a polyline in the same frame. The features of a plan are its
arc length along the route relative to the vehicle, times a fixed scale, and its signed lateral offset (left positive)
at eight horizons between 0.5 and 6.4 s: 16 numbers. The Cartesian ablation uses the positions at the same horizons.
"""

import torch

HORIZONS_S = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.4)
PLAN_DT_S = 0.1
BEHIND_M = 30.0        # a point projects onto the route between 30 m behind the vehicle ...
AHEAD_M = 300.0        # ... and 300 m ahead of it, and at time t at most REACH_M + REACH_SPEED * t ahead
REACH_M = 30.0
REACH_SPEED = 40.0     # m/s


def horizon_indices(horizons=HORIZONS_S, dt=PLAN_DT_S):
    """Index of the plan point at each horizon; point ``k`` is at time ``(k + 1) dt``."""
    return [int(round(t / dt)) - 1 for t in horizons]


def _segments(route):
    start = route[:-1]
    step = route[1:] - start
    length = torch.linalg.vector_norm(step, dim=-1)
    unit = step / length.clamp_min(1e-9).unsqueeze(-1)
    arc = torch.cumsum(length, dim=-1) - length
    return start, unit, length, arc


def project(points, route, center, ahead):
    """Frenet coordinates of points on a polyline.

    Each point is assigned to its nearest segment among the segments that overlap the arc window
    ``[center - BEHIND_M, center + ahead]``; the window keeps a point on the pass of the route that the vehicle is on
    where the route crosses itself or doubles back. The coordinates are not clamped to the segment, so they continue
    linearly beyond its ends.

    Args:
        points: ``(N, 2)``.
        route: ``(P, 2)`` polyline.
        center: arc length of the vehicle on the route.
        ahead: ``(N,)`` or a number, upper end of the window relative to ``center``.

    Returns:
        ``s`` ``(N,)`` arc length along the route and ``d`` ``(N,)`` lateral offset, positive to the left.
    """
    route = route.to(points.dtype)
    start, unit, length, arc = _segments(route)
    low = center - BEHIND_M
    high = center + torch.as_tensor(ahead, dtype=points.dtype, device=points.device).reshape(-1, 1)
    inside = ((arc + length).unsqueeze(0) >= low) & (arc.unsqueeze(0) <= high)
    inside = inside | ~inside.any(dim=-1, keepdim=True)  # an empty window falls back to all segments
    rel = points[:, None, :] - start[None, :, :]
    along = (rel * unit[None]).sum(-1)
    clamped = torch.minimum(along.clamp_min(0.0), length[None])
    distance2 = (rel - clamped.unsqueeze(-1) * unit[None]).pow(2).sum(-1).masked_fill(~inside, float("inf"))
    index = distance2.argmin(dim=-1)
    rel = points - start[index]
    s = arc[index] + (rel * unit[index]).sum(-1)
    d = unit[index, 0] * rel[:, 1] - unit[index, 1] * rel[:, 0]
    return s, d


def ego_arc(route, near):
    """Arc length of the vehicle (the origin of the frame) on the route, searched within 30 m of the arc ``near``."""
    origin = route.new_zeros(1, 2)
    s, _ = project(origin, route, near, REACH_M)
    return s[0]


def frenet_features(plans_xy, route, center, *, arc_scale=1.0, horizons=HORIZONS_S):
    """Frenet features of the plans of one state.

    Args:
        plans_xy: ``(K, 64, 2)`` plan positions in the frame of the state.
        route: ``(P, 2)`` route polyline in the same frame.
        center: arc length of the vehicle on the route (``ego_arc``), the centre of the projection window.
        arc_scale: factor of the arc-length features (``arc_scale``), fixed for the whole experiment.

    Returns:
        ``(K, 16)``: the scaled arc lengths relative to the vehicle at the horizons, then the lateral offsets.
    """
    index = horizon_indices(horizons)
    points = plans_xy[:, index, :2]
    count = points.shape[0]
    ahead = torch.tensor([min(AHEAD_M, REACH_M + REACH_SPEED * t) for t in horizons], dtype=points.dtype, device=points.device)
    s, d = project(points.reshape(-1, 2), route, center, ahead.repeat(count))
    s_ego = ego_arc(route.to(points.dtype), center)
    return torch.cat([arc_scale * (s.reshape(count, len(index)) - s_ego), d.reshape(count, len(index))], dim=1)


def cartesian_features(plans_xy, *, horizons=HORIZONS_S):
    """``(K, 16)``: the positions ``(x, y)`` of the plans at the horizons, in metres (the Cartesian ablation)."""
    return plans_xy[:, horizon_indices(horizons), :2].reshape(plans_xy.shape[0], -1)


def pooled_within_std(values, groups, group_count):
    """Standard deviation per column within the groups, pooled over the groups with two or more rows."""
    x = values.double()
    g = groups.long()
    counts = torch.bincount(g, minlength=group_count).double()
    means = x.new_zeros(group_count, x.shape[1]).index_add_(0, g, x) / counts.clamp_min(1)[:, None]
    squares = (x - means[g]).pow(2)
    use = (counts >= 2)[g]
    freedom = float((counts[counts >= 2] - 1).sum())
    return (squares[use].sum(0) / max(freedom, 1.0)).sqrt()


def arc_scale(features, groups, group_count):
    """The factor of the arc-length features: the pooled within-group standard deviation of the lateral offset over
    that of the arc length, both at the last horizon. ``features`` are Frenet features computed with ``arc_scale=1``
    on samples of the base policy; the factor is then kept fixed (0.776 in the paper)."""
    std = pooled_within_std(features, groups, group_count)
    half = features.shape[1] // 2
    return float(std[-1] / std[half - 1].clamp_min(1e-6))
