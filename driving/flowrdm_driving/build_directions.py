"""Group directions of a library for one recipe (paper, Sec. 5.3 and App. F).

    python -m flowrdm_driving.build_directions --library <library> --fit-scales
    python -m flowrdm_driving.build_directions --library <library> --name frenet_linear --features frenet --kernel linear \
        --arc-scale 0.7756988321518206

``--fit-scales`` prints the scale of the arc-length features and the bandwidth of the Gaussian-kernel ablation,
estimated on the plans of the library, which are samples of the base policy; both are then passed as fixed values.
Every other call writes ``<library>/directions/<name>/<state>.npz`` with the unit-RMS direction of the state's group
(``direction``, ``(64, 2)``) and whether the group has both outcomes (``active``).
"""

import argparse
import json
import os

import numpy as np
import torch

from .directions import feature_bandwidth, group_directions
from .frenet import arc_scale as fit_arc_scale
from .frenet import cartesian_features, ego_arc, frenet_features

FEATURES = ("frenet", "cartesian")


def states_of(library):
    folder = os.path.join(library, "groups")
    return sorted(name[: -len(".npz")] for name in os.listdir(folder) if name.endswith(".npz"))


def scored_plans(group):
    """Actions, positions and rewards of the scored plans of one group file."""
    rewards = torch.from_numpy(group["rewards"]).double()
    scored = ~torch.isnan(rewards)
    actions = torch.from_numpy(group["chain"][:, -1]).double()[scored]
    return actions, torch.from_numpy(group["plan_xy"]).double()[scored], rewards[scored]


def features_of(group, plans_xy, kind, scale):
    if kind == "cartesian":
        return cartesian_features(plans_xy)
    route = torch.from_numpy(group["route"]).double()
    return frenet_features(plans_xy, route, ego_arc(route, float(group["route_near"])), arc_scale=scale)


def fit_scales(library):
    """Arc scale and Gaussian bandwidth (0.6 times the median within-group feature distance) of the scored plans."""
    features, index = [], []
    states = states_of(library)
    for i, state in enumerate(states):
        group = np.load(os.path.join(library, "groups", state + ".npz"))
        _, plans_xy, _ = scored_plans(group)
        if len(plans_xy) == 0:
            continue
        features.append(features_of(group, plans_xy, "frenet", 1.0))
        index.append(torch.full((len(plans_xy),), i))
    features, index = torch.cat(features), torch.cat(index)
    scale = fit_arc_scale(features, index, len(states))
    features[:, : features.shape[1] // 2] *= scale
    return {"arc_scale": scale, "bandwidth": feature_bandwidth(features, index, len(states)), "plans": len(features)}


def build(library, name, *, features="frenet", kernel="linear", arc_scale=1.0, bandwidth=None, rewards_as_witness=False):
    """Write the directions ``<library>/directions/<name>`` and return the numbers of states and of active groups."""
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}")
    out = os.path.join(library, "directions", name)
    os.makedirs(out, exist_ok=True)
    states, active_count = states_of(library), 0
    for state in states:
        group = np.load(os.path.join(library, "groups", state + ".npz"))
        actions, plans_xy, rewards = scored_plans(group)
        direction, active = torch.zeros(group["chain"].shape[2:], dtype=torch.float64), False
        if len(rewards):
            phi = None if rewards_as_witness else features_of(group, plans_xy, features, arc_scale)
            index = torch.zeros(len(rewards), dtype=torch.long)
            directions, flags = group_directions(actions, rewards, index, 1, features=phi, kernel=kernel, bandwidth=bandwidth,
                                                 rewards_as_witness=rewards_as_witness)
            direction, active = directions[0], bool(flags[0])
        np.savez(os.path.join(out, state + ".npz"), direction=direction.numpy().astype(np.float32), active=active)
        active_count += int(active)
    return {"states": len(states), "active": active_count, "directions": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True)
    parser.add_argument("--name", help="folder of the directions under <library>/directions")
    parser.add_argument("--features", choices=FEATURES, default="frenet")
    parser.add_argument("--kernel", choices=["linear", "gaussian"], default="linear")
    parser.add_argument("--rewards-as-witness", action="store_true", help="the rewards in place of the witness values; no features")
    parser.add_argument("--arc-scale", type=float, default=1.0, help="factor of the arc-length features (the paper: 0.7756988321518206)")
    parser.add_argument("--bandwidth", type=float, default=None, help="Gaussian bandwidth in metres (the paper: 3.9571187916373436)")
    parser.add_argument("--fit-scales", action="store_true", help="print the arc scale and the bandwidth estimated on the library")
    args = parser.parse_args()
    if args.fit_scales:
        print(json.dumps(fit_scales(args.library)))
        return
    if args.name is None:
        parser.error("--name is required")
    print(json.dumps(build(args.library, args.name, features=args.features, kernel=args.kernel, arc_scale=args.arc_scale,
                           bandwidth=args.bandwidth, rewards_as_witness=args.rewards_as_witness)))


if __name__ == "__main__":
    main()
