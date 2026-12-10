"""The scored plans as training rows (paper, App. F).

A library holds one file per state, ``<library>/groups/<state>.npz``:

    chain        (K, S + 1, 64, 2)  sampling chains of the K plans (``sampler.sample_group``); the last state is the action
    times        (S + 1,)           data fraction of the chain states
    plan_xy      (K, 64, 2)         positions of the plans in the frame of the state, in metres (from the policy's action space)
    rewards      (K,)               1 passing, 0 failing, NaN left out (``groups.plan_rewards``)
    route        (P, 2)             the recorded route as a polyline in the same frame
    route_near   ()                 arc length on the route near which the vehicle is
    plan_action  (K, 64, 2)         optional: the plan positions encoded again as actions by the action space of the policy,
                                    the target of the ablation "Passing plans only"; the sampled action when absent
    recorded     (64, 2)            optional: the recorded trajectory as a normalized action (the ablation that trains toward it)

and the directions of a recipe, ``<library>/directions/<name>/<state>.npz`` with ``direction`` ``(64, 2)`` and ``active``
(``build_directions``). A row is one scored plan of one state.
"""

import math
import os

import numpy as np
import torch


def list_rows(library, *, passing_only=False):
    """Rows ``(state, plan)`` of a library: the scored plans state by state, or only the passing ones."""
    rows = []
    folder = os.path.join(library, "groups")
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".npz"):
            continue
        rewards = np.load(os.path.join(folder, name))["rewards"]
        for plan, reward in enumerate(rewards):
            if np.isfinite(reward) and (reward > 0.5 or not passing_only):
                rows.append((name[: -len(".npz")], plan))
    return rows


def cached_state_index(row, chain_steps):
    """The chain state at which a row is trained: one of the ``chain_steps`` cached states, fixed by the row's index
    for every pass over the rows."""
    return (row * 2654435761) % chain_steps


def fresh_noise(seed, row, shape=(64, 2)):
    """Noise level and noise sample of a row for the losses on fresh noise (DiffusionNFT, FPO++).

    The data fraction follows the training law of the policy, ``t = 0.999 (1 - Beta(1.5, 1))``.
    """
    generator = np.random.default_rng([int(seed), 0, int(row)])
    t = float(0.999 * (1.0 - generator.beta(1.5, 1.0)))
    return t, torch.from_numpy(generator.standard_normal(shape).astype(np.float32))


def update_rows(row_count, updates, rows_per_update, seed):
    """Row indices of every update: consecutive entries of seeded permutations of the rows. One pass over 25,662 rows
    is 101 updates of 256 rows; the last update starts a second permutation."""
    if row_count < 1:
        raise ValueError("the library has no rows for this recipe")
    generator = np.random.default_rng(seed)
    sequence = []
    while len(sequence) < updates * rows_per_update:
        sequence.extend(generator.permutation(row_count).tolist())
    return [sequence[u * rows_per_update : (u + 1) * rows_per_update] for u in range(updates)]


def learning_rate(update, updates, peak, *, warmup=0.04, floor=0.01):
    """Learning rate of update ``update`` (0-based): linear warm-up from 0 over ``int(warmup * updates)`` updates, then
    a cosine to ``floor * peak``. With 101 updates: 0, peak / 3, 2 peak / 3, peak, then the cosine."""
    warm = int(warmup * updates)
    if update < warm:
        return peak * update / max(1, warm - 1)
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * (update - warm) / max(1, updates - warm))))
