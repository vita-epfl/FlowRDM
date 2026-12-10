"""Update windows of a video rollout: which cached states each optimizer step trains, on every rank.

An item is a cached state ``(sample, sampler step)``. Every update takes whole prompt groups. A rank whose groups
train in another update still runs the same number of forward and backward passes with weight 0 (FSDP runs
collectives inside the model, so every rank must make the same calls). ``share_windows`` hands the items of the ranks
that hold more than the mean to the ranks that hold less, which evaluate them under the lender's prompt: the update
is the same and almost no pass is padding.
"""

from dataclasses import dataclass

import torch

from ...training.objectives import _indices


def train_positions(selected, train_steps=None):
    """Per sample the sampler steps that are trained: the steps drawn for it (``selected``), or those of them that
    are in ``train_steps``. Every sampler step is cached, so slot and step coincide."""
    keep = None if not train_steps else set(int(step) for step in train_steps)
    return [[int(step) for step in row if keep is None or int(step) in keep] for row in selected.tolist()]


def window_groups(p, *, world, rank, round_index, updates=2, split=False):
    """The local prompt groups of every update. A rank with several groups cuts a permutation of them, seeded by the
    rollout and the rank, into ``updates`` parts. With one group per rank, or one group per pair of ranks (``split``),
    a permutation of all groups of the rollout, seeded by the rollout alone and therefore the same on every rank, is
    cut into ``updates`` parts: the rank's group trains in one update, and both ranks of a pair train together."""
    if split:
        groups = world // 2
        if world % 2 or groups % updates:
            raise ValueError(f"split groups need world / 2 groups divisible by {updates} updates")
        generator = torch.Generator().manual_seed(7_000_003 * int(round_index) + 31)
        order = torch.randperm(groups, generator=generator).tolist()
        size = groups // updates
        return [[0] if int(rank) // 2 in order[w * size:(w + 1) * size] else [] for w in range(updates)]
    if p % updates == 0:
        generator = torch.Generator().manual_seed(7_000_003 * int(round_index) + 104_729 * int(rank) + 29)
        order = torch.randperm(p, generator=generator).tolist()
        size = p // updates
        return [order[w * size:(w + 1) * size] for w in range(updates)]
    if p == 1:
        if world % updates:
            raise ValueError(f"one prompt per rank needs a number of ranks divisible by {updates} updates")
        generator = torch.Generator().manual_seed(7_000_003 * int(round_index) + 31)
        order = torch.randperm(world, generator=generator).tolist()
        size = world // updates
        return [[0] if int(rank) in order[w * size:(w + 1) * size] else [] for w in range(updates)]
    raise ValueError(f"a rank needs a number of prompts divisible by {updates} updates, or one prompt (got {p})")


def window_items(selected, trained, *, train_steps, p, k, world, rank, round_index, updates=2, split=False):
    """This rank's items ``(sample, step)`` of every update (sample = group * k + j; with ``split`` the rank's K / 2
    samples of its group: p = 1, k = K / 2)."""
    positions = train_positions(selected, train_steps)
    windows = []
    for groups in window_groups(p, world=world, rank=rank, round_index=round_index, updates=updates, split=split):
        items = []
        for group in groups:
            for j in range(k):
                row = group * k + j
                if trained is not None and not bool(trained[row]):
                    continue
                items.extend((row, step) for step in positions[row])
        windows.append(items)
    return windows


def pad_windows(windows, device, *, fallback=None):
    """A collective: every update padded to the largest item count of any rank with weight-0 items. Returns
    ``[(items with weights, this rank's number of real items)]`` and the metrics of every update."""
    import torch.distributed as dist

    distributed = dist.is_available() and dist.is_initialized()
    counts = torch.tensor([len(w) for w in windows], dtype=torch.int64, device=device)
    peak, total = counts.clone(), counts.clone()
    if distributed:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        dist.all_reduce(total)
    filler = [item for window in windows for item in window] or list(fallback or [(0, 0)])
    out, metrics = [], []
    for w, items in enumerate(windows):
        target = int(peak[w])
        if int(total[w]) <= 0:
            raise ValueError(f"update {w} of the rollout has no item on any rank")
        padded = [(r, s, 1.0) for r, s in items] + [(*filler[i % len(filler)], 0.0) for i in range(target - len(items))]
        out.append((tuple(padded), float(len(items))))
        world = dist.get_world_size() if distributed else 1
        metrics.append({"flowrdm/window_items": float(total[w]), "flowrdm/window_padding": float(target * world - total[w])})
    return out, metrics


class WindowObjective:
    """Items ``(sample, step, weight)``: weight 1 for an item of the update, 0 for padding (the passes run, the loss
    is multiplied by 0)."""

    def __init__(self, objective, *, restore=False, split_guidance=False):
        self.objective, self.restore = objective, bool(restore)
        adapter = getattr(objective.predict, "adapter", None)
        if split_guidance and not hasattr(adapter, "run_deferred_branches"):
            raise ValueError("flowrdm.split_guidance needs a policy closure whose adapter splits the guidance branches")
        self._split_adapter = adapter if split_guidance else None
        self.lent, self.own_rows = None, None

    def lend(self, lent, own_rows):
        """Items with sample >= ``own_rows`` belong to the objective ``lent`` of the items handed over by other ranks."""
        self.lent, self.own_rows = lent, int(own_rows)

    @property
    def has_guidance(self):
        return self.objective.has_guidance

    @property
    def has_training_signal(self):
        return self.objective.has_guidance or (self.restore and bool(self.objective.row_anchors.any()))

    def __call__(self, items):
        pairs = [(int(r), int(s)) for r, s, _ in items]
        weight = torch.tensor([float(w) for _, _, w in items], dtype=torch.float32, device=self.objective.device)
        penalty = getattr(self.objective, "penalty", None)
        if penalty is not None:   # the deviation statistics count the items of the update only
            penalty.item_weights = weight
        if self._split_adapter is not None:
            self._split_adapter.deferred_branches = []
        lent = 0 if self.lent is None else sum(r >= self.own_rows for r, _ in pairs)
        if not lent:
            return self.objective(pairs) * weight
        if lent != len(pairs):   # two policy calls on this rank and one on the others would misalign the collectives
            raise ValueError("share_windows: a microbatch holds own and shared items (use training.microbatch 1)")
        return self.lent([(r - self.own_rows, s) for r, s in pairs]) * weight

    @property
    def after_backward(self):
        """Hook of ``training.update.accumulated_step`` (``split_guidance``): called after the backward of the items'
        loss, runs the remaining guidance branch of those items with its own backward."""
        return None if self._split_adapter is None else self._split_adapter.run_deferred_branches


# ------------------------------------------------------------------------------------------------- shared windows

LENT_SCALARS = 6   # per item: the lender's sample, slot, step, step magnitude, anchor flag, deviation unit


def share_plan(counts):
    """Moves ``[(source, destination, n)]`` that even out the item counts of one update (``counts[rank]``): every rank
    ends with ``floor(total / world)`` items or one more. A function of the counts alone, so every rank derives the
    same plan."""
    world, total = len(counts), sum(counts)
    base, extra = divmod(total, world)
    target = [base] * world
    for r in sorted(range(world), key=lambda r: (-counts[r], r))[:extra]:
        target[r] += 1
    give = [[r, counts[r] - target[r]] for r in range(world) if counts[r] > target[r]]
    take = [[r, target[r] - counts[r]] for r in range(world) if counts[r] < target[r]]
    moves = []
    while give and take:
        n = min(give[0][1], take[0][1])
        moves.append((give[0][0], take[0][0], n))
        give[0][1] -= n
        take[0][1] -= n
        if not give[0][1]:
            give.pop(0)
        if not take[0][1]:
            take.pop(0)
    return moves


def lent_dtype(objective):
    """The dtype in which shared items travel: wide enough for the cached states, velocities and the directions."""
    dtype = torch.float32
    for tensor in (objective.cache.states, objective.cache.old_velocities, objective.row_directions):
        dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def lend_items(objective, items):
    """What another rank needs to evaluate these items, as one flat buffer: per item the cached state, the cached
    velocity, the direction, then ``LENT_SCALARS`` numbers."""
    dtype = lent_dtype(objective)
    rows, slots, steps = _indices(items, objective.cache)
    state, old = objective.cache.states[rows, slots], objective.cache.old_velocities[rows, slots]
    direction = objective.row_directions[rows]
    if not state[0].numel() == old[0].numel() == direction[0].numel():
        raise ValueError("a shared item has a state, a velocity and a direction of one shape")
    penalty = getattr(objective, "penalty", None)
    unit = torch.zeros(len(items)) if penalty is None else penalty.unit[slots.cpu()]
    scalars = torch.stack([value.to(dtype).cpu() for value in (rows, slots, steps, objective.row_magnitudes[rows],
                                                              objective.row_anchors[rows], unit)], dim=1)
    return torch.cat([state.to(dtype).cpu().flatten(1), old.to(dtype).cpu().flatten(1),
                      direction.to(dtype).cpu().flatten(1), scalars], dim=1).reshape(-1)


class _LentTable:
    """Per-item tensors behind the indexing of a cache table: ``table[rows, slots]``."""

    def __init__(self, data, slots):
        self.data, self.slots = data, slots

    def __getitem__(self, index):
        rows, slots = index
        if not torch.equal(self.slots[rows.cpu()], slots.cpu()):
            raise ValueError("a shared item is evaluated at the step it was shared with")
        return self.data[rows.cpu()]


@dataclass
class LentCache:
    """The part of ``training.rollout.Rollout`` that the objective reads, for shared items (one row per item)."""
    endpoints: torch.Tensor
    selected: tuple
    sigmas: torch.Tensor
    states: _LentTable
    old_velocities: _LentTable
    steps: torch.Tensor

    def indices(self, rows, slots):
        return self.steps[rows.cpu()]


class _LentPenalty:
    """The run's velocity penalty for shared items: the base model under the lender's prompt and the lender's
    deviation units; the weight and the statistics are the run's."""

    def __init__(self, penalty, base_predict, units):
        self.run, self.base_predict, self.units = penalty, base_predict, units

    def penalty(self, velocity, old, state, sigma, rows, slots, dt):
        run = self.run
        held = run.base_predict, run.unit
        run.base_predict, run.unit = self.base_predict, self.units
        try:
            return run.penalty(velocity, old, state, sigma, rows, rows, dt)
        finally:
            run.base_predict, run.unit = held


def receive_items(c, parts, backend, objective, flat, sources, *, round_rows, split, p, device):
    """The objective of shared items: ``flat`` (m, width) as ``lend_items`` packed them, ``sources`` the lender's rank
    per item. The lenders' prompts get their own conditioning."""
    import functools

    cache = objective.cache
    shape, e = cache.states.shape[2:], cache.states[0, 0].numel()
    m = flat.shape[0]
    states = flat[:, :e].reshape(m, *shape).to(cache.states.dtype)
    old = flat[:, e:2 * e].reshape(m, *shape).to(cache.old_velocities.dtype)
    directions = flat[:, 2 * e:3 * e].reshape(m, *shape).to(objective.row_directions.dtype)
    scalars = flat[:, 3 * e:]
    local_row, slots, steps = (scalars[:, i].round().long() for i in range(3))
    own_rows = len(cache.endpoints)
    first = sources // 2 if split else sources * p   # the lender's first prompt in the rollout's list
    prompt = (first + local_row // (own_rows // p)).tolist()
    distinct = sorted(set(prompt))
    packs = getattr(parts, "packs", None)   # a backend may keep per-prompt conditioning on the parts
    held = set(packs) if packs is not None else None
    inner = backend._predict(c, parts, [round_rows[g] for g in distinct], c.data.manifest, 1, device)
    if packs is not None:
        for text in set(packs) - held:   # the parts list the prompts that this rank rolled out
            packs.pop(text)
    prompt_of = torch.tensor([distinct.index(g) for g in prompt])

    def predict(state, times, indices):
        return inner(state, times, prompt_of[indices.cpu()])

    lent = type(objective)(LentCache(torch.zeros(m), tuple(cache.selected), cache.sigmas, _LentTable(states, slots),
                                     _LentTable(old, slots), steps),
                           predict, directions, scalars[:, 3].to(objective.row_magnitudes.dtype),
                           (scalars[:, 4] > 0.5).to(objective.row_anchors.dtype), objective.device, options=objective.options)
    penalty = getattr(objective, "penalty", None)
    if penalty is not None:
        lent.penalty = _LentPenalty(penalty, functools.partial(penalty.base_predict, predict=predict),
                                    scalars[:, 5].to(penalty.unit.dtype))
    return lent, slots


def share_windows(session, c, parts, backend, window_objective, windows, *, round_rows, split):
    """A collective: even out the items of every update over the ranks (``share_plan``). A rank above the mean sends
    the tail of its item list point to point, a rank below receives and evaluates the items with the lender's
    conditioning. Returns the windows (shared items as samples >= this rank's sample count) and the number of moved
    items per update."""
    import torch.distributed as dist

    objective, device = window_objective.objective, session.device
    rank, world = session.identity.rank, session.identity.world_size
    if getattr(objective, "data", None) is not None:
        raise ValueError("share_windows sends states, cached velocities and directions: it does not combine with the "
                         "flow-matching term")
    if backend is None or round_rows is None:
        raise ValueError("share_windows needs the backend and the rollout's prompt list")
    cache = objective.cache
    own_rows = len(cache.endpoints)
    k = own_rows if split else c.sampling.samples_per_prompt
    counts = torch.tensor([len(w) for w in windows], dtype=torch.int64, device=device)
    table = [torch.empty_like(counts) for _ in range(world)]
    dist.all_gather(table, counts)
    table = torch.stack(table).cpu()
    plans = [share_plan(table[:, w].tolist()) for w in range(len(windows))]
    width = 3 * cache.states[0, 0].numel() + LENT_SCALARS
    windows = [list(w) for w in windows]
    ops, sent, incoming = [], [], []

    def pack():
        for w, moves in enumerate(plans):
            for src, dst, n in moves:
                if src == rank:
                    given, windows[w] = windows[w][len(windows[w]) - n:], windows[w][:len(windows[w]) - n]
                    sent.append(lend_items(objective, given).to(device))
                    ops.append(dist.P2POp(dist.isend, sent[-1], dst))
                elif dst == rank:
                    buffer = torch.empty(n * width, dtype=lent_dtype(objective), device=device)
                    incoming.append((w, src, n, buffer))
                    ops.append(dist.P2POp(dist.irecv, buffer, src))

    session.local("window sharing: packing", pack)
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()
    sent.clear()

    def unpack():
        if not incoming:
            return
        flat = torch.cat([buffer.cpu().reshape(n, width) for _, _, n, buffer in incoming])
        sources = torch.tensor([src for _, src, n, _ in incoming for _ in range(n)])
        lent, slots = receive_items(c, parts, backend, objective, flat, sources, round_rows=round_rows, split=split,
                                    p=own_rows // k, device=device)
        offset = 0
        for w, _, n, _ in incoming:
            windows[w].extend((own_rows + offset + i, int(slots[offset + i])) for i in range(n))
            offset += n
        window_objective.lend(lent, own_rows)

    session.local("window sharing: shared objective", unpack)
    incoming.clear()
    return windows, [float(sum(n for _, _, n in moves)) for moves in plans]
