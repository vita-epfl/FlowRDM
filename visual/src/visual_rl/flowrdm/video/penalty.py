"""The penalty on the deviation of the velocity from that of the base model, with an adaptive weight.

Every training item adds ``weight * t * mean((v_theta(x_t) - v_base(x_t))^2)`` to its loss, with ``v_base`` the frozen
base model at the cached state. After the updates of a rollout the weight is adapted to hold the deviation of the
model that sampled the rollout at ``target``:

    D = mean over the trained items of  rms(v_old - v_base) / unit[step]

where ``unit[step]`` is the root-mean-square spread of the cached velocities of the rank's samples around their mean
at that sampler step. ``D`` above ``target * factor`` multiplies the weight by ``factor``, ``D`` below
``target / factor`` divides it, within ``[weight_min, weight_max]``. The weight is stored in the run's state directory,
so a resumed run continues with it.
"""

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch


def deviation_units(cache):
    """(S,) per cached sampler step: the root mean square over this rank's samples of the deviation of the cached
    velocities from their mean over the samples."""
    flat = cache.old_velocities.detach().float().flatten(2)   # (n, S, D)
    return (flat - flat.mean(0, keepdim=True)).square().mean((0, 2)).sqrt()


@contextmanager
def swapped_transformer(adapter, module):
    """Inside, the adapter predicts with ``module`` (the frozen base model)."""
    saved = adapter.transformer
    adapter.transformer = module
    try:
        yield
    finally:
        adapter.transformer = saved


def load_base_model(c, session, wrap, loader):
    """The frozen base model of the penalty: the configured checkpoint's transformer loaded by ``loader`` as the model
    being trained is, sharded by ``wrap`` (the backend's FSDP wrapper on a holder with ``.adapter``), in eval mode."""
    adapter = session.local("base model loading", lambda: loader(c, session.device))
    model = wrap(SimpleNamespace(adapter=adapter))
    del adapter
    model.requires_grad_(False)
    model.eval()
    return model


class VelocityPenalty:
    """One per run. ``begin_round`` before the objective of a rollout, ``penalty`` inside the loss (the base forward
    is a model forward: every rank evaluates the same number of items), ``end_round`` after the updates of the
    rollout (a collective: every rank)."""

    FILE = "velocity_penalty.json"

    def __init__(self, settings, *, rank=0, state_dir=None, loss_space="velocity_linear_sigma"):
        self.s, self.rank, self.state_dir, self.loss_space = settings, int(rank), state_dir, loss_space
        self.weight = float(settings.weight)
        self.weight_min = float(settings.weight_min) if settings.weight_min > 0 else self.weight / 64.0
        self.weight_max = float(settings.weight_max) if settings.weight_max > 0 else self.weight * 64.0
        self.round = 0
        self.base_predict, self.unit, self.item_weights = None, None, None
        self.last_metrics = {}
        self.sums = torch.zeros(3, dtype=torch.float64)   # deviation, item weight, penalty (weighted by the item weights)
        self._load()

    def _path(self):
        return Path(self.state_dir) / self.FILE if self.state_dir else None

    def _load(self):
        path = self._path()
        if path is None or not path.exists():
            return
        try:
            state = json.loads(path.read_text())
            self.weight = float(state["weight"])
            self.round = int(state.get("round", 0))
            self.last_metrics = {key: float(value) for key, value in state.get("metrics", {}).items()}
        except (OSError, ValueError, KeyError, TypeError):   # another rank is writing: keep the configured weight
            pass

    def _save(self, metrics):
        path = self._path()
        if path is None or self.rank != 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
        temporary.write_text(json.dumps({"weight": self.weight, "round": self.round, "metrics": metrics}))
        os.replace(temporary, path)

    def begin_round(self, cache, base_predict):
        self.base_predict = base_predict
        self.unit = deviation_units(cache).clamp_min(1e-12)
        self.item_weights = None
        self.sums = torch.zeros(3, dtype=torch.float64)

    def time_weight(self, sigma, dt):
        if self.loss_space == "velocity_linear_sigma":
            return sigma.float()
        if self.loss_space == "velocity_abs_dsigma":
            return dt.float().abs()
        return torch.ones_like(sigma.float())

    def penalty(self, velocity, old, state, sigma, rows, slots, dt):
        """Per-item penalty on the device; records the deviation of the real items (``item_weights``, set by the
        window objective: 1 for an item of the update, 0 for padding)."""
        if self.base_predict is None or self.unit is None:
            raise RuntimeError("VelocityPenalty.begin_round must run before the objective")
        device = velocity.device
        with torch.no_grad():
            v_base = self.base_predict(state, sigma, rows.to(device)).float()
        w = self.time_weight(sigma, dt).to(device)
        value = self.weight * w * (velocity.float() - v_base).square().flatten(1).mean(1)
        with torch.no_grad():
            energy = (old.float() - v_base).flatten(1).square().mean(1)
            d = (energy.sqrt() / self.unit[slots.cpu()].to(device)).double()
            iw = (torch.ones(len(rows), dtype=torch.float64, device=device) if self.item_weights is None
                  else self.item_weights.to(device, torch.float64))
            self.sums += torch.stack([(d * iw).sum(), iw.sum(), (value.detach().double() * iw).sum()]).cpu()
        return value

    def end_round(self, device):
        """The deviation of the rollout over every rank's items, the weight of the next rollout, and the metrics that
        join the next rollout's log lines."""
        import torch.distributed as dist

        sums = self.sums.to(device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
        sums = sums.cpu()
        count = float(sums[1])
        deviation = float(sums[0]) / count if count > 0 else float("nan")
        used = self.weight
        if self.s.target > 0 and count > 0 and math.isfinite(deviation):
            if deviation > self.s.target * self.s.factor:
                self.weight = min(self.weight * self.s.factor, self.weight_max)
            elif deviation < self.s.target / self.s.factor:
                self.weight = max(self.weight / self.s.factor, self.weight_min)
        self.round += 1
        metrics = {"flowrdm/penalty_weight": used, "flowrdm/penalty_weight_next": self.weight,
                   "flowrdm/penalty_deviation": deviation,
                   "flowrdm/penalty": float(sums[2]) / count if count > 0 else float("nan"),
                   "flowrdm/penalty_items/count": count}
        self.last_metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
        self._save(self.last_metrics)
        return self.last_metrics
