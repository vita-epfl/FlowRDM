"""Rank-local metric sums with a fixed schema, reduced over the ranks of a distributed run."""

import math

import torch


class Metrics:
    """(sum, count) per name. Names ending in ``/count`` report sums, the others means."""

    def __init__(self, names):
        self.names = sorted(names)
        self.values = {name: [0.0, 0.0] for name in self.names}

    def add(self, name, value, count=1.0):
        if name not in self.values:
            raise KeyError(name)
        if value is None or not math.isfinite(float(value)):
            return
        self.values[name][0] += float(value)
        self.values[name][1] += float(count)

    def tensor(self, device):
        return torch.tensor([self.values[name] for name in self.names], dtype=torch.float64, device=device)

    def finalize(self, reduced=None):
        values = reduced.tolist() if reduced is not None else [self.values[name] for name in self.names]
        out = {}
        for name, (total, count) in zip(self.names, values):
            if count > 0:
                out[name] = total if name.endswith("/count") else total / count
        return out


def reduce_metrics(metrics, device):
    """Sum a rank-consistent schema over the default process group and return ``{name: value}``.

    A collective: every rank must call it at the same point, outside rank-local error handling."""
    import torch.distributed as dist

    value = metrics.tensor(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value)
    return metrics.finalize(value.cpu())
