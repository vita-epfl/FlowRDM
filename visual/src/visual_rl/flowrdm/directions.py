"""Matching directions of one rollout on one rank (a prompt group always lives on one rank).

    1. centered weights of every group from the rewards; groups with equal rewards are inactive;
    2. features of the final samples per entry of the representation (no gradient); Gaussian bandwidths are fixed at the
       first rollout of the run and stored next to its outputs;
    3. the feature-space direction of every sample per entry (MMD witness gradient or drifting field);
    4. pull-back to the latent: vector-Jacobian products through the frozen transformer for the transformer entries (one
       for all entries, or one per entry with ``normalize_entries``), the direction itself for the latent entry; each part
       at unit root mean square over the group, weighted, summed;
    5. every group rescaled to unit root mean square.

The result takes the place of DiffusionART's group direction in its regression.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from flowrdm import centered_weights, drifting_field, median_bandwidth, normalize_group_rms, witness_gradient

from .features import FluxTransformerFeatures, TransformerFeatures
from .metrics import Metrics

# Per process: the feature provider (rebuilt when the policy's transformer changes; tests inject a stub with owner None)
# and the bandwidths of each run directory.
_STATE = {"features": None, "owner": None, "bandwidth": {}}


@dataclass
class Prepared:
    directions: torch.Tensor                    # (N, C, H, W) float32 CPU; zero for samples without a direction
    anchors: torch.Tensor                       # (N,) bool: samples of an active group without a direction
    metrics: Metrics
    trained: torch.Tensor | None = None         # (N,) bool: the samples that are trained (None = all)
    step_directions: torch.Tensor | None = None  # (N, S, C, H, W): one direction per cached sampler step (adjoint)


class no_tf32:
    """TF32 off inside (restored on exit): the fp32 pull-backs are computed with full-precision matmuls."""

    def __enter__(self):
        self.saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.saved
        return False


def metric_names(settings):
    names = {"flowrdm/groups_active/count", "flowrdm/samples_directed/count", "flowrdm/seconds_features", "flowrdm/seconds_pull_back"}
    names |= {f"flowrdm/groups_directed/{key}" for key in settings.keys}
    names |= {f"flowrdm/discrepancy/{key}" for key in settings.keys}
    if settings.gradient_path == "adjoint":
        names |= {"flowrdm/seconds_adjoint", "flowrdm/adjoint_replay_error", "flowrdm/adjoint_fp32_fallbacks/count"}
    return names


def train_sample_mask(per_group, group_count, samples_per_group, *, round_index, rank):
    """Boolean mask over the samples (sample = group * K + j) with a random subset of ``per_group`` samples in every group.

    Drawn per rollout from a private generator seeded by the rollout and the rank, so the sampling and window random
    streams are untouched."""
    if type(per_group) is not int or not 1 <= per_group <= samples_per_group:
        raise ValueError(f"train_samples_per_group must be in [1, {samples_per_group}]")
    generator = torch.Generator().manual_seed(9_000_011 * int(round_index) + 7_919 * int(rank) + 13)
    mask = torch.zeros(group_count * samples_per_group, dtype=torch.bool)
    for group in range(group_count):
        order = torch.randperm(samples_per_group, generator=generator)
        mask[group * samples_per_group + order[:per_group]] = True
    return mask


def _bandwidths(settings, features, groups, group_count, state_dir, rank):
    """Gaussian bandwidth per entry, fixed at the first call of this rank: the median within-group feature distance of
    the rank's groups times the multiplier. Stored in ``state_dir`` so a resumed run keeps its kernel."""
    if settings.field != "mmd" or settings.kernel != "gaussian":
        return {key: None for key in settings.keys}
    path = Path(state_dir) / f"bandwidth-rank{int(rank):05d}.json" if state_dir else None
    cache = _STATE["bandwidth"]
    name = str(path) if path is not None else None
    if name in cache:
        return cache[name]
    if path is not None and path.exists():
        stored = json.loads(path.read_text())
        if not set(stored) >= set(settings.keys):
            raise ValueError(f"{path} lacks bandwidths for {sorted(set(settings.keys) - set(stored))}")
        cache[name] = {key: float(stored[key]) for key in settings.keys}
        return cache[name]
    cache[name] = {key: median_bandwidth(features[key], groups, group_count, multiplier=settings.bandwidth_multiplier)
                   for key in settings.keys}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(cache[name], indent=1))
        os.replace(temporary, path)
    return cache[name]


def _provider(adapter, device, settings):
    """The transformer feature provider of this policy, built once."""
    cached = _STATE["features"]
    if cached is not None and (_STATE["owner"] is None or _STATE["owner"] is adapter.transformer):
        return cached
    from ..models.flux import FluxAdapter

    kwargs = dict(pull_back_chunk=settings.pull_back_chunk, feature_chunk=settings.feature_chunk)
    if isinstance(adapter, FluxAdapter):
        provider = FluxTransformerFeatures(adapter.transformer, device, guidance=adapter.config.embedded_guidance_scale, **kwargs)
    else:
        provider = TransformerFeatures(adapter.transformer, device, **kwargs)
    _STATE["features"], _STATE["owner"] = provider, adapter.transformer
    return provider


def _conditioning(predict, count):
    cond = getattr(predict, "conditioning", None)
    if cond is None or len(cond.prompt_embeds) != count:
        raise ValueError("transformer entries need the rollout policy's prompt conditioning: one row per sample")
    return cond.prompt_embeds, cond.pooled_prompt_embeds, getattr(cond, "text_ids", None)


def prepare(settings, samples, rewards, groups, group_count, adapter, predict, device, *, state_dir=None, rank=0, trained=None):
    """Matching directions of the final samples ``(N, C, H, W)``, at unit root mean square over every group.

    ``trained`` (bool per sample or None): only these samples get a direction; weights, features, bandwidths and the
    feature-space directions still use every sample of a group. Samples of an active group that are trained without a
    direction are anchors: their target is the cached velocity itself."""
    with no_tf32():
        return _prepare(settings, samples, rewards, groups, group_count, adapter, predict, device,
                        state_dir=state_dir, rank=rank, trained=trained)


def _prepare(settings, samples, rewards, groups, group_count, adapter, predict, device, *, state_dir, rank, trained):
    metrics = Metrics(metric_names(settings))
    g = groups.reshape(-1).long().cpu()
    alpha, active = centered_weights(rewards.detach().cpu(), g, group_count, scale="mad")
    entries = {entry.key: entry for entry in settings.entries}
    transformer_entries = settings.transformer_entries
    started = time.perf_counter()
    features = {}
    provider = prompt_embeds = pooled = None
    with torch.no_grad():
        if "latent" in entries:
            features["latent"] = samples.detach().float().flatten(1).cpu()
        if transformer_entries:
            provider = _provider(adapter, device, settings)
            prompt_embeds, pooled, text_ids = _conditioning(predict, len(samples))
            if text_ids is not None:
                provider.text_ids = text_ids
            features.update(provider.features(samples, prompt_embeds, pooled, transformer_entries))
    bandwidth = _bandwidths(settings, features, g, group_count, state_dir, rank)
    feature_directions, directed = {}, {}
    n_active = int(active.sum())
    for key in settings.keys:
        if settings.field == "drifting":
            d, strength = drifting_field(features[key], alpha, g, group_count)
        else:
            d, strength = witness_gradient(features[key], alpha, g, group_count, kernel=settings.kernel, bandwidth=bandwidth[key])
        directed[key] = (strength > 0) & active
        feature_directions[key] = torch.where(directed[key][g][:, None], d, 0.0).float()
        if n_active:
            metrics.add(f"flowrdm/groups_directed/{key}", float(directed[key].sum()) / n_active)
            metrics.add(f"flowrdm/discrepancy/{key}", float(strength[active].mean()))
    features_done = time.perf_counter()
    directions = torch.zeros_like(samples, dtype=torch.float32)
    count = 0
    for group in range(group_count):
        if not bool(active[group]) or not any(bool(directed[key][group]) for key in settings.keys):
            continue
        rows = (g == group).nonzero(as_tuple=True)[0]
        if trained is not None:
            rows = rows[trained[rows]]
            if not len(rows):
                continue
        total = None
        if "latent" in entries and bool(directed["latent"][group]):
            part = feature_directions["latent"][rows].double().reshape(len(rows), *samples.shape[1:])
            rms = part.square().mean().sqrt()
            if bool(torch.isfinite(part).all()) and float(rms) > 0:
                total = (part / rms) * entries["latent"].weight
        live = [entry for entry in transformer_entries if bool(directed[entry.key][group])]
        if live and settings.normalize_entries:
            pulled = provider.pull_back_each(samples[rows], prompt_embeds[rows], pooled[rows],
                                             {entry.key: feature_directions[entry.key][rows] for entry in live}, live)
            summed, used = None, 0.0
            for entry in live:
                part = pulled[entry.key].double()
                rms = part.square().mean().sqrt()
                if not bool(torch.isfinite(part).all()) or float(rms) <= 0:
                    continue
                part = entry.weight * part / rms
                summed = part if summed is None else summed + part
                used += entry.weight
            if summed is not None:
                part = summed / used
                rms = part.square().mean().sqrt()
                if bool(torch.isfinite(part).all()) and float(rms) > 0:
                    part = (part / rms) * used
                    total = part if total is None else total + part
        elif live:
            part = provider.pull_back(samples[rows], prompt_embeds[rows], pooled[rows],
                                      {entry.key: float(entry.weight) * feature_directions[entry.key][rows] for entry in live}, live).double()
            rms = part.square().mean().sqrt()
            if bool(torch.isfinite(part).all()) and float(rms) > 0:
                part = (part / rms) * float(sum(entry.weight for entry in live))
                total = part if total is None else total + part
        if total is None:
            continue
        directions[rows] = total.float()
        count += len(rows)
    pull_back_done = time.perf_counter()
    if trained is None:
        final, _ = normalize_group_rms(directions, g, group_count, active)
    else:
        subset = trained.nonzero(as_tuple=True)[0]
        final = torch.zeros_like(directions)
        final[subset], _ = normalize_group_rms(directions[subset], g[subset], group_count, active)
    anchors = active[g] & (final.flatten(1).square().mean(1).sqrt() == 0)
    if trained is not None:
        anchors = anchors & trained
    metrics.add("flowrdm/groups_active/count", float(n_active))
    metrics.add("flowrdm/samples_directed/count", float(count))
    metrics.add("flowrdm/seconds_features", features_done - started)
    metrics.add("flowrdm/seconds_pull_back", pull_back_done - features_done)
    return Prepared(final.cpu(), anchors.cpu(), metrics, trained)
