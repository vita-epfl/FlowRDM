"""FlowRDM in the video runner: text-to-video and video-to-video post-training of Wan2.2 and Cosmos3.

A run is a DiffusionART run of a video backend with an ``algorithm.options.flowrdm`` block (``settings.py``). As for
images, DiffusionART's regression is kept and its group direction is replaced by the matching direction of every
sample (``directions.py``, built on the ``flowrdm`` package at the repository root). The video runs fine-tune every
parameter under FSDP, and with twice as many GPUs as prompts every prompt group lives on a pair of GPUs
(``objective.py``); the update windows hold whole groups (``windows.py``). The optional parts of the recipes are the
cross-prompt term, the penalty toward the base model (``penalty.py``) and the flow-matching term on base-model samples
(``flow_matching.py``).

The video runners (``backends/hunyuan.py``, ``backends/hunyuan_fsdp.py``) call the functions below.
"""

from ...config import ConfigError
from . import flow_matching
from .objective import group_split, objective_fsdp, objective_single, updates_per_rollout
from .penalty import VelocityPenalty, load_base_model, swapped_transformer
from .representation import latent_features
from .settings import Entry, Settings, parse

__all__ = [
    "OPTION_KEYS", "Entry", "Settings", "check_layout", "create_flow_matching", "create_penalty", "enabled", "group_split",
    "load_base_model", "objective_fsdp", "objective_single", "parse", "penalized", "state_dir", "swapped_transformer",
    "updates_per_rollout", "validate",
]

# keys of algorithm.options that a FlowRDM run adds to DiffusionART's covariance, loss and restore_zero_signal
OPTION_KEYS = {"flowrdm", "updates_per_rollout", "flow_matching"}


def enabled(c):
    return c.algorithm.name == "diffusionart" and "flowrdm" in c.algorithm.options


def state_dir(c):
    """Where a run keeps the state of its FlowRDM parts across resumed jobs."""
    return f"{c.runtime.output_dir}/flowrdm"


def validate(c, backend):
    """Checks of a config with a ``flowrdm`` block against the run's geometry (called by the backend's
    ``validate_config``)."""
    import torch

    try:
        settings = parse(c.algorithm.options)
        flow_matching.parse(c.algorithm.options)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"invalid flowrdm settings: {error}") from error
    updates = c.algorithm.options.get("updates_per_rollout", 2)
    if type(updates) is not int or updates < 1:
        raise ConfigError("updates_per_rollout must be a positive integer")
    if c.training.timestep_selection != "configured":
        raise ConfigError("flowrdm trains the configured sampler steps (training.timestep_selection: configured)")
    k = c.sampling.samples_per_prompt
    if settings.train_samples_per_group > k or (settings.train_samples_per_group and k % 2):
        raise ConfigError("flowrdm.train_samples_per_group must not exceed an even samples_per_prompt")
    if settings.kernel == "linear" and settings.video_entries:
        raise ConfigError("the linear kernel is used with latent entries")
    if not settings.latent_entries:
        raise ConfigError("the representation needs a latent entry")
    pool, count = c.sampling.options.get("train_timestep_pool"), c.sampling.options.get("train_timestep_count")
    if settings.train_steps:
        if any(step >= c.sampling.steps for step in settings.train_steps):
            raise ConfigError("flowrdm.train_steps must be sampler steps")
        if isinstance(pool, list) and type(count) is int and count - len(set(pool) - set(settings.train_steps)) < 1:
            raise ConfigError("flowrdm.train_steps leaves some sample without a trained step")
    if "flow_matching" in c.algorithm.options and settings.share_windows:
        raise ConfigError("flowrdm.share_windows does not combine with flow_matching")
    probe = torch.zeros(backend._shape(c, 1))
    try:
        for entry in settings.latent_entries + (() if settings.cross_prompt is None else (settings.cross_prompt.entry,)):
            latent_features(entry, probe)
    except ValueError as error:
        raise ConfigError(f"invalid flowrdm settings: {error}") from error
    return settings


def check_layout(c, *, local_prompts, world_size, split):
    """The prompt groups of a rank must fill whole update windows."""
    updates = updates_per_rollout(c)
    if split:
        if (world_size // 2) % updates:
            raise ValueError("split groups need world / 2 prompt groups divisible by the number of updates per rollout")
    elif local_prompts % updates and not (local_prompts == 1 and world_size % updates == 0):
        raise ValueError(f"FlowRDM puts whole prompt groups into its {updates} updates per rollout: the prompts of one "
                         f"rank ({local_prompts}) must divide by {updates}, or every rank holds one prompt and the number "
                         f"of ranks ({world_size}) divides by {updates}")


def penalized(c):
    return parse(c.algorithm.options).velocity_penalty is not None


def create_penalty(c, *, rank):
    return VelocityPenalty(parse(c.algorithm.options).velocity_penalty, rank=rank, state_dir=state_dir(c),
                           loss_space=c.algorithm.options["loss"].get("loss_space", "velocity_linear_sigma"))


def create_flow_matching(c, backend, adapter, device, *, rank, world):
    """The flow-matching term of the run, built by the backend, or None."""
    settings = flow_matching.parse(c.algorithm.options)
    if settings is None:
        return None
    maker = getattr(backend, "create_flow_matching", None)
    if maker is None:
        raise ConfigError("flow_matching needs a backend that stores base-model samples (Cosmos3)")
    return maker(c, settings, adapter, device, rank=rank, world=world)
