"""The ``algorithm.options.flowrdm`` block: parsing and validation.

    algorithm:
      name: diffusionart            # FlowRDM trains with DiffusionART's regression; the block below replaces its direction
      options:
        flowrdm:
          representation:           # the entries of the fixed representation phi
            - {stream: text, block: 6, noise_level: 0.65, tokens: clip, layer_norm: true}
            - {stream: image, block: 10, noise_level: 0.65, grid: 16}
            - {stream: latent, weight: 1.0}
          normalize_entries: false  # true: one pull-back per transformer entry, each scaled before the weighted mean
          kernel: gaussian          # gaussian | linear
          bandwidth_multiplier: 0.5 # Gaussian bandwidth = this times the median within-group feature distance of the first rollout
          field: mmd                # mmd (witness gradient) | drifting
          gradient_path: states     # states | adjoint | forward_process
          sampler_noise: 0.7        # noise level of the stochastic training sampler; omit for the deterministic sampler
          train_steps: [0, 1, 2, 3, 4, 5]   # sampler steps whose cached states are trained; omit for all cached steps
          train_samples_per_group: 12       # samples of each group that get a direction and are trained; omit for all
          group_selection: true     # sample the prompts of unequal-reward groups again in the next rollout
          mean_token_kl: true       # FLUX: KL term on the mean token of the denoised estimate
          feature_chunk: 8          # samples per feature forward of the frozen transformer (memory)
          pull_back_chunk: 2        # samples per forward + vector-Jacobian product (memory)
          adjoint_chunk: 0          # samples per adjoint block; 0 = the sampling microbatch
          adjoint_precision: autocast   # autocast | tf32 | fp32, precision of the adjoint's vector-Jacobian products

Entries of the representation:

* ``stream: text`` / ``stream: image``: hidden states of the frozen base transformer after block ``block`` (0-based), read
  on the final sample re-noised to ``noise_level``. Text stream: the prompt tokens (``tokens: all | clip | t5``; SD3 puts 77
  CLIP tokens before the T5 tokens), flattened or averaged over tokens (``reduce: flatten | mean``). Image stream: the token
  map, average-pooled to ``grid`` x ``grid`` (omit ``grid`` for all tokens). ``layer_norm: true`` applies a parameter-free
  LayerNorm over the channels of every token.
* ``stream: latent``: the flattened final latent.

Each entry has a ``weight`` (default 1). By default the weighted feature-space directions of the transformer entries are
pulled back together with one vector-Jacobian product, and the result is scaled to unit root mean square over the group
and multiplied by the sum of the weights (the SD3.5-Medium recipes). With ``normalize_entries: true`` every transformer
entry is pulled back on its own and scaled to unit root mean square over the group before the weighted mean, which is
then scaled in the same way (the FLUX.1-dev recipes). The latent entry is scaled to unit root mean square and multiplied
by its weight. Three transformer entries of weight 1 and a latent entry of weight 1 therefore give the latent a tenth of
the direction's energy.
"""

from dataclasses import dataclass

from flowrdm import KERNELS

STREAMS = ("text", "image", "latent")
FIELDS = ("mmd", "drifting")
GRADIENT_PATHS = ("states", "adjoint", "forward_process")
ADJOINT_PRECISIONS = ("autocast", "tf32", "fp32")
CLIP_TOKENS = 77  # SD3 prompt embeddings: 77 CLIP tokens followed by the T5 tokens
KEYS = {"representation", "normalize_entries", "kernel", "bandwidth_multiplier", "field", "gradient_path", "sampler_noise", "train_steps",
        "train_samples_per_group", "group_selection", "mean_token_kl", "feature_chunk", "pull_back_chunk", "adjoint_chunk",
        "adjoint_precision"}


@dataclass(frozen=True)
class Entry:
    stream: str
    weight: float = 1.0
    block: int = 0
    noise_level: float = 0.0
    layer_norm: bool = False
    tokens: str = "all"      # text stream: all | clip | t5
    reduce: str = "flatten"  # text stream: flatten | mean
    grid: int = 0            # image stream: side of the pooled token map; 0 = all tokens

    @property
    def transformer(self):
        return self.stream != "latent"

    @property
    def key(self):
        """Unique name of the entry: bandwidth files and metric names use it."""
        if not self.transformer:
            return "latent"
        name = f"{self.stream}{self.block}@{int(round(self.noise_level * 100)):02d}" + ("n" if self.layer_norm else "")
        if self.stream == "text":
            return name + (f"_{self.tokens}" if self.tokens != "all" else "") + ("_mean" if self.reduce == "mean" else "")
        return name + (f"_g{self.grid}" if self.grid else "")


def _entry(raw):
    if not isinstance(raw, dict) or raw.get("stream") not in STREAMS:
        raise ValueError(f"every representation entry is a mapping with stream in {STREAMS}")
    stream = raw["stream"]
    allowed = {"stream", "weight"} if stream == "latent" else {"stream", "weight", "block", "noise_level", "layer_norm"} | (
        {"tokens", "reduce"} if stream == "text" else {"grid"})
    if set(raw) - allowed:
        raise ValueError(f"a {stream} entry takes the keys {sorted(allowed)}; got {sorted(set(raw) - allowed)}")
    weight = raw.get("weight", 1.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not weight > 0:
        raise ValueError("entry weight must be positive")
    if stream == "latent":
        return Entry("latent", float(weight))
    block, level = raw.get("block"), raw.get("noise_level")
    if type(block) is not int or block < 0:
        raise ValueError("a transformer entry needs block, a nonnegative integer")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 <= level < 1 or abs(level * 100 - round(level * 100)) > 1e-9:
        raise ValueError("a transformer entry needs noise_level in [0, 1) with two decimals")
    if type(raw.get("layer_norm", False)) is not bool:
        raise ValueError("layer_norm must be boolean")
    tokens, reduce, grid = raw.get("tokens", "all"), raw.get("reduce", "flatten"), raw.get("grid", 0)
    if tokens not in ("all", "clip", "t5") or reduce not in ("flatten", "mean"):
        raise ValueError("text entries take tokens all | clip | t5 and reduce flatten | mean")
    if type(grid) is not int or grid < 0:
        raise ValueError("grid must be a nonnegative integer (0 = all tokens)")
    return Entry(stream, float(weight), block, round(float(level), 2), raw.get("layer_norm", False), tokens, reduce, grid)


@dataclass(frozen=True)
class Settings:
    entries: tuple
    normalize_entries: bool = False
    kernel: str = "gaussian"
    bandwidth_multiplier: float = 1.0
    field: str = "mmd"
    gradient_path: str = "states"
    sampler_noise: float = 0.0
    train_steps: tuple = ()
    train_samples_per_group: int = 0
    group_selection: bool = False
    mean_token_kl: bool = False
    feature_chunk: int = 8        # samples per no-grad feature forward of the frozen transformer
    pull_back_chunk: int = 2      # samples per forward + vector-Jacobian product through the frozen transformer
    adjoint_chunk: int = 0        # samples per adjoint block; 0 = the sampling microbatch
    adjoint_precision: str = "autocast"

    @property
    def keys(self):
        return tuple(entry.key for entry in self.entries)

    @property
    def transformer_entries(self):
        return tuple(entry for entry in self.entries if entry.transformer)


def parse(options):
    """``Settings`` of ``algorithm.options``, or None when the run has no ``flowrdm`` block."""
    raw = options.get("flowrdm")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("flowrdm must be a mapping")
    if set(raw) - KEYS:
        raise ValueError(f"unknown flowrdm keys {sorted(set(raw) - KEYS)}; allowed={sorted(KEYS)}")
    if not {"representation", "kernel"} <= set(raw):
        raise ValueError("flowrdm needs representation and kernel")
    if not isinstance(raw["representation"], (list, tuple)) or not raw["representation"]:
        raise ValueError("representation must be a nonempty list of entries")
    entries = tuple(_entry(item) for item in raw["representation"])
    if len({entry.key for entry in entries}) != len(entries):
        raise ValueError("representation entries must be distinct")
    values = {key: raw[key] for key in KEYS - {"representation"} if key in raw}
    if "train_steps" in values:
        steps = values["train_steps"]
        if not isinstance(steps, (list, tuple)) or not steps or len(set(steps)) != len(steps) or any(type(i) is not int or i < 0 for i in steps):
            raise ValueError("train_steps must be a nonempty list of distinct sampler steps")
        values["train_steps"] = tuple(steps)
    settings = Settings(entries, **values)
    if settings.kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    if settings.field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}")
    if settings.field == "mmd" and settings.kernel == "gaussian" and "bandwidth_multiplier" not in raw:
        raise ValueError("the Gaussian kernel needs bandwidth_multiplier")
    multiplier = settings.bandwidth_multiplier
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or not multiplier > 0:
        raise ValueError("bandwidth_multiplier must be positive")
    if settings.gradient_path not in GRADIENT_PATHS:
        raise ValueError(f"gradient_path must be one of {GRADIENT_PATHS}")
    noise = settings.sampler_noise
    if isinstance(noise, bool) or not isinstance(noise, (int, float)) or not 0 <= noise <= 1:
        raise ValueError("sampler_noise must be a noise level in [0, 1] (0 = deterministic sampler)")
    for name in ("train_samples_per_group", "adjoint_chunk"):
        if type(getattr(settings, name)) is not int or getattr(settings, name) < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name in ("feature_chunk", "pull_back_chunk"):
        if type(getattr(settings, name)) is not int or getattr(settings, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("normalize_entries", "group_selection", "mean_token_kl"):
        if type(getattr(settings, name)) is not bool:
            raise ValueError(f"{name} must be boolean")
    if settings.adjoint_precision not in ADJOINT_PRECISIONS:
        raise ValueError(f"adjoint_precision must be one of {ADJOINT_PRECISIONS}")
    return settings
