"""The ``algorithm.options.flowrdm`` block of the video backends (Wan2.2, Cosmos3): parsing and validation.

    algorithm:
      name: diffusionart            # FlowRDM trains with DiffusionART's regression; the block below replaces its direction
      options:
        updates_per_rollout: 4      # optimizer steps per rollout (default 2); each takes whole prompt groups
        flowrdm:
          representation:           # the entries of the fixed representation phi
            - {stream: latent, weight: 0.3333}
            - {stream: latent, grid: 6, segments: 4, weight: 0.3333}
            - {stream: latent, grid: 6, segments: 1, weight: 0.3334}
            - {stream: video, block: 15, noise_level: 0.5, weight: 0.25}
            - {stream: video, block: 15, noise_level: 0.5, grid: 3, segments: 4, weight: 0.25}
          kernel: gaussian          # gaussian | linear
          bandwidth_multiplier: 0.5 # Gaussian bandwidth = this times the median within-group feature distance of the rollout
          witness_regularization: 3.0   # lambda of the regularized witness weights (K / K + lambda I)^-1 alpha; omit for alpha
          train_steps: [0, 1, 2]    # sampler steps whose cached states are trained; omit for every drawn step
          train_samples_per_group: 8    # samples of each group that get a direction and are trained; omit for all
          share_windows: true       # the ranks of an update share its items evenly (same update, less padding)
          video_stream:             # how the direction of the video-stream entries reaches the latent
            precision: bf16         # bf16 | tf32: numerics of the vector-Jacobian products
            smooth: 4               # passes of the [1, 2, 1] / 4 filter along the two spatial axes of the direction
            match_spectrum: true    # spatial band energies of the direction set to those of the group direction
            remove_frame_mean: true # subtract the mean of every latent frame and channel from the direction
            feature_chunk: 2        # samples per feature forward
          cross_prompt: {weight: 0.5, grid: 6, segments: 4}   # away from the samples of the other prompts
          velocity_penalty: {target: 0.12, weight: 1.0, weight_min: 0.05, weight_max: 64.0, factor: 1.5}
          split_guidance: true      # one graded forward per backward for a guided velocity (memory; Cosmos3-Super)
        flow_matching: {weight: 0.01, every: 2, path: /path/to/samples}   # flow-matching term on base-model samples

Entries of the representation:

* ``stream: latent``: the final latent. Without ``grid`` it is flattened; with ``grid`` and ``segments`` every latent
  frame is average-pooled to ``grid`` x ``grid`` and the frames are averaged within ``segments`` equal time segments
  (``segments: 1`` is the temporal mean).
* ``stream: video``: hidden states of the video tokens after transformer block ``block`` of the model being trained,
  read on the final sample re-noised to ``noise_level`` with a noise sample that is the same for every sample and
  rollout. ``block`` counts from 1 as in the paper (block 15 of the 30 blocks of Wan2.2). Without ``grid`` all tokens
  are flattened; with ``grid`` and ``segments`` the token map is pooled like a latent.

The entries form two families, latent and video. Inside a family every entry gives a direction on the latent (the
exact transpose of the pooling for latent entries, a vector-Jacobian product through the transformer for video
entries), is scaled to unit root mean square over the trained samples of the group and enters with its ``weight``.
Each family is scaled to unit root mean square over the group, and the two are averaged with the summed weights of
their entries. A group of the linear kernel on the latent alone gets DiffusionART's group direction.
"""

from dataclasses import dataclass, field

from flowrdm import KERNELS

STREAMS = ("latent", "video")
PRECISIONS = ("bf16", "tf32")
KEYS = {"representation", "kernel", "bandwidth_multiplier", "witness_regularization", "train_steps", "train_samples_per_group",
        "share_windows", "video_stream", "cross_prompt", "velocity_penalty", "split_guidance"}
NOISE_SEED = 20261107  # seed of the noise samples of the video-stream entries, one fixed draw per noise level


def _number(value, name, *, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} number")
    return float(value)


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Entry:
    stream: str
    weight: float = 1.0
    grid: int = 0            # side of the pooled map; 0 = no pooling
    segments: int = 0        # time segments of the pooled map
    block: int = 0           # video stream: the transformer block, counted from 1
    noise_level: float = 0.0

    @property
    def pooled(self):
        return self.grid > 0

    @property
    def key(self):
        """Unique name of the entry in metric names."""
        pooling = f"_g{self.grid}s{self.segments}" if self.pooled else ""
        if self.stream == "latent":
            return "latent" + pooling
        return f"video{self.block}@{int(round(self.noise_level * 100)):02d}" + pooling


def _entry(raw):
    if not isinstance(raw, dict) or raw.get("stream") not in STREAMS:
        raise ValueError(f"every representation entry is a mapping with stream in {STREAMS}")
    stream = raw["stream"]
    allowed = {"stream", "weight", "grid", "segments"} | ({"block", "noise_level"} if stream == "video" else set())
    if set(raw) - allowed:
        raise ValueError(f"a {stream} entry takes the keys {sorted(allowed)}; got {sorted(set(raw) - allowed)}")
    weight = _number(raw.get("weight", 1.0), "entry weight")
    if ("grid" in raw) != ("segments" in raw):
        raise ValueError("a pooled entry needs both grid and segments")
    grid = _integer(raw["grid"], "grid", 1) if "grid" in raw else 0
    segments = _integer(raw["segments"], "segments", 1) if "segments" in raw else 0
    if stream == "latent":
        return Entry("latent", weight, grid, segments)
    block = _integer(raw.get("block"), "block", 1)
    level = raw.get("noise_level")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 <= level < 1 or abs(level * 100 - round(level * 100)) > 1e-9:
        raise ValueError("a video entry needs noise_level in [0, 1) with two decimals")
    return Entry("video", weight, grid, segments, block, round(float(level), 2))


@dataclass(frozen=True)
class VideoStream:
    precision: str = "tf32"
    smooth: int = 0
    match_spectrum: bool = False
    remove_frame_mean: bool = False
    feature_chunk: int = 2


@dataclass(frozen=True)
class CrossPrompt:
    weight: float
    grid: int
    segments: int

    @property
    def entry(self):
        return Entry("latent", 1.0, self.grid, self.segments)


@dataclass(frozen=True)
class VelocityPenalty:
    weight: float            # the weight of the first rollout
    target: float = 0.0      # deviation that the weight is adapted to hold; 0 = a fixed weight
    weight_min: float = 0.0  # bounds of the adapted weight; 0 = weight / 64 and weight * 64
    weight_max: float = 0.0
    factor: float = 1.5      # the weight is multiplied or divided by this when the deviation leaves [target / factor, target * factor]


@dataclass(frozen=True)
class Settings:
    entries: tuple
    kernel: str = "gaussian"
    bandwidth_multiplier: float = 1.0
    witness_regularization: float = 0.0
    train_steps: tuple = ()
    train_samples_per_group: int = 0
    share_windows: bool = False
    video_stream: VideoStream = field(default_factory=VideoStream)
    cross_prompt: CrossPrompt | None = None
    velocity_penalty: VelocityPenalty | None = None
    split_guidance: bool = False

    @property
    def keys(self):
        return tuple(entry.key for entry in self.entries)

    @property
    def latent_entries(self):
        return tuple(entry for entry in self.entries if entry.stream == "latent")

    @property
    def video_entries(self):
        return tuple(entry for entry in self.entries if entry.stream == "video")

    def weight(self, entry):
        return float(entry.weight)


def _block(raw, name, cls, required=()):
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping")
    names = set(cls.__dataclass_fields__)
    if set(raw) - names or not set(required) <= set(raw):
        raise ValueError(f"{name} takes the keys {sorted(names)} and needs {sorted(required)}")
    return cls(**raw)


def parse(options):
    """``Settings`` of ``algorithm.options``, or None when the run has no ``flowrdm`` block."""
    raw = options.get("flowrdm") if isinstance(options, dict) else None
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
    kernel = raw["kernel"]
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    values = {"kernel": kernel}
    if kernel == "gaussian":
        if "bandwidth_multiplier" not in raw:
            raise ValueError("the Gaussian kernel needs bandwidth_multiplier")
        values["bandwidth_multiplier"] = _number(raw["bandwidth_multiplier"], "bandwidth_multiplier")
        values["witness_regularization"] = _number(raw.get("witness_regularization", 0.0), "witness_regularization", positive=False)
    elif {"bandwidth_multiplier", "witness_regularization"} & set(raw):
        raise ValueError("bandwidth_multiplier and witness_regularization belong to the Gaussian kernel")
    if "train_steps" in raw:
        steps = raw["train_steps"]
        if not isinstance(steps, (list, tuple)) or not steps or list(steps) != sorted(set(steps)) or any(type(i) is not int or i < 0 for i in steps):
            raise ValueError("train_steps must be a nonempty sorted list of distinct sampler steps")
        values["train_steps"] = tuple(steps)
    if "train_samples_per_group" in raw:
        count = _integer(raw["train_samples_per_group"], "train_samples_per_group", 2)
        if count % 2:
            raise ValueError("train_samples_per_group must be even: half of them are drawn in each half of a group")
        values["train_samples_per_group"] = count
    for name in ("share_windows", "split_guidance"):
        if type(raw.get(name, False)) is not bool:
            raise ValueError(f"{name} must be boolean")
        values[name] = raw.get(name, False)
    if "video_stream" in raw:
        stream = _block(raw["video_stream"], "video_stream", VideoStream)
        if stream.precision not in PRECISIONS:
            raise ValueError(f"video_stream.precision must be one of {PRECISIONS}")
        _integer(stream.smooth, "video_stream.smooth", 0)
        _integer(stream.feature_chunk, "video_stream.feature_chunk", 1)
        if type(stream.match_spectrum) is not bool or type(stream.remove_frame_mean) is not bool:
            raise ValueError("video_stream.match_spectrum and remove_frame_mean must be boolean")
        if not any(entry.stream == "video" for entry in entries):
            raise ValueError("video_stream configures video-stream entries: the representation has none")
        values["video_stream"] = stream
    if "cross_prompt" in raw:
        cross = _block(raw["cross_prompt"], "cross_prompt", CrossPrompt, required=("weight", "grid", "segments"))
        _number(cross.weight, "cross_prompt.weight")
        _integer(cross.grid, "cross_prompt.grid", 1)
        _integer(cross.segments, "cross_prompt.segments", 1)
        values["cross_prompt"] = cross
    if "velocity_penalty" in raw:
        penalty = _block(raw["velocity_penalty"], "velocity_penalty", VelocityPenalty, required=("weight",))
        _number(penalty.weight, "velocity_penalty.weight")
        for name in ("target", "weight_min", "weight_max"):
            _number(getattr(penalty, name), f"velocity_penalty.{name}", positive=False)
        if not _number(penalty.factor, "velocity_penalty.factor") > 1:
            raise ValueError("velocity_penalty.factor must exceed 1")
        low = penalty.weight_min or penalty.weight / 64.0
        high = penalty.weight_max or penalty.weight * 64.0
        if not low <= penalty.weight <= high:
            raise ValueError("velocity_penalty.weight must lie in [weight_min, weight_max]")
        values["velocity_penalty"] = penalty
    return Settings(entries, **values)
