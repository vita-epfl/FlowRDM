"""The representation of the video runs: poolings of the latent and hidden states of the transformer's video tokens.

Latent entries are linear maps of the final latent, so their pull-back is the exact transpose. Video-stream entries
read the hidden states after one block of the model being trained; ``block_prefix`` runs the model up to that block
only, and ``BlockTap`` keeps its output.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .settings import NOISE_SEED

# attribute names of the block lists of the supported transformers, in forward order (Wan: blocks; Cosmos3: layers)
BLOCK_LISTS = ("transformer_blocks", "single_transformer_blocks", "blocks", "layers")


def _pool(maps, entry, name):
    """(n, C, T, h, w) -> (n, C * segments * grid * grid): average pooling to grid x grid per frame, then the mean of
    every time segment (``torch.tensor_split`` of the frames)."""
    n, c, t, h, w = maps.shape
    if entry.grid > min(h, w):
        raise ValueError(f"{name}: a {entry.grid} x {entry.grid} grid exceeds the {h} x {w} map")
    if entry.segments > t:
        raise ValueError(f"{name}: {entry.segments} time segments exceed the {t} frames")
    pooled = F.adaptive_avg_pool2d(maps.reshape(n, c * t, h, w), entry.grid).reshape(n, c, t, entry.grid, entry.grid)
    return torch.stack([part.mean(2) for part in torch.tensor_split(pooled, entry.segments, dim=2)], 2).flatten(1)


def latent_features(entry, latents):
    """Features of a latent entry: latents (n, C, T, h, w) -> (n, D) in the input dtype."""
    if entry.stream != "latent" or latents.ndim != 5:
        raise ValueError("latent entries read (n, C, T, h, w) latents")
    return _pool(latents, entry, entry.key) if entry.pooled else latents.flatten(1)


def latent_pull_back(entry, directions, shape):
    """The transpose of ``latent_features``: feature-space directions (m, D) -> (m, *shape) on the latent."""
    directions = directions.reshape(len(directions), -1)
    leaf = torch.zeros((len(directions), *shape), dtype=directions.dtype, device=directions.device, requires_grad=True)
    with torch.enable_grad():
        (grad,) = torch.autograd.grad((latent_features(entry, leaf) * directions).sum(), leaf)
    return grad


def token_grid(latent_shape, patch_size=2, patch_size_t=1):
    """(T', H', W') of the video tokens for a (C, T, H, W) latent. ``patch_size`` is an integer or a (t, h, w) or
    (h, w) sequence; a latent that does not divide by the patch is padded up (Cosmos3)."""
    _, t, h, w = latent_shape
    if isinstance(patch_size, (list, tuple)):
        if len(patch_size) == 3:
            patch_size_t, patch_h, patch_w = patch_size
        elif len(patch_size) == 2:
            patch_h, patch_w = patch_size
        else:
            raise ValueError(f"patch_size must be an integer or a (t, h, w) or (h, w) sequence, got {patch_size!r}")
    else:
        patch_h = patch_w = patch_size
    return -(-t // int(patch_size_t)), -(-h // int(patch_h)), -(-w // int(patch_w))


def token_features(entry, hidden, grid):
    """Features of a video-stream entry: hidden states (n, tokens, width) in the order (T', H', W') -> (n, D)."""
    n, tokens, width = hidden.shape
    t, h, w = grid
    if entry.stream != "video" or tokens != t * h * w:
        raise ValueError(f"{entry.key}: {tokens} tokens do not form the {t} x {h} x {w} token grid")
    if not entry.pooled:
        return hidden.reshape(n, -1)
    return _pool(hidden.reshape(n, t, h, w, width).permute(0, 4, 1, 2, 3), entry, entry.key)


def token_pull_back(entry, directions, grid, width):
    """The transpose of ``token_features``: feature-space directions (m, D) -> (m, tokens, width) on the hidden states."""
    directions = directions.reshape(len(directions), -1)
    tokens = int(grid[0] * grid[1] * grid[2])
    leaf = torch.zeros((len(directions), tokens, width), dtype=directions.dtype, device=directions.device, requires_grad=True)
    with torch.enable_grad():
        (grad,) = torch.autograd.grad((token_features(entry, leaf, grid) * directions).sum(), leaf)
    return grad


def transformer_blocks(model):
    """The blocks of the transformer in forward order. Under FSDP each element is the unit that wraps the block."""
    blocks = []
    for name in BLOCK_LISTS:
        modules = getattr(model, name, None)
        if modules is not None:
            blocks.extend(list(modules))
    if not blocks:
        raise ValueError(f"video-stream entries need a transformer with one of the block lists {BLOCK_LISTS}")
    return blocks


def block_module(model, block):
    """The module of block ``block`` (counted from 1)."""
    blocks = transformer_blocks(model)
    if not 1 <= int(block) <= len(blocks):
        raise ValueError(f"block {block} is out of range: the transformer has {len(blocks)} blocks")
    return blocks[int(block) - 1]


@contextmanager
def block_prefix(model, block):
    """Inside, the transformer runs its first ``block`` blocks only: the hidden states after that block are those of
    the full forward, the later blocks run neither forward nor backward, and the output still depends on the input, so
    the hooks of an FSDP root fire. Every rank truncates identically. The block lists are restored on exit."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    inner = model.module if isinstance(model, FSDP) else model
    names = [name for name in BLOCK_LISTS if isinstance(getattr(inner, name, None), torch.nn.ModuleList)]
    if not names:
        raise ValueError(f"video-stream entries need a transformer with one of the block lists {BLOCK_LISTS}")
    saved = {name: getattr(inner, name) for name in names}
    total = sum(len(saved[name]) for name in names)
    if not 1 <= int(block) <= total:
        raise ValueError(f"block {block} is out of range: the transformer has {total} blocks")
    remaining = int(block)
    try:
        for name in names:
            keep = min(len(saved[name]), remaining)
            remaining -= keep
            setattr(inner, name, torch.nn.ModuleList(list(saved[name])[:keep]))
        yield
    finally:
        for name in names:
            setattr(inner, name, saved[name])


class BlockTap:
    """Forward hook that keeps the video hidden states of a block (the first tensor of its output). With ``select``
    (an adapter that runs one sample per transformer call and returns several streams, as Cosmos3) the hook keeps
    ``select(output)`` and stacks the samples of one call; set ``hidden = None`` before a call."""

    def __init__(self, module, select=None):
        self.hidden = None
        self.select = select
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.select is None:
            self.hidden = output[0] if isinstance(output, (tuple, list)) else output
            return
        h = self.select(output)
        if h.ndim == 2:
            h = h[None]
        self.hidden = h if self.hidden is None else torch.cat([self.hidden, h])

    def close(self):
        self.handle.remove()


def feature_noise(index, shape):
    """The noise sample of the ``index``-th noise level of the video-stream entries: one CPU draw shared by every
    sample, rank and rollout."""
    generator = torch.Generator().manual_seed(1_000_003 * NOISE_SEED + 7_919 * int(index) + 17)
    return torch.randn(tuple(shape), generator=generator)


# ---------------------------------------------------------------------------------------- filters of a latent direction

# spatial-frequency bands of a latent frame in cycles per latent pixel: band 0 is the frame mean, band k covers
# (edge k-1, edge k], the last band everything above 1/4
BAND_EDGES = (1 / 32, 1 / 16, 1 / 8, 1 / 4)
BANDS = len(BAND_EDGES) + 2
BAND_MAX_GAIN = 8.0


def smooth(x, passes):
    """``passes`` applications of the separable [1, 2, 1] / 4 filter along the two spatial axes of (n, C, T, h, w),
    with reflected edges. Constants are kept."""
    if int(passes) <= 0 or x.ndim != 5 or x.shape[-1] < 2 or x.shape[-2] < 2:
        return x
    for _ in range(int(passes)):
        up = torch.cat([x[:, :, :, 1:2], x[:, :, :, :-1]], 3)
        down = torch.cat([x[:, :, :, 1:], x[:, :, :, -2:-1]], 3)
        x = 0.5 * x + 0.25 * (up + down)
        left = torch.cat([x[..., 1:2], x[..., :-1]], 4)
        right = torch.cat([x[..., 1:], x[..., -2:-1]], 4)
        x = 0.5 * x + 0.25 * (left + right)
    return x


def remove_frame_mean(x):
    """(n, C, T, h, w) without the mean of every channel of every latent frame."""
    return x - x.mean((3, 4), keepdim=True) if x.ndim == 5 else x


def _band_index(h, w):
    fy = torch.fft.fftfreq(h, dtype=torch.float64).abs().reshape(h, 1)
    fx = torch.fft.fftfreq(w, dtype=torch.float64).abs().reshape(1, w)
    index = torch.bucketize((fy.square() + fx.square()).sqrt(), torch.tensor(BAND_EDGES, dtype=torch.float64)) + 1
    index[0, 0] = 0
    return index


def band_spectrum(x):
    """(n, C, T, h, w) -> the orthonormal FFT over the two spatial axes, the (h, w) band index, and the (n, BANDS)
    float64 energy of every sample per band."""
    spec = torch.fft.fft2(x.double(), norm="ortho")
    index = _band_index(*x.shape[-2:])
    power = spec.real.square().add_(spec.imag.square()).sum((1, 2)).flatten(1)
    energy = torch.zeros(len(x), BANDS, dtype=torch.float64).index_add_(1, index.flatten(), power)
    return spec, index, energy


def match_spectrum(x, reference, max_gain=BAND_MAX_GAIN):
    """Every sample of ``x`` (n, C, T, h, w) with each spatial-frequency band rescaled to the share of the energy that
    the band holds in the same sample of ``reference``: one gain per sample and band, clipped to
    [1 / max_gain, max_gain], then the sample is brought back to its own energy. Phases are unchanged. Samples where
    ``x`` or ``reference`` is zero are returned as they are."""
    if x.ndim != 5:
        return x
    spec, index, ex = band_spectrum(x)
    er = band_spectrum(reference)[2]
    tx, tr = ex.sum(1, keepdim=True), er.sum(1, keepdim=True)
    on = ((tx > 0) & (tr > 0)).reshape(-1)
    if not bool(on.any()):
        return x
    ratio = (er / tr.clamp_min(1e-300)) / (ex / tx.clamp_min(1e-300)).clamp_min(1e-300)
    gain = torch.where(ex > 0, ratio.sqrt().clamp(1.0 / max_gain, max_gain), torch.ones_like(ex))
    out = torch.fft.ifft2(spec * gain[:, index].reshape(len(x), 1, 1, *index.shape), norm="ortho").real
    scale = (tx.reshape(-1) / out.square().flatten(1).sum(1).clamp_min(1e-300)).sqrt()
    out = out * scale.reshape(-1, 1, 1, 1, 1)
    return torch.where(on.reshape(-1, 1, 1, 1, 1), out, x.double()).to(x.dtype)
