"""The generator's own features: hidden states of the frozen base transformer on the re-noised final sample.

For an entry at noise level ``s`` the input is ``x_s = (1 - s) x + s eps`` with one fixed Gaussian draw ``eps`` per noise
level, shared by every sample, so feature differences between samples come from ``x`` only. The transformer runs with the
prompt's own conditioning and the BASE weights: the LoRA adapter is disabled, so the representation does not move with
the policy. Features of all samples run without gradient; the pull-back ``J^T d`` is one fp32 vector-Jacobian product
through the blocks up to the deepest block an entry needs, straight to the clean latent.
"""

import math
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

from .settings import CLIP_TOKENS

EPS_SEED = 20261105


def entry_feature(store, entry):
    """``(B, D)`` float32 feature of a transformer entry from the hooked block outputs (differentiable)."""
    tokens = store[(entry.stream, entry.block)].float()
    h = F.layer_norm(tokens, (tokens.shape[-1],)) if entry.layer_norm else tokens
    if entry.stream == "text":
        if entry.tokens == "clip":
            h = h[:, :CLIP_TOKENS]
        elif entry.tokens == "t5":
            h = h[:, CLIP_TOKENS:]
        return h.mean(1) if entry.reduce == "mean" else h.flatten(1)
    b, n, c = h.shape
    side = int(round(math.sqrt(n)))
    token_map = h.transpose(1, 2).reshape(b, c, side, side)
    if not entry.grid:
        return token_map.flatten(1)
    return F.adaptive_avg_pool2d(token_map, min(entry.grid, side)).flatten(1)


class _Stop(Exception):
    """Raised by the hook of the deepest needed block: the rest of the network is never run."""


class TransformerFeatures:
    """Features and pull-backs of the frozen base transformer behind a LoRA-wrapped (and DDP-wrapped) SD3 transformer."""

    def __init__(self, transformer, device, *, pull_back_chunk=2, feature_chunk=8, autocast=True, require_adapter=True):
        t = transformer
        if isinstance(t, torch.nn.parallel.DistributedDataParallel):
            t = t.module  # these forwards must not pass through the DDP wrapper
        self.peft = t if hasattr(t, "disable_adapter") and hasattr(t, "get_base_model") else None
        if self.peft is None and require_adapter:
            raise ValueError("transformer features use the frozen base weights: they need LoRA fine-tuning (an adapter to disable)")
        self.base = self.peft.get_base_model() if self.peft is not None else t
        self.device, self.chunk, self.feature_chunk, self.autocast = device, int(pull_back_chunk), int(feature_chunk), bool(autocast)
        self._eps_cache = {}
        self._store, self._stop = {}, None

    def _hook(self, block):
        def hook(module, inputs, output):
            text, image = output
            self._store[("image", block)] = image
            if text is not None:  # the last SD3 block returns no text stream
                self._store[("text", block)] = text
            if block == self._stop:
                raise _Stop()
        return hook

    def check(self, entries):
        blocks = len(self.base.transformer_blocks)
        for entry in entries:
            if entry.block >= blocks:
                raise ValueError(f"entry {entry.key} needs block {entry.block} but the transformer has {blocks} blocks")

    @contextmanager
    def session(self, entries):
        """Adapter off, gradient checkpointing off, hooks on the blocks the entries need; everything restored on exit."""
        self.check(entries)
        flag = getattr(self.base, "gradient_checkpointing", None)
        handles = []
        try:
            if flag:
                self.base.gradient_checkpointing = False  # hooks must see graph-connected block outputs
            for block in sorted({entry.block for entry in entries}):
                handles.append(self.base.transformer_blocks[block].register_forward_hook(self._hook(block)))
            with (self.peft.disable_adapter() if self.peft is not None else nullcontext()):
                yield self
        finally:
            for handle in handles:
                handle.remove()
            if flag is not None:
                self.base.gradient_checkpointing = flag
            self._store.clear()
            self._stop = None

    def _eps(self, level, shape):
        key = (round(level * 100), tuple(shape), str(self.device))
        if key not in self._eps_cache:
            generator = torch.Generator(device=self.device).manual_seed(EPS_SEED + int(round(level * 100)))
            self._eps_cache[key] = torch.randn(1, *shape, generator=generator, device=self.device, dtype=torch.float32)
        return self._eps_cache[key]

    def _run(self, noised, level, prompt_embeds, pooled, stop_block):
        """Forward up to block ``stop_block``; the hooked outputs are in ``self._store``."""
        timestep = torch.full((noised.shape[0],), float(level) * 1000.0, device=noised.device, dtype=torch.float32)
        self._store.clear()
        self._stop = stop_block
        try:
            self.base(hidden_states=noised, timestep=timestep, encoder_hidden_states=prompt_embeds, pooled_projections=pooled,
                      return_dict=False)
        except _Stop:
            pass
        return self._store

    @staticmethod
    def _by_level(entries):
        levels = {}
        for entry in entries:
            levels.setdefault(entry.noise_level, []).append(entry)
        return levels

    def features(self, samples, prompt_embeds, pooled, entries):
        """``{entry.key: (N, D) float32 CPU}`` for the final samples ``(N, C, H, W)`` with their conditioning rows."""
        out = {entry.key: [] for entry in entries}
        with self.session(entries):
            for level, group in self._by_level(entries).items():
                eps = self._eps(level, samples.shape[1:])
                stop = max(entry.block for entry in group)
                for start in range(0, len(samples), self.feature_chunk):
                    x = samples[start:start + self.feature_chunk].to(self.device, torch.float32)
                    pe = prompt_embeds[start:start + self.feature_chunk].to(self.device, torch.float32)
                    pp = pooled[start:start + self.feature_chunk].to(self.device, torch.float32)
                    with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                        store = self._run((1 - level) * x + level * eps, level, pe, pp, stop)
                        for entry in group:
                            out[entry.key].append(entry_feature(store, entry).float().cpu())
        return {key: torch.cat(parts) for key, parts in out.items()}

    def pull_back(self, samples, prompt_embeds, pooled, feature_directions, entries):
        """``sum_e J_e^T d_e`` ``(n, C, H, W)`` float64 CPU for the directions ``{entry.key: (n, D)}`` of ``entries``.

        The forwards of all noise levels hang on the same leaf ``x`` and the scalar ``sum_e <f_e, d_e>`` is differentiated
        once, in fp32 without autocast. Weight the directions before the call: the entries keep their natural lengths."""
        entries = [entry for entry in entries if entry.key in feature_directions]
        out = []
        with self.session(entries):
            levels = self._by_level(entries)
            for start in range(0, len(samples), self.chunk):
                x = samples[start:start + self.chunk].to(self.device, torch.float32).clone().requires_grad_(True)
                pe = prompt_embeds[start:start + self.chunk].to(self.device, torch.float32)
                pp = pooled[start:start + self.chunk].to(self.device, torch.float32)
                with torch.enable_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                    total = None
                    for level, group in levels.items():
                        eps = self._eps(level, samples.shape[1:])
                        store = self._run((1 - level) * x + level * eps, level, pe, pp, max(entry.block for entry in group))
                        for entry in group:  # cut from the store before the next forward overwrites it; the graphs stay alive
                            d = feature_directions[entry.key][start:start + self.chunk].to(self.device, torch.float32)
                            term = (entry_feature(store, entry) * d).sum()
                            total = term if total is None else total + term
                    (g,) = torch.autograd.grad(total, x)
                out.append(g.detach().double().cpu())
        return torch.cat(out)

    def pull_back_each(self, samples, prompt_embeds, pooled, feature_directions, entries):
        """``{entry.key: J_e^T d_e}``, each ``(n, C, H, W)`` float64 CPU: one vector-Jacobian product per entry (one forward
        per noise level, its graph kept for the entries of that level), so that every entry can be scaled on its own."""
        entries = [entry for entry in entries if entry.key in feature_directions]
        out = {entry.key: [] for entry in entries}
        with self.session(entries):
            levels = self._by_level(entries)
            for start in range(0, len(samples), self.chunk):
                x = samples[start:start + self.chunk].to(self.device, torch.float32).clone().requires_grad_(True)
                pe = prompt_embeds[start:start + self.chunk].to(self.device, torch.float32)
                pp = pooled[start:start + self.chunk].to(self.device, torch.float32)
                with torch.enable_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                    for level, group in levels.items():
                        eps = self._eps(level, samples.shape[1:])
                        store = self._run((1 - level) * x + level * eps, level, pe, pp, max(entry.block for entry in group))
                        for index, entry in enumerate(group):
                            d = feature_directions[entry.key][start:start + self.chunk].to(self.device, torch.float32)
                            (g,) = torch.autograd.grad((entry_feature(store, entry) * d).sum(), x, retain_graph=index < len(group) - 1)
                            out[entry.key].append(g.detach().double().cpu())
                        del store
        return {key: torch.cat(parts) for key, parts in out.items()}


class FluxTransformerFeatures(TransformerFeatures):
    """FLUX.1 variant. The double-stream blocks return (text, image) like SD3's joint blocks: ``image`` entries read the
    image tokens after double block ``block`` and ``text`` entries the T5 prompt tokens. The single-stream blocks and the
    ``clip`` / ``t5`` token subsets are not available (FLUX's sequence holds T5 tokens only). The forward packs the noised
    latent into 2 x 2 patches and passes the embedded guidance as the adapter does; the timestep is the noise level itself.
    ``text_ids`` (the conditioning's token ids) must be set before ``features`` / ``pull_back``."""

    def __init__(self, transformer, device, *, guidance=3.5, text_ids=None, **kwargs):
        super().__init__(transformer, device, **kwargs)
        self.guidance, self.text_ids = guidance, text_ids

    def check(self, entries):
        super().check(entries)
        for entry in entries:
            if entry.stream == "text" and entry.tokens != "all":
                raise ValueError(f"entry {entry.key}: FLUX's text stream holds T5 tokens only; use tokens: all")

    def _run(self, noised, level, prompt_embeds, pooled, stop_block):
        from ..models.flux import image_ids, pack_latents

        if self.text_ids is None:
            raise ValueError("FluxTransformerFeatures needs text_ids from the rollout conditioning")
        batch = noised.shape[0]
        timestep = torch.full((batch,), float(level), device=noised.device, dtype=torch.float32)
        guidance = None if self.guidance is None else torch.full((batch,), float(self.guidance), device=noised.device, dtype=torch.float32)
        self._store.clear()
        self._stop = stop_block
        try:
            self.base(hidden_states=pack_latents(noised), timestep=timestep, guidance=guidance, pooled_projections=pooled,
                      encoder_hidden_states=prompt_embeds, txt_ids=self.text_ids.to(noised.device), img_ids=image_ids(noised),
                      return_dict=False)
        except _Stop:
            pass
        return self._store
