"""The physics reward of the world-model runs: Physics-IQ scores of a sample against a reference of its input.

Motion masks follow the benchmark's evaluator: gray frames, a 5 x 5 Gaussian blur, a running average with weight 0.3,
the absolute difference thresholded (default 10), morphological opening and closing with a 5 x 5 kernel; the first
frame is empty. The scores are computed at the evaluator's working geometry of 960 x 540: spatiotemporal IoU (per
frame), spatial IoU of the masks collapsed over time, weighted spatial IoU (per-pixel frame fractions), and the pixel
error of the frames.

Two components; a run gives weight to one (``reward.weights``):

``continuation``  the benchmark's score of the sample against the ground-truth continuation of its input,
                  ``mean(clip(st / var_st), clip(sp / var_sp), clip(w / var_w), clip(var_mse / mse))`` in [0, 1],
                  with the physical variances ``var`` stored with the continuation (for a benchmark item: the same
                  four quantities between its two real takes).
``agreement``     the mean over a set of reference samples of the same input of ``(st + sp + w) / 3`` between the
                  sample's masks and the reference's masks. No continuation is read.

``reward.checkpoint`` is the directory of the reference (``<sample_id>.npz`` and ``manifest.json``, written by
``video/world_model/reference_cache.py``) and ``reward.options.manifest`` the training manifest, which maps a prompt
to its ``sample_id``. The runner hands the scorer the frames after an H.264 round trip, as the evaluator reads
encoded videos: the raw decoded frames carry flicker that enlarges the motion masks several times.
"""

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .scalar import weighted_score

COMPONENTS = ("continuation", "agreement")
TARGET = (960, 540)   # (width, height): the evaluator's working geometry, a quarter of the benchmark's 3840 x 2160
KERNEL = np.ones((5, 5), np.uint8)
EPS = 1e-8            # the evaluator's ratio epsilon
VAR_KEYS = ("st", "spatial", "weighted", "mse")


def roundtrip_mp4(video, *, fps=24, crf=18, directory=None):
    """uint8 [T, 3, H, W] -> the same frames after an H.264 round trip (libx264, yuv420p)."""
    import tempfile

    import av

    frames = video.permute(0, 2, 3, 1).contiguous().numpy()
    with tempfile.TemporaryDirectory(prefix=".roundtrip-", dir=directory) as temp:
        path = f"{temp}/clip.mp4"
        with av.open(path, mode="w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=int(fps), options={"crf": str(crf), "preset": "medium"})
            stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        result = read_video_uint8(path)
    if result.shape != video.shape:
        raise ValueError(f"the MP4 round trip changed the clip shape: {tuple(video.shape)} -> {tuple(result.shape)}")
    return result


def read_video_uint8(path):
    """MP4 -> uint8 [T, 3, H, W]."""
    import av

    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1))
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    return torch.stack(frames).contiguous()


def motion_masks(video, threshold=10, target=TARGET):
    """uint8 [T, 3, H, W] RGB -> bool [T, h, w] motion masks at ``target`` (the evaluator's generator and resize)."""
    import cv2

    if video.dtype != torch.uint8 or video.ndim != 4 or video.shape[1] != 3:
        raise ValueError("motion masks need uint8 RGB frames [T, 3, H, W]")
    frames = video.permute(0, 2, 3, 1).contiguous().numpy()
    out = np.zeros((frames.shape[0], target[1], target[0]), dtype=bool)
    gray = cv2.GaussianBlur(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY), (5, 5), 0)
    average = gray.astype("float")
    for t in range(1, frames.shape[0]):
        gray = cv2.GaussianBlur(cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY), (5, 5), 0)
        cv2.accumulateWeighted(gray, average, 0.3)
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(average))
        _, binary = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, KERNEL)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, KERNEL)
        out[t] = cv2.resize(binary, target, interpolation=cv2.INTER_LINEAR) > 127
    return out


def small_frames(video, target=TARGET):
    """uint8 [T, 3, H, W] RGB -> uint8 [T, h, w, 3] at ``target`` (bilinear, the evaluator's resize)."""
    import cv2

    frames = video.permute(0, 2, 3, 1).contiguous().numpy()
    return np.stack([cv2.resize(frame, target) for frame in frames])


def _iou_per_frame(a, b):
    axes = tuple(range(1, a.ndim))
    inter = np.logical_and(a, b).sum(axis=axes)
    union = np.logical_or(a, b).sum(axis=axes)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def _weighted_iou(wa, wb):
    union = np.maximum(wa, wb)
    valid = union > 0
    if not valid.any():
        return 1.0
    return float(np.minimum(wa, wb)[valid].sum() / union[valid].sum())


def mask_scores(mask, reference):
    """(spatiotemporal, spatial, weighted spatial) IoU of two bool [T, h, w] masks. Two empty masks agree (1), as in
    the evaluator."""
    st = float(_iou_per_frame(mask, reference).mean())
    sp = float(_iou_per_frame(mask.any(axis=0)[None], reference.any(axis=0)[None])[0])
    w = _weighted_iou(mask.sum(axis=0, dtype=np.uint16) / mask.shape[0], reference.sum(axis=0, dtype=np.uint16) / reference.shape[0])
    return st, sp, w


def continuation_score(mask, frames, truth_mask, truth_frames, var):
    """The benchmark's score in [0, 1] of one sample against the ground-truth continuation of its input."""
    if mask.shape != truth_mask.shape or frames.shape != truth_frames.shape:
        raise ValueError(f"sample {mask.shape} / {frames.shape} and continuation {truth_mask.shape} / {truth_frames.shape} differ")
    st, sp, w = mask_scores(mask, truth_mask)
    mse = 0.0
    for a, b in zip(frames, truth_frames):
        d = a.astype(np.float32) - b.astype(np.float32)
        mse += float(np.mean(d * d))
    mse = mse / len(frames) / (255.0 * 255.0)
    parts = np.clip([st / (var["st"] + EPS), sp / (var["spatial"] + EPS), w / (var["weighted"] + EPS), var["mse"] / (mse + EPS)], 0.0, 1.0)
    return float(parts.mean())


def agreement_score(mask, references):
    """The mean over the reference masks of one input of the mean of the three mask scores."""
    values = []
    for reference in references:
        st, sp, w = mask_scores(mask, reference)
        values.append((st + sp + w) / 3)
    return float(np.mean(values)) if values else 0.0


class ReferenceStore:
    """Directory of references keyed by the prompt through the training manifest (prompt -> sample_id), with a small
    cache. ``kind`` continuation: ``<sample_id>.npz`` holds packed (1, T, h, w / 8) masks, frames (T, h, w, 3) uint8
    and var (4,); ``kind`` agreement: packed (R, T, h, w / 8) masks of R reference samples."""

    def __init__(self, directory, manifest, *, kind, threshold, cache=8):
        self.directory, self.kind = Path(directory), kind
        meta_path = self.directory / "manifest.json"
        if not meta_path.exists():
            raise ValueError(f"the physics reward needs {meta_path}")
        self.meta = json.load(open(meta_path))
        if int(self.meta.get("threshold", -1)) != int(threshold):
            raise ValueError(f"the reference masks were made with threshold {self.meta.get('threshold')}, the reward uses {threshold}")
        if tuple(self.meta.get("target", ())) != tuple(TARGET):
            raise ValueError(f"reference geometry {self.meta.get('target')} != {TARGET}")
        self.ids = {}
        for line in open(manifest):
            if line.strip():
                row = json.loads(line)
                self.ids[row["prompt"]] = row["sample_id"]
        if kind == "continuation":
            missing = [s for s in self.ids.values() if not (self.directory / f"{s}.npz").exists()]
            if missing:
                raise ValueError(f"{len(missing)} training inputs have no continuation in {self.directory} (first: {missing[0]})")
        self._cache, self._cache_size = OrderedDict(), int(cache)

    def get(self, prompt):
        sample_id = self.ids.get(prompt)
        if sample_id is None:
            raise KeyError("prompt not in the reference manifest: " + prompt[:80])
        if sample_id in self._cache:
            self._cache.move_to_end(sample_id)
            return self._cache[sample_id]
        path = self.directory / f"{sample_id}.npz"
        if not path.exists():
            raise FileNotFoundError(f"no reference for {sample_id}: {path}")
        data = np.load(path)
        shape = tuple(int(v) for v in data["shape"])
        masks = np.unpackbits(data["packed"], axis=-1, count=shape[-1]).astype(bool)
        if self.kind == "continuation":
            item = (masks[0], data["frames"], dict(zip(VAR_KEYS, (float(v) for v in data["var"]))))
        else:
            item = [masks[r] for r in range(shape[0])]
        self._cache[sample_id] = item
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return item


class PhysicsReward(nn.Module):
    """The scorer of the runner: ``score_frames(videos, prompts)`` with uint8 [T, 3, H, W] frames of every sample."""

    def __init__(self, *, weights, reference, manifest, threshold=10, workers=8):
        super().__init__()
        if len(weights) != 1 or next(iter(weights)) not in COMPONENTS:
            raise ValueError(f"the physics reward has one component of {COMPONENTS}")
        if type(threshold) is not int or not 1 <= threshold <= 254:
            raise ValueError("mask threshold must be an integer in [1, 254]")
        self.weights, self.space, self.normalization = dict(weights), "raw", None
        self.kind = next(iter(weights))
        self.threshold, self.workers = threshold, int(workers)
        self.store = ReferenceStore(reference, manifest, kind=self.kind, threshold=threshold,
                                    cache=4 if self.kind == "continuation" else 8)

    def _one(self, video, prompt):
        video = video.cpu()
        mask = motion_masks(video, self.threshold)
        if self.kind == "agreement":
            return agreement_score(mask, self.store.get(prompt))
        truth_mask, truth_frames, var = self.store.get(prompt)
        return continuation_score(mask, small_frames(video), truth_mask, truth_frames, var)

    @torch.no_grad()
    def score_frames(self, videos, prompts):
        if not videos or prompts is None or len(prompts) != len(videos):
            raise ValueError("one prompt per video is required")
        for prompt in dict.fromkeys(prompts):   # load each reference once, outside the threads
            self.store.get(prompt)
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            values = np.array(list(pool.map(lambda pair: self._one(*pair), zip(videos, prompts))))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite physics reward")
        return weighted_score({self.kind: torch.tensor(values, dtype=torch.float32)}, self.weights, space=self.space,
                              normalization=None)

    @torch.no_grad()
    def score_paths(self, paths, prompts):
        return self.score_frames([read_video_uint8(path) for path in paths], list(prompts))
