"""Several video rewards as one scalar.

Components (all read the encoded MP4, so the reward sees what a viewer sees):

    VQ, MQ, TA   the three scores of VideoReward (rewards/video_reward.py)
    HPG          HPSv3 on frames with the content-free prompt, mean over the frames
    HPS          HPSv3 on frames with the video's prompt, mean of the highest-scoring fraction of the frames

The scalar is ``sum_k w_k (raw_k - mean_k) / std_k`` with fixed statistics from the configuration
(``reward.options.norm``): each component in units of its standard deviation among base-model samples of one prompt.
A component of weight zero is logged only.
"""

import torch
from torch import nn

from .scalar import FixedNormalization, weighted_score

VIDEO_ALIGN = ("VQ", "MQ", "TA")
HPS = ("HPG", "HPS")
COMPONENTS = VIDEO_ALIGN + HPS


class MultiVideoReward(nn.Module):
    def __init__(self, video_align, hpsv3, *, weights, norm, frames=8, top_fraction=0.3, source="video_multi"):
        super().__init__()
        if set(weights) != set(COMPONENTS) or set(norm) != set(COMPONENTS):
            raise ValueError(f"video_multi weights and norm must name exactly {COMPONENTS}")
        self.video_align, self.hpsv3 = video_align, hpsv3
        self.weights, self.space = dict(weights), "fixed_normalized"
        self.normalization = {key: FixedNormalization(float(norm[key][0]), float(norm[key][1]), source) for key in COMPONENTS}
        if type(frames) is not int or frames < 1 or not 0 < float(top_fraction) <= 1:
            raise ValueError("video_multi frames must be a positive integer and top_fraction in (0, 1]")
        self.frames, self.top_fraction = frames, float(top_fraction)

    def train(self, mode=True):
        super().train(mode)
        self.video_align.eval()
        self.hpsv3.eval()
        return self

    @torch.no_grad()
    def score_paths(self, paths, prompts):
        align = self.video_align.score_paths(paths, prompts)
        raw = {key: align.raw[key].float() for key in VIDEO_ALIGN}
        general, caption = [], []
        for path, prompt in zip(paths, prompts):
            g, cap = self.hpsv3.score_video(path, prompt, frames=self.frames, top_fraction=self.top_fraction)
            general.append(g)
            caption.append(cap)
        raw["HPG"] = torch.tensor(general, dtype=torch.float32)
        raw["HPS"] = torch.tensor(caption, dtype=torch.float32)
        return weighted_score(raw, self.weights, space=self.space, normalization=self.normalization)
