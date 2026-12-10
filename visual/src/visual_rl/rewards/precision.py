"""Numerics of reward models that are scored inside a training process."""

from contextlib import contextmanager

import torch


@contextmanager
def reward_tf32_off():
    """TF32 matmuls off inside, restored on exit. The trainer may enable TF32 for the model being trained; the
    single-precision layers of a reward model (LoRA adapters, score heads) would then take the TF32 path, which changes
    the scores of the same video far beyond rounding on some GPU generations. A reward must not depend on the process
    that scores it."""
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn
