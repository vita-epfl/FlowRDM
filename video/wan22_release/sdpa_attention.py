"""The attention of the Wan2.2 release on a machine without the flash-attn package.

``wan/modules/attention.py`` of the release calls ``flash_attn.flash_attn_varlen_func`` and asserts that the package
imports. Where flash-attn is not installed, ``install()`` registers a module ``flash_attn`` whose
``flash_attn_varlen_func`` computes the same attention with ``torch.nn.functional.scaled_dot_product_attention``:
the sequences are packed along the first dimension and delimited by ``cu_seqlens``, every query sequence attends to
the key sequence of the same index, ``softmax(q k^T * scale) v`` in the dtype of the inputs. Only what the Wan2.2
transformer uses is covered (no dropout, window, causal mask or returned probabilities). An installed flash-attn is
left in place. The videos of the paper were generated this way.
"""

import importlib.machinery
import importlib.util
import sys
import types


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0.0,
                           softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False, **unused):
    """``q``: (tokens of all query sequences, heads, dim); ``k``, ``v`` likewise for the keys. Returns the shape of ``q``."""
    import torch
    import torch.nn.functional as F

    if dropout_p or causal or tuple(window_size) != (-1, -1) or any(value for value in unused.values()):
        raise NotImplementedError("the stand-in covers plain attention only")
    starts_q, starts_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    assert len(starts_q) == len(starts_k)
    out = []
    for index in range(len(starts_q) - 1):
        one_q = q[starts_q[index]:starts_q[index + 1]].transpose(0, 1).unsqueeze(0)     # (1, heads, tokens, dim)
        one_k = k[starts_k[index]:starts_k[index + 1]].transpose(0, 1).unsqueeze(0)
        one_v = v[starts_k[index]:starts_k[index + 1]].transpose(0, 1).unsqueeze(0)
        attended = F.scaled_dot_product_attention(one_q, one_k, one_v, scale=softmax_scale)
        out.append(attended.squeeze(0).transpose(0, 1))
    return torch.cat(out, dim=0)


def install():
    """Register the stand-in as ``flash_attn`` when the package is not installed; whether it was registered."""
    if "flash_attn" in sys.modules or importlib.util.find_spec("flash_attn") is not None:
        return False
    module = types.ModuleType("flash_attn")
    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)   # libraries probe the package with find_spec
    module.flash_attn_varlen_func = flash_attn_varlen_func
    module.__version__ = "0+scaled_dot_product_attention"
    sys.modules["flash_attn"] = module
    return True
