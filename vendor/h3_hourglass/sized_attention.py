"""Attention over keys that stand for a different number of native tokens."""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

PAD = 8  # attention kernels want a head size that is a multiple of 8


def sized_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_size: torch.Tensor) -> torch.Tensor:
    """softmax(q k / sqrt(d) + log_size) v for ``[1, heads, tokens, d]``.

    The bias travels in an extra head dimension (1 in the query, sqrt(d) * log_size in the key), so no mask is needed."""
    dim = q.shape[-1]
    root = math.sqrt(dim)
    extra_q = q.new_zeros(*q.shape[:-1], PAD)
    extra_q[..., 0] = 1
    extra_k = k.new_zeros(*k.shape[:-1], PAD)
    extra_k[..., 0] = (root * log_size).to(k)
    q, k = torch.cat([q, extra_q], -1), torch.cat([k, extra_k], -1)
    kernel = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]) if q.is_cuda else contextlib.nullcontext()
    with kernel:
        return F.scaled_dot_product_attention(q, k, F.pad(v, (0, PAD)), scale=1 / root)[..., :dim]


def override(log_size: torch.Tensor, keys: torch.Tensor | None = None):
    """``optimized_attention_override``: biases the keys and, with ``keys``, attends only to those tokens."""

    def attention(func, q, k, v, heads, *args, **kwargs):
        if keys is not None:
            k, v = k.index_select(2, keys), v.index_select(2, keys)
        if q.shape[0] != 1 or k.shape[2] != log_size.shape[0]:
            raise ValueError("Token hourglass: unexpected attention shape.")
        out = sized_attention(q, k, v, log_size)
        return out if kwargs.get("skip_output_reshape") else out.transpose(1, 2).reshape(1, -1, heads * out.shape[-1])

    return attention


def preserve_prefix(video_start: int, keys: torch.Tensor):
    """Keep full K/V for text, references and audio. Only video queries use sampled video keys."""
    def attention(func, q, k, v, heads, *args, **kwargs):
        if not kwargs.get("skip_reshape") or kwargs.get("mask") is not None or not video_start:
            return func(q, k, v, heads, *args, **kwargs)
        prefix = func(q[:, :, :video_start], k, v, heads, *args, **kwargs)
        video = func(q[:, :, video_start:], k.index_select(2, keys), v.index_select(2, keys),
                     heads, *args, **kwargs)
        return torch.cat((prefix, video), dim=2 if kwargs.get("skip_output_reshape") else 1)

    return attention
