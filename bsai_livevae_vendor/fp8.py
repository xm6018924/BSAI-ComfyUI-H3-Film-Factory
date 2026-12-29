# -*- coding: utf-8 -*-
"""FP8 占位（本机不启用 Transformer Engine）。

上游 livevae/fp8.py 在 BF16 路径下只用到 fp8_autocast(None) -> nullcontext。
这里保留同名接口，FP8 相关入口直接报不可用，避免把 TE 变成硬依赖。
"""
from __future__ import annotations

from contextlib import nullcontext


def fp8_autocast(recipe):
    """recipe 为 None 时返回空上下文（BF16 路径）。"""
    if recipe is None:
        return nullcontext()
    raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")


def fp8_linear(layer, x):
    return layer(x)


def make_fp8_recipe():
    raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")


def to_te_linear(linear):
    raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")


def swiglu_zero_padding(*args, **kwargs):  # 仅上游 FP8 路径使用
    raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")