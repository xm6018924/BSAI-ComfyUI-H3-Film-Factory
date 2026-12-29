# -*- coding: utf-8 -*-
"""LiveVAE 的编码器 / 解码器（Pure-PyTorch 移植，结构与上游 livevae/model.py 对齐）。

两个模型共用同一套 trunk（causal_window.CausalWindowBlock × L，逐层 K/V cache）：

    latent_channels, latent_mean, latent_std      隐变量宽度与逐通道归一化统计
    patch_size, patch_size_t                      空间 patch 大小 / 每个 token 覆盖的帧槽
    frames_per_latent(frames_per_latent_repeat)   每个 latent 覆盖多少帧；H3 = [1,4,4,4,4] 循环
    rope_theta, rope_axes_dim, rope_time_unit,    RoPE 参数
    rope_time_scale, rope_spatial_step, rope_precision
    num_layers, num_attention_heads,
    attention_head_dim, window_size,
    num_register_tokens, ffn_mult, norm_eps       主干结构
    backend                                       固定 "torch"（本机无 natten）

一个实例同时只处理一条视频流；每段视频开始前调用 reset()。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .causal_window import REGIONS, CausalWindowBlock, as_regions
from .fp8 import fp8_autocast, fp8_linear, make_fp8_recipe, to_te_linear

PIXEL_CHANNELS = 3  # RGB
ROPE_PRECISIONS = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64}
FP8_GROUPS = ("io", "ffn")


# ----------------------------------------------------------------------------------------------- frames <-> latents

def latent_span(frames_per_latent, repeat: bool, index: int) -> int:
    """latent `index` 覆盖的像素帧数。"""
    n = len(frames_per_latent)
    return frames_per_latent[index % n if repeat else min(index, n - 1)]


def first_frame(frames_per_latent, repeat: bool, index: int) -> int:
    """latent `index` 覆盖的第一帧在视频里的帧号。"""
    n = len(frames_per_latent)
    if repeat:
        return (index // n) * sum(frames_per_latent) + sum(frames_per_latent[: index % n])
    return sum(frames_per_latent[: min(index, n - 1)]) + max(0, index - (n - 1)) * frames_per_latent[-1]


# ----------------------------------------------------------------------------------------------- model pieces

class Patchify(nn.Module):
    """像素 (B, 3, pt, H, W)（一个 latent 的 pt 个帧槽）-> token (B, h*w, 3*pt*p*p)。
    token 顺序 (h, w)，特征顺序 (c, t, y, x)。无参数。"""

    def __init__(self, patch_size: int, patch_size_t: int) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t = patch_size, patch_size_t

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch_size, channels, slots, height, width = frames.shape
        p, pt = self.patch_size, self.patch_size_t
        num_latents, h, w = slots // pt, height // p, width // p
        x = frames.view(batch_size, channels, num_latents, pt, h, p, w, p)
        return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch_size, num_latents * h * w, channels * pt * p * p)


class Unpatchify(nn.Module):
    """token (B, h*w, 3*pt*p*p) -> 像素 (B, 3, pt, p*h, p*w)，Patchify 的逆。无参数。"""

    def __init__(self, patch_size: int, patch_size_t: int, channels: int = PIXEL_CHANNELS) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t, self.channels = patch_size, patch_size_t, channels

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size = tokens.shape[0]
        p, pt, c = self.patch_size, self.patch_size_t, self.channels
        x = tokens.view(batch_size, 1, height, width, c, pt, p, p)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch_size, c, pt, height * p, width * p)


class RoPE3D(nn.Module):
    """三轴 (t, h, w) RoPE：窗口内各 latent 的时间坐标 × (h, w) 网格 -> (cos, sin)，各 (1, T*h*w, 1, rot)。"""

    def __init__(self, theta: float, axes_dim, spatial_step: float, precision: str) -> None:
        super().__init__()
        if precision not in ROPE_PRECISIONS:
            raise ValueError(f"rope_precision must be one of {tuple(ROPE_PRECISIONS)}, got {precision!r}")
        axes_dim = tuple(int(d) for d in axes_dim)
        if len(axes_dim) != 3 or any(d <= 0 or d % 2 for d in axes_dim):
            raise ValueError(f"rope_axes_dim must be 3 positive even integers (t, h, w), got {axes_dim}")
        self.axes_dim, self.spatial_step, self.precision = axes_dim, float(spatial_step), precision
        self.rotary_dim = sum(axes_dim)
        self._compute_dtype = torch.float64 if precision == "float64" else torch.float32
        self._freqs = [(1.0 / theta ** (torch.arange(0, d, 2, dtype=self._compute_dtype) / d)).to(ROPE_PRECISIONS[precision])
                       for d in axes_dim]
        self._tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, times: torch.Tensor, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tuple(times.tolist()), height, width, str(device))
        if key not in self._tables:
            grids = [
                times.to(device=device, dtype=torch.float32),
                torch.arange(height, dtype=torch.float32, device=device) * self.spatial_step,
                torch.arange(width, dtype=torch.float32, device=device) * self.spatial_step,
            ]
            positions = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)[None].to(self._compute_dtype)
            angles = torch.cat([positions[..., axis, None] * freq.to(device) for axis, freq in enumerate(self._freqs)], dim=-1)
            angles = angles.tile(2).unsqueeze(2)
            self._tables[key] = (angles.cos().float(), angles.sin().float())
        return self._tables[key]


# ----------------------------------------------------------------------------------------------- shared trunk logic

def _init_trunk(
    model: nn.Module,
    *,
    latent_channels: int,
    latent_mean,
    latent_std,
    patch_size: int,
    patch_size_t: int,
    frames_per_latent,
    frames_per_latent_repeat: bool,
    rope_theta: float,
    rope_axes_dim,
    rope_time_unit: str,
    rope_time_scale: float,
    rope_spatial_step: float,
    rope_precision: str,
    num_layers: int,
    num_attention_heads: int,
    attention_head_dim: int,
    window_size,
    num_register_tokens: int,
    ffn_mult: int,
    norm_eps: float,
    backend: str = "torch",
) -> None:
    if len(latent_mean) != latent_channels or len(latent_std) != latent_channels:
        raise ValueError(f"latent_mean / latent_std have {len(latent_mean)} / {len(latent_std)} entries, "
                         f"expected latent_channels={latent_channels}")
    frames_per_latent = tuple(int(f) for f in frames_per_latent)
    if not frames_per_latent or min(frames_per_latent) < 1 or max(frames_per_latent) > patch_size_t:
        raise ValueError(f"every frames_per_latent entry must be in [1, patch_size_t={patch_size_t}], got {frames_per_latent}")
    if rope_time_unit not in ("frame", "latent"):
        raise ValueError(f"rope_time_unit must be frame / latent, got {rope_time_unit!r}")
    if sum(rope_axes_dim) > attention_head_dim:
        raise ValueError(f"rope_axes_dim {tuple(rope_axes_dim)} sums to more than attention_head_dim={attention_head_dim}")
    model.dim = num_attention_heads * attention_head_dim
    model.latent_channels = latent_channels
    model.patch_size, model.patch_size_t = patch_size, patch_size_t
    model.frames_per_latent, model.frames_per_latent_repeat = frames_per_latent, bool(frames_per_latent_repeat)
    model.rope_time_unit, model.rope_time_scale = rope_time_unit, float(rope_time_scale)
    model.window_size = tuple(int(k) for k in window_size)
    model.register_buffer("latent_mean", torch.tensor(latent_mean, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
    model.register_buffer("latent_std", torch.tensor(latent_std, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)

    model.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, model.dim))
    model.rope = RoPE3D(rope_theta, rope_axes_dim, rope_spatial_step, rope_precision)
    model.transformer_blocks = nn.ModuleList([
        CausalWindowBlock(dim=model.dim, num_heads=num_attention_heads, head_dim=attention_head_dim, window_size=window_size,
                          ffn_mult=ffn_mult, norm_eps=norm_eps, backend=backend)
        for _ in range(num_layers)
    ])
    model.norm_out = nn.LayerNorm(model.dim, eps=norm_eps)
    model.fp8_groups = frozenset()
    model.fp8_layers = ()
    model._fp8_recipe = None
    model.compile_regions = frozenset()   # 不做 torch.compile
    model.compile_model = False


def _reset(model: nn.Module) -> None:
    model._caches = [block.new_cache() for block in model.transformer_blocks]
    model._index = 0
    model._grid: tuple[int, int] | None = None


def _window_times(model: nn.Module, first: int, last: int) -> torch.Tensor:
    """latent first..last 的 RoPE 时间坐标，重基准到最老者为 0。"""
    fpl, repeat = model.frames_per_latent, model.frames_per_latent_repeat
    index = range(first, last + 1)
    units = [first_frame(fpl, repeat, i) for i in index] if model.rope_time_unit == "frame" else list(index)
    times = model.rope_time_scale * torch.tensor(units, dtype=torch.float32)
    return times - times[0]


def _run_blocks(model: nn.Module, tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """一个 latent 的 token 过 trunk，并把 latent 计数前移。"""
    rope = model.rope(_window_times(model, model._index - len(model._caches[0]), model._index), *grid, tokens.device)
    for block, cache in zip(model.transformer_blocks, model._caches):
        tokens = block.forward(tokens, rope, grid, cache)
    model._index += 1
    return model.norm_out(tokens[:, : grid[0] * grid[1]])


def _project(model: nn.Module, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return fp8_linear(layer, x) if model.fp8_groups else layer(x)


def apply_switches(model: nn.Module, *, fused_attention: bool = False, fp8_groups=(), fp8_layers=(),
                   compile_regions=None, compile_model: bool = False) -> nn.Module:
    """推理开关；纯 torch 版只支持「全关」——FP8 / fused / compile 都会被忽略或报错。"""
    if fp8_groups:
        raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")
    if fused_attention:
        for block in model.transformer_blocks:
            block.attn.enable_fused_attention()
    if compile_regions:
        raise RuntimeError("BSAI LiveVAE-H3: 纯 PyTorch 后端不支持 torch.compile 区域")
    for block in model.transformer_blocks:
        block.bind_regions(model.compile_regions)
    model.reset()
    return model


def _runtime_report(model: nn.Module) -> dict:
    return {
        "compile_regions": [],
        "compile_model": False,
        "fused_attention": False,
        "fp8_groups": [],
        "fp8_layers": [],
        "backend": "torch",
    }


# ----------------------------------------------------------------------------------------------- the two models

class LiveVAEEncoder(nn.Module):
    """流式编码器：[-1,1] 像素 -> 归一化 latent，一次一个 latent。

    forward(x) 延续当前视频：x (B, 3, k, H, W)，返回本次补齐的 latent (B, C, m, H/16, W/16)。
    """

    PART = "encoder"

    def __init__(self, **config) -> None:
        super().__init__()
        _init_trunk(self, **config)
        self.patchify = Patchify(self.patch_size, self.patch_size_t)
        self.proj_in = nn.Linear(PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size, self.dim)
        self.proj_out = nn.Linear(self.dim, 2 * self.latent_channels)
        for block in self.transformer_blocks:
            block.bind_regions(self.compile_regions)
        self.reset()

    def reset(self) -> None:
        _reset(self)
        self._pending: list[torch.Tensor] = []

    def runtime_report(self) -> dict:
        return _runtime_report(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.register_tokens.device), fp8_autocast(self._fp8_recipe):
            return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, height, width = x.shape
        if channels != PIXEL_CHANNELS or height % self.patch_size or width % self.patch_size:
            raise ValueError(f"expected (B, {PIXEL_CHANNELS}, k, H, W) with H and W multiples of {self.patch_size}, got {tuple(x.shape)}")
        h, w = height // self.patch_size, width // self.patch_size
        if self._grid not in (None, (h, w)):
            raise ValueError(f"token grid changed from {self._grid} to {(h, w)} within one video; call reset() first")
        self._grid = (h, w)
        x = x.to(self.proj_in.weight.dtype)
        self._pending.extend(x.split(1, dim=2))
        fpl, repeat = self.frames_per_latent, self.frames_per_latent_repeat
        pieces = []
        while len(self._pending) >= (span := latent_span(fpl, repeat, self._index)):
            real, self._pending = self._pending[:span], self._pending[span:]
            if span < self.patch_size_t:
                real = [real[0].new_zeros(batch_size, PIXEL_CHANNELS, self.patch_size_t - span, height, width), *real]
            tokens = _project(self, self.proj_in, self.patchify(torch.cat(real, dim=2)))
            carriers = torch.cat([self.register_tokens, torch.zeros_like(self.register_tokens[:, :1])], dim=1)
            tokens = torch.cat([tokens, carriers.repeat(batch_size, 1, 1)], dim=1)
            moments = _project(self, self.proj_out, _run_blocks(self, tokens, (h, w)))
            pieces.append(moments.view(batch_size, 1, h, w, -1).permute(0, 4, 1, 2, 3))
        if not pieces:
            return x.new_empty(batch_size, self.latent_channels, 0, h, w)
        moments = torch.cat(pieces, dim=2)
        z = torch.empty_like(moments)[:, : self.latent_channels]
        mean = moments[:, : self.latent_channels]
        return torch.div(mean - self.latent_mean.to(z.dtype), self.latent_std.to(z.dtype), out=z)


class LiveVAEDecoder(nn.Module):
    """流式解码器：归一化 latent -> [-1,1] 像素，一次一个 latent。

    每个 latent：反归一化 -> proj_in -> 加载体 token -> trunk -> proj_out -> unpatchify 成
    patch_size_t 帧 -> 只保留该 latent 覆盖的最后 `span` 帧。
    """

    PART = "decoder"

    def __init__(self, **config) -> None:
        super().__init__()
        _init_trunk(self, **config)
        self.proj_in = nn.Linear(self.latent_channels, self.dim)
        self.proj_out = nn.Linear(self.dim, PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size)
        self.unpatchify = Unpatchify(self.patch_size, self.patch_size_t)
        for block in self.transformer_blocks:
            block.bind_regions(self.compile_regions)
        self.reset()

    def reset(self) -> None:
        _reset(self)
        self._carriers: torch.Tensor | None = None

    def runtime_report(self) -> dict:
        return _runtime_report(self)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.register_tokens.device), fp8_autocast(self._fp8_recipe):
            return self._forward(z)

    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        batch_size, channels, num_latents, height, width = z.shape
        if channels != self.latent_channels:
            raise ValueError(f"got {channels} latent channels, expected latent_channels={self.latent_channels}")
        if self._grid not in (None, (height, width)):
            raise ValueError(f"latent grid changed from {self._grid} to {(height, width)} within one video; call reset() first")
        self._grid = (height, width)
        z = z.to(self.proj_in.weight.dtype)
        z = z * self.latent_std.to(z.dtype) + self.latent_mean.to(z.dtype)
        if self._carriers is None:
            self._carriers = torch.cat([self.register_tokens, torch.zeros_like(self.register_tokens[:, :1])], dim=1)
        fpl, repeat = self.frames_per_latent, self.frames_per_latent_repeat
        pieces = []
        for j in range(num_latents):
            tokens = _project(self, self.proj_in, z[:, :, j].permute(0, 2, 3, 1).reshape(batch_size, height * width, channels))
            tokens = torch.cat([tokens, self._carriers.expand(batch_size, -1, -1)], dim=1)
            span = latent_span(fpl, repeat, self._index)
            pixels = self.unpatchify(_project(self, self.proj_out, _run_blocks(self, tokens, (height, width))), height, width)
            pieces.append(pixels[:, :, self.patch_size_t - span:])
        if not pieces:
            return z.new_empty(batch_size, PIXEL_CHANNELS, 0, height * self.patch_size, width * self.patch_size)
        return torch.cat(pieces, dim=2)