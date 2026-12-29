# -*- coding: utf-8 -*-
"""Causal window attention（时间因果、空间局部）+ 依赖它的 transformer block。

与上游 livevae/causal_window.py 的数学语义完全一致：

- 一个 latent 的 token = h*w 个 patch token + 载体 token（num_register_tokens 个可学习
  register + 1 个零 token，共 carriers = num_register_tokens + 1 = 5）。
- patch query 在窗口内的每个 latent（自身 + 前 kt-1 个，绝不看未来）上做 kh×kw 邻域
  注意力（边界向内收缩，不补零），并且额外看窗口内所有 latent 的全部载体 token；
  这两支分块各自 softmax，再用 log-sum-exp 精确合并（等价于对 key 并集做一次 softmax）。
  只有 patch 这一支走 RoPE。
- 载体 query 看窗口内每个 latent 的全部 token，同样分块 + LSE 合并。
- KV cache 存前 kt-1 个 latent 的全部 token 的 K/V（已做 q/k RMSNorm，未旋转），
  每步按「窗口内最老 latent 为 0」重算 RoPE 再旋转。

差别（本机 Windows + torch 2.11 无法装 natten/triton）：
注意力内核换成纯 PyTorch 的分块 gather + softmax，输出 (out, lse) 与 NATTEN 的
neighborhood / FMHA 一一对应；不再有 torch.compile、FP8、Hopper fused 路径。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

REGIONS = ("norm", "qkv", "attention_output", "block_tail")
BACKENDS = ("torch",)


def resolve_backend(backend: str) -> str:
    """只保留纯 PyTorch 后端；上游的 auto / hopper-fna / cutlass-fna 一律映射到 torch。"""
    return "torch"


def as_regions(value) -> frozenset[str]:
    regions = frozenset(str(item) for item in value)
    unknown = regions - set(REGIONS)
    if unknown:
        raise ValueError(f"unknown compile regions {sorted(unknown)}; expected a subset of {REGIONS}")
    return regions


# ----------------------------------------------------------------------------------------------- formulas

def rms_norm(x: torch.Tensor, normalized_shape, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """fp32 内计算 RMSNorm，返回 x 的 dtype。"""
    return F.rms_norm(x.float(), normalized_shape, weight, eps).to(x.dtype)


def swiglu(x: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor | None, w_out: torch.Tensor,
           b_out: torch.Tensor | None) -> torch.Tensor:
    inner, gate = F.linear(x, w_proj, b_proj).chunk(2, dim=-1)
    return F.linear(inner * F.silu(gate), w_out, b_out)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """rotate-half RoPE：前 rot 个通道两两配对，其余通道直通。cos/sin (N,1,rot) 广播到 (B,N,heads,rot)。"""
    rotary_dim = cos.shape[-1]
    x_rotary, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = x_rotary.chunk(2, dim=-1)
    return torch.cat([x_rotary * cos + torch.cat([-second, first], dim=-1) * sin, x_pass], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.normalized_shape, self.weight, self.eps)


class _GateProjection(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner_dim)


class FeedForward(nn.Module):
    """SwiGLU FFN，inner = ffn_mult * D；子模块命名对齐 checkpoint（net.0.proj / net.2）。"""

    def __init__(self, dim: int, ffn_mult: int) -> None:
        super().__init__()
        inner_dim = ffn_mult * dim
        self.net = nn.ModuleList([_GateProjection(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, out = self.net[0].proj, self.net[2]
        return swiglu(x, gate.weight, gate.bias, out.weight, out.bias)


# ----------------------------------------------------------------------------------------------- K/V cache

class WindowCache:
    """一层注意力的 K/V cache：窗口内前 kt-1 个 latent 的全部 token（最老在前）。
    每个 (B, h*w + carriers, heads, head_dim)，K 已归一化未旋转。"""

    def __init__(self, max_latents: int) -> None:
        self.max_latents = max_latents
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.keys)

    def push(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys.append(key)
        self.values.append(value)
        if len(self.keys) > self.max_latents:
            del self.keys[0], self.values[0]


# ----------------------------------------------------------------------------------------------- attention kernels (torch)

def _attn_chunks(tokens: int, keys: int) -> int:
    """按显存预算给出每块的 query 数（约 192MB/块）。"""
    per_token = max(1, keys) * 40 * 64 * 2 * 2 * 2
    return max(64, min(1024, (192 << 20) // per_token))


def _window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, height: int, width: int,
                      kernel_size: tuple[int, int], scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """kh×kw 邻域注意力（NATTEN 语义：边界窗口向内收缩，不补零）。

    q / k / v: (B, h*w, heads, d) 同一 latent；返回 (out, lse)，lse (B, h*w, heads)。
    """
    batch, num_tokens, heads, head_dim = q.shape
    kh, kw = int(kernel_size[0]), int(kernel_size[1])
    ch, cw = kh // 2, kw // 2
    pad = (cw, cw, ch, ch)
    kp = F.pad(k.view(batch, height, width, heads, head_dim).permute(0, 3, 4, 1, 2), pad)
    vp = F.pad(v.view(batch, height, width, heads, head_dim).permute(0, 3, 4, 1, 2), pad)
    hp, wp = height + 2 * ch, width + 2 * cw
    kp = kp.reshape(batch, heads, head_dim, hp * wp)
    vp = vp.reshape(batch, heads, head_dim, hp * wp)

    device = q.device
    ys = torch.arange(height, device=device)
    xs = torch.arange(width, device=device)
    dy = torch.arange(kh, device=device) - ch
    dx = torch.arange(kw, device=device) - cw
    iy = ys[:, None, None, None] + dy[None, None, :, None]
    ix = xs[None, :, None, None] + dx[None, None, None, :]
    idx = ((iy + ch) * wp + (ix + cw)).expand(height, width, kh, kw).reshape(num_tokens, kh * kw)
    valid = ((iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)).expand(height, width, kh, kw)
    valid = valid.reshape(num_tokens, kh * kw)

    step = _attn_chunks(num_tokens, kh * kw)
    outs, lses = [], []
    for start in range(0, num_tokens, step):
        end = min(num_tokens, start + step)
        count = end - start
        index = idx[start:end].reshape(-1)                                # (c*K,)
        kk = kp.index_select(3, index).view(batch, heads, head_dim, count, kh * kw)
        vv = vp.index_select(3, index).view(batch, heads, head_dim, count, kh * kw)
        kk = kk.permute(0, 1, 3, 4, 2)                                    # (B, H, c, K, d)
        vv = vv.permute(0, 1, 3, 4, 2)
        qq = q[:, start:end].permute(0, 2, 1, 3)                          # (B, H, c, d)
        scores = torch.einsum("bhcd,bhckd->bhck", qq, kk).float() * scale   # (B, H, c, K)
        mask = valid[start:end].view(1, 1, count, -1)
        scores = scores.masked_fill(~mask, float("-inf"))
        lses.append(torch.logsumexp(scores, dim=-1).permute(0, 2, 1))     # (B, c, H)
        probs = torch.softmax(scores, dim=-1).to(vv.dtype)
        outs.append(torch.einsum("bhck,bhckd->bhcd", probs, vv).permute(0, 2, 1, 3))  # (B, c, H, d)
    return torch.cat(outs, dim=1), torch.cat(lses, dim=1)


def _fmha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """整段（非局部）注意力，返回 (out, lse)。q: (B, Nq, H, d)；k/v: (B, Nk, H, d)。"""
    qq = q.permute(0, 2, 1, 3)   # (B, H, Nq, d)
    kk = k.permute(0, 2, 1, 3)
    vv = v.permute(0, 2, 1, 3)
    query_count = qq.shape[2]
    step = _attn_chunks(query_count, kk.shape[2])
    outs, lses = [], []
    for start in range(0, query_count, step):
        end = min(query_count, start + step)
        scores = torch.matmul(qq[:, :, start:end], kk.transpose(-1, -2)).float() * scale
        lses.append(torch.logsumexp(scores, dim=-1).permute(0, 2, 1))
        probs = torch.softmax(scores, dim=-1).to(vv.dtype)
        outs.append(torch.matmul(probs, vv).permute(0, 2, 1, 3))
    return torch.cat(outs, dim=1), torch.cat(lses, dim=1)


# ----------------------------------------------------------------------------------------------- compute regions

def _norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm(hidden_states, weight.shape, weight, eps)


def _qkv(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor, b_q: torch.Tensor | None,
    w_k: torch.Tensor, b_k: torch.Tensor | None,
    w_v: torch.Tensor, b_v: torch.Tensor | None,
    eps: float,
    heads: int,
    patch_tokens: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cached_keys: list[torch.Tensor],
    cached_values: list[torch.Tensor],
):
    """Q/K/V：三个投影 + q/k 归一化 + RoPE（cos/sin 覆盖窗口内每个 latent 的 patch，最老在前）。"""
    dim_head = w_q.shape[0] // heads
    query = rms_norm(F.linear(hidden_states, w_q, b_q).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    key = rms_norm(F.linear(hidden_states, w_k, b_k).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    value = F.linear(hidden_states, w_v, b_v).unflatten(2, (heads, dim_head))
    cos, sin = cos.to(query.dtype), sin.to(query.dtype)
    patch_query = query[:, :patch_tokens]
    rotated_query = apply_rope(patch_query, cos[-1], sin[-1])
    latent_keys = [k[:, :patch_tokens] for k in cached_keys] + [key[:, :patch_tokens]]
    latent_values = [v[:, :patch_tokens] for v in cached_values] + [value[:, :patch_tokens]]
    rotated_keys = [apply_rope(k, cos[i], sin[i]) for i, k in enumerate(latent_keys)]
    register_key = torch.cat([k[:, patch_tokens:] for k in latent_keys], dim=1)
    register_value = torch.cat([v[:, patch_tokens:] for v in latent_values], dim=1)
    return query, key, value, patch_query, rotated_query, rotated_keys, latent_values, register_key, register_value


def _attention_output(
    patch_outs: list[torch.Tensor],
    patch_lses: list[torch.Tensor],
    register_outs: list[torch.Tensor],
    register_lses: list[torch.Tensor],
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    """各分支按 log-sum-exp 精确合并（同一组 query 的分块 softmax 合并 = key 并集上的一次 softmax），
    再把 patch 行与载体行拼起来做输出投影。"""

    def merge(outs, lses):
        lse = torch.stack([item.float() for item in lses])
        weights = (lse - lse.logsumexp(dim=0)).exp().unsqueeze(-1).unbind(0)
        return sum(out.float() * weight for out, weight in zip(outs, weights)).to(outs[0].dtype)

    hidden_states = torch.cat([merge(patch_outs, patch_lses), merge(register_outs, register_lses)], dim=1)
    return F.linear(hidden_states.flatten(2, 3), w_out, b_out)


def _block_tail(
    hidden_states: torch.Tensor,
    attn_out: torch.Tensor,
    scale1: torch.Tensor,
    norm2_weight: torch.Tensor,
    eps: float,
    w_proj: torch.Tensor, b_proj: torch.Tensor | None,
    w_out: torch.Tensor, b_out: torch.Tensor | None,
    scale2: torch.Tensor,
) -> torch.Tensor:
    hidden_states = hidden_states + attn_out * scale1
    normed = rms_norm(hidden_states, norm2_weight.shape, norm2_weight, eps)
    return hidden_states + swiglu(normed, w_proj, b_proj, w_out, b_out) * scale2


# ----------------------------------------------------------------------------------------------- modules

class CausalWindowAttention(nn.Module):
    """因果窗口注意力。参数名对齐 checkpoint：to_q / to_k / to_v / to_out.0；q/k 归一化无参数。"""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, eps: float, backend: str = "torch") -> None:
        super().__init__()
        window_size = tuple(int(k) for k in window_size)
        if len(window_size) != 3 or min(window_size) < 1:
            raise ValueError(f"window_size must be 3 positive integers (kt, kh, kw), got {window_size}")
        self.num_heads, self.head_dim, self.window_size = num_heads, head_dim, window_size
        self.backend = resolve_backend(backend)
        inner_dim = num_heads * head_dim
        self.norm_q = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.norm_k = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim)])
        self.fused = False
        self._spatial_window: dict[tuple[int, int], tuple[int, int]] = {}

    def new_cache(self) -> WindowCache:
        return WindowCache(max_latents=self.window_size[0] - 1)

    def enable_fused_attention(self) -> bool:
        """纯 torch 路径没有 fused 内核，等价于上游在非 Hopper 卡上的行为。"""
        self.fused = False
        return False

    def _kernel_size(self, height: int, width: int) -> tuple[int, int]:
        key = (height, width)
        if key not in self._spatial_window:
            self._spatial_window[key] = (min(self.window_size[1], height), min(self.window_size[2], width))
        return self._spatial_window[key]

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int],
                cache: WindowCache) -> torch.Tensor:
        height, width = grid
        patch_tokens = height * width
        num_latents = len(cache) + 1
        cos, sin = rope
        cos, sin = cos.view(num_latents, patch_tokens, 1, -1), sin.view(num_latents, patch_tokens, 1, -1)
        scale = self.head_dim ** -0.5
        kernel_size = self._kernel_size(height, width)

        query, key, value, patch_query, rotated_query, rotated_keys, latent_values, register_key, register_value = _qkv(
            x,
            self.to_q.weight, self.to_q.bias,
            self.to_k.weight, self.to_k.bias,
            self.to_v.weight, self.to_v.bias,
            self.norm_q.eps, self.num_heads, patch_tokens, cos, sin, cache.keys, cache.values,
        )

        patch_outs, patch_lses = [], []
        for latent_key, latent_value in zip(rotated_keys, latent_values):
            out, lse = _window_attention(rotated_query, latent_key, latent_value, height, width, kernel_size, scale)
            patch_outs.append(out)
            patch_lses.append(lse)
        out, lse = _fmha(patch_query, register_key, register_value, scale)
        patch_outs.append(out)
        patch_lses.append(lse)

        register_query = query[:, patch_tokens:].contiguous()
        register_outs, register_lses = [], []
        for latent_key, latent_value in zip([*cache.keys, key], [*cache.values, value]):
            out, lse = _fmha(register_query, latent_key, latent_value, scale)
            register_outs.append(out)
            register_lses.append(lse)

        cache.push(key, value)
        return _attention_output(patch_outs, patch_lses, register_outs, register_lses,
                                 self.to_out[0].weight, self.to_out[0].bias)


class CausalWindowBlock(nn.Module):
    """RMSNorm -> CausalWindowAttention -> LayerScale -> RMSNorm -> FFN -> LayerScale（两个残差）。
    参数名对齐 checkpoint：norm1 / attn / scale1 / norm2 / ff / scale2。"""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, ffn_mult: int, norm_eps: float,
                 backend: str = "torch") -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, norm_eps)
        self.attn = CausalWindowAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, window_size=window_size,
                                          eps=norm_eps, backend=backend)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = RMSNorm(dim, norm_eps)
        self.ff = FeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))
        self.fp8 = False

    def new_cache(self) -> WindowCache:
        return self.attn.new_cache()

    def bind_regions(self, regions) -> None:
        """上游用来绑定 torch.compile 版本；纯 torch 路径不做编译，保持 eager。"""
        return None

    def enable_fp8(self) -> None:
        raise ImportError("BSAI LiveVAE-H3: 本机未启用 FP8 (Transformer Engine)")

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int],
                cache: WindowCache) -> torch.Tensor:
        attn_out = self.attn.forward(self._norm(x), rope, grid, cache)
        gate, out = self.ff.net[0].proj, self.ff.net[2]
        return _block_tail(x, attn_out, self.scale1, self.norm2.weight, self.norm2.eps,
                           gate.weight, gate.bias, out.weight, out.bias, self.scale2)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return _norm(x, self.norm1.weight, self.norm1.eps)