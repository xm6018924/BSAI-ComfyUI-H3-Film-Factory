"""BSAI H3 残差预测块缓存（Residual-Prediction Block Cache）

把 B 站「MinMaxH3 3.2 倍加速 · 残差预测 + 参考缓存」那一类块级缓存思路，直接
落到电影工厂自己的采样路径里，不依赖任何外部插件：

* 残差预测（本文件）：每个去噪步只跑前面 ``warm`` 个 DiT block，尾部 block 的
  贡献用上一步保存的残差 ``residual = h_full - h_k`` 补回来。命中缓存步时，
  尾部 block 完全跳过，只保留 final_layer + PDD head 的输出投影。
* 参考缓存（电影工厂 ref_cache 开关）：参考图 VAE latent 复用，跨 CLIP / 跨轮
  不重复编码。

实现方式：ComfyUI 的 ``comfy/ldm/minimax/model.py`` 目前只有一个整段的
``_run_blocks()``，无法「只跑前 k 个 block」。本模块在运行时给
``MiniMaxH3Model._run_blocks`` 加一个可回落的分段包装：
  * 支持 ``start`` / ``end`` 局部区间（复制核心循环，不修改磁盘上的核心文件）；
  * 支持 ``("block_loop", 0)`` patch 点，把整段块循环交给本缓存接管。
全部是运行时 monkeypatch，重启即恢复原状，绝不改写 ComfyUI 核心文件。

质量保护
--------
* 第一步、每一步的 ``mcs`` 次连续命中之后强制完整步，误差不累积；
* 只在调度窗口 ``start_percent ~ end_percent`` 内允许命中，首尾步永远完整；
* sigma 相邻差必须小于阈值才允许命中；
* 打开 ``seamless_tiling``（环形平铺）时自动退回完整计算，避免布局不一致；
* 任何异常（核心签名变化、布局未知）都整体回落到完整计算，不会让渲染失败。
"""

from __future__ import annotations

import builtins as _builtins

import torch

PRED_CACHE_KEY = "bsai_h3_pred_cache"
_HOOK_KEY = ("block_loop", 0)

# v2.161: 进程级「空间分块 tile 段」计数器。spatial_tiles 在 tile forward 内 +1、
# 退出复位(与 TST 跳过开关同一通道, builtins 与模块身份/对象层级全无关)。
# 残差预测块缓存的残差按整帧 hidden 几何保存, 分块下每个 tile 几何不同, 跨 tile
# 复用会在 `h + residual` 处崩 dim0 形状(57340 vs 69172); tile 段内直通完整计算。
_PRED_CACHE_TILE_KEY = "_BSAI_PRED_CACHE_TILE_ACTIVE"


class _RangeUnsupported(RuntimeError):
    """块区间执行在当前上下文不可用（环形平铺 / 核心签名变化）。"""


def _sigma_of(transformer_options):
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        return None
    if isinstance(sigmas, torch.Tensor):
        flat = sigmas.flatten()
        return float(flat[0]) if flat.numel() else None
    if isinstance(sigmas, (list, tuple)):
        return float(sigmas[0]) if sigmas else None
    try:
        return float(sigmas)
    except Exception:
        return None


def _schedule_position(transformer_options, sigma_norm):
    """0..1 的去噪进度：优先用 sampler 传进来的完整 sigma 表定位。"""
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sample_sigmas is None:
        return None, None
    sched = torch.as_tensor(sample_sigmas).flatten().float()
    if sched.numel() < 2:
        return None, None
    total = sched.numel() - 1
    idx = int((sched - float(sigma_norm)).abs().argmin())
    return min(1.0, max(0.0, idx / total)), total


def _stream_key(transformer_options):
    uuids = transformer_options.get("uuids")
    base = tuple(str(v) for v in uuids) if uuids else ("default",)
    cond = transformer_options.get("cond_or_uncond")
    if cond:
        base = base + ("c",) + tuple(int(v) for v in cond)
    return base


class _Stream:
    __slots__ = ("residual", "last_sigma", "scale", "steps", "hits", "fulls", "runs",
                 "skipped", "total_blocks", "consecutive", "printed")

    def __init__(self):
        self.residual = None
        self.last_sigma = None
        self.scale = 1.0
        self.steps = 0
        self.hits = 0
        self.fulls = 0
        self.runs = 0
        self.skipped = 0
        self.total_blocks = 0
        self.consecutive = 0
        self.printed = False

    def clear(self):
        self.residual = None


class BSAIH3PredCache:
    """块循环接管器：决定这一步走 FULL 还是 CACHE，并维护残差。"""

    def __init__(self, threshold=0.12, start_percent=0.08, end_percent=0.92,
                 mcs=2, depth=0.5, device="cpu", verbose=True):
        self.threshold = float(threshold)
        self.start_percent = float(start_percent)
        self.end_percent = float(end_percent)
        self.mcs = int(mcs)
        self.depth = float(depth)
        self.cache_device = str(device or "cpu").lower()
        self.verbose = bool(verbose)
        self.streams: dict[tuple, _Stream] = {}
        self.current = None
        self.snapshot = None
        self.enabled = (self.threshold > 0.0) and (self.mcs > 0) and (0.0 < self.depth < 1.0)

    # ------------------------------------------------------------------ 工具

    def warm_blocks(self, block_count):
        k = int(round(block_count * (1.0 - self.depth)))
        return max(1, min(block_count - 1, k))

    def clone(self):
        return BSAIH3PredCache(self.threshold, self.start_percent, self.end_percent,
                               self.mcs, self.depth, self.cache_device, self.verbose)

    def _to_cache(self, tensor):
        device = "cpu" if self.cache_device == "cpu" else tensor.device
        return tensor.detach().to(device=device, copy=True).contiguous()

    # -------------------------------------------------------------- 块循环钩子

    def __call__(self, args, extra):
        original = extra["original_block"]
        to = args.get("transformer_options") or {}
        block_count = int(args.get("block_count") or 0)

        if (not self.enabled) or block_count < 4 or to.get("seamless_tiling"):
            return {"img": original(args)["img"]}

        # v2.161: 空间分块 tile 段内直通。此时 hidden 几何随 tile 变化, 整帧残差
        # 不可跨 tile 复用; 不存/不读残差, 也不推进步间状态(last_sigma/steps),
        # 退出分块回到整帧时由 sigma 回落判定自动清空 stream。
        if int(getattr(_builtins, _PRED_CACHE_TILE_KEY, 0)) > 0:
            return {"img": original(args)["img"]}

        sigma = _sigma_of(to)
        if sigma is None:
            return {"img": original(args)["img"]}

        stream = self.streams.setdefault(_stream_key(to), _Stream())
        if stream.last_sigma is None or sigma > stream.last_sigma + 1e-6:
            self._finish(stream)
            stream.clear()
            stream.runs += 1
            stream.last_sigma = sigma
            stream.steps = 0
            stream.scale = self._scale(to, sigma)
            stream.consecutive = 0
            return {"img": self._full(stream, args, original, block_count)}

        prev_sigma = stream.last_sigma
        stream.last_sigma = sigma
        stream.steps += 1

        sigma_n = sigma / stream.scale if stream.scale else sigma
        prev_n = prev_sigma / stream.scale if stream.scale else prev_sigma
        pos, _total = _schedule_position(to, sigma)
        k = self.warm_blocks(block_count)
        in_window = (pos is None) or (self.start_percent <= pos <= self.end_percent)
        slow = abs(prev_n - sigma_n) < self.threshold
        can_cache = (in_window and slow and stream.residual is not None
                     and stream.consecutive < self.mcs)

        if can_cache:
            stream.hits += 1
            stream.consecutive += 1
            stream.skipped += block_count - k
            stream.total_blocks += block_count
            if self.verbose:
                print(f"[H3 PredCache] step {stream.steps}: CACHE → 只跑 {k}/{block_count} block "
                      f"(pos={pos if pos is not None else -1:.2f}, Δσ={abs(prev_n - sigma_n):.3f})", flush=True)
            h = original({**args, "start": 0, "end": k})["img"]
            residual = stream.residual.to(device=h.device, dtype=h.dtype)
            if residual.shape[0] != h.shape[0]:
                # 几何漂移(布局/分块变化): 残差过期, 丢弃后本步退回完整计算, 不做 h+residual。
                stream.residual = None
                stream.consecutive = 0
                return {"img": self._full(stream, args, original, block_count)}
            return {"img": h + residual}

        stream.consecutive = 0
        reason = ("首步" if stream.steps == 0 else
                  "窗口外" if not in_window else
                  "Δσ过大" if not slow else "无残差" if stream.residual is None else "MCS 上限")
        if self.verbose:
            print(f"[H3 PredCache] step {stream.steps}: FULL ({reason}, "
                  f"pos={pos if pos is not None else -1:.2f}, Δσ={abs(prev_n - sigma_n):.3f})", flush=True)
        return {"img": self._full(stream, args, original, block_count)}

    # -------------------------------------------------------------- 单步执行

    def _full(self, stream, args, original, block_count):
        block_count = int(block_count)
        self.current = stream
        self.snapshot = None
        h_full = original(args)["img"]
        stream.total_blocks += block_count
        stream.fulls += 1
        if self.snapshot is not None:
            if self.snapshot.shape[0] == h_full.shape[0]:
                residual = h_full - self.snapshot.to(device=h_full.device, dtype=h_full.dtype)
                stream.residual = self._to_cache(residual)
            else:
                # snapshot 几何与当前步不一致(分块/布局漂移): 丢弃过期快照, 不写残差。
                self.snapshot = None
        self.current = None
        self.snapshot = None
        return h_full

    def take_snapshot(self, hidden):
        """由 ("double_block", k) patch 调用：完整步里记下进入尾部块之前的 h。"""
        self.snapshot = hidden.detach().clone()

    def _scale(self, transformer_options, sigma):
        """把原始 timestep（H3 是 sigma*1000）折算回调度单位，阈值因此与量纲无关。"""
        sched = transformer_options.get("sample_sigmas")
        if sched is not None:
            sched = torch.as_tensor(sched).flatten().float()
            if sched.numel():
                first = float(sched[0])
                if abs(first) > 1e-9:
                    return first
        return 1.0

    # ------------------------------------------------------------------ 统计

    def _finish(self, stream):
        if stream.printed or (stream.fulls + stream.hits) <= 0:
            return
        stream.printed = True
        if stream.total_blocks <= 0:
            return
        saved = 100.0 * stream.skipped / stream.total_blocks
        print(f"[H3 PredCache] 残差预测命中 {stream.hits} 个缓存步 / 完整步 {stream.fulls} 个, "
              f"跳过 DiT block {saved:.1f}% "
              f"(depth={self.depth:.2f}, mcs={self.mcs}, thr={self.threshold:.3f})", flush=True)

    def reset(self):
        self.current = None
        self.snapshot = None
        for stream in self.streams.values():
            stream.clear()


class _SnapshotPatch:
    """("double_block", k) patch：完整步在进入第 k 个 block 前抓一份 h。"""

    def __init__(self, cache: BSAIH3PredCache):
        self.cache = cache

    def __call__(self, args, extra):
        cache = self.cache
        if cache.current is not None:
            cache.take_snapshot(args["img"])
        return extra["original_block"](args)


# ---------------------------------------------------------------- 运行时接线


def install_block_loop_support(verbose=True):
    """给 MiniMaxH3Model._run_blocks 加分段执行 + ("block_loop", 0) 钩子。

    幂等：已经装过直接返回 True；任何异常都返回 False，调用方回落原速。
    """
    try:
        from comfy.ldm.minimax import model as _mm
        import comfy.model_prefetch as _prefetch
    except Exception as exc:  # pragma: no cover - 环境缺失
        if verbose:
            print(f"[H3 PredCache] 无法导入 comfy minimax 模型: {type(exc).__name__}: {exc}")
        return False

    cls = getattr(_mm, "MiniMaxH3Model", None)
    orig = getattr(cls, "_run_blocks", None) if cls is not None else None
    if orig is None:
        if verbose:
            print("[H3 PredCache] 当前 ComfyUI 没有 MiniMaxH3Model._run_blocks，跳过")
        return False
    if getattr(orig, "_bsai_block_loop_support", False):
        return True

    rope_table = getattr(_mm, "rope_rotation_table", None)

    def _run_range(self, h, t_emb, mod_segments, layout, transformer_options, start, end):
        """执行 [start, end) 区间的 block（核心循环的等价副本）。"""
        if rope_table is None:
            raise _RangeUnsupported("rope_rotation_table missing")
        device = h.device
        angles = self.rope_freqs(layout.position_ids, device)
        rope_freqs = rope_table(angles, h.dtype)
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        queue = _prefetch.make_prefetch_queue(list(self.blocks[start:end]), device, transformer_options)
        for i in range(start, end):
            block = self.blocks[i]
            _prefetch.prefetch_queue_pop(queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            patch = blocks_replace.get(("double_block", i))
            if patch is not None:
                def block_wrap(a, block=block):
                    return {"img": block(a["img"], a["t_emb"], a["mod_segments"], a["rope_freqs"],
                                         transformer_options=a["transformer_options"],
                                         attention=a.get("attention"))}
                h = patch({"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                           "layout": layout, "transformer_options": transformer_options},
                          {"original_block": block_wrap})["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
        _prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        return h

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options, start=0, end=None):
        boxes = transformer_options.get("patches_replace", {}).get("dit", {})
        hook = boxes.get(_HOOK_KEY)
        if hook is not None and not transformer_options.get("_bsai_block_loop_inner"):
            inner = dict(transformer_options)
            inner["_bsai_block_loop_inner"] = True

            def loop_wrap(a):
                return {"img": _run_blocks(self, a["img"], a["t_emb"], a["mod_segments"], a["layout"],
                                           a["transformer_options"],
                                           int(a.get("start") or 0), a.get("end"))}

            return hook({"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "layout": layout,
                         "transformer_options": inner, "block_count": len(self.blocks)},
                        {"original_block": loop_wrap})["img"]
        if start == 0 and end is None:
            return orig(self, h, t_emb, mod_segments, layout, transformer_options)
        try:
            return _run_range(self, h, t_emb, mod_segments, layout, transformer_options, start, end)
        except _RangeUnsupported:
            raise
        except Exception:
            return orig(self, h, t_emb, mod_segments, layout, transformer_options)

    _run_blocks._bsai_block_loop_support = True
    cls._run_blocks = _run_blocks
    if verbose:
        print("[H3 PredCache] 已为 MiniMaxH3Model 挂载 block_loop 分段钩子（运行时，不改核心文件）")
    return True


def apply_to_model(model, threshold=0.12, device="cpu", depth=0.5, mcs=2, verbose=True):
    """把残差预测块缓存挂到一个 MODEL(ModelPatcher) 上，失败时原样返回。"""
    try:
        if not install_block_loop_support(verbose=verbose):
            return model
        from comfy.ldm.minimax.model import MiniMaxH3Model  # noqa: F401
        diffusion = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not isinstance(diffusion, MiniMaxH3Model):
            if verbose:
                print("[H3 PredCache] 不是原生 MiniMax H3 模型，跳过")
            return model
        blocks = getattr(diffusion, "blocks", None)
        if not blocks or len(blocks) < 4:
            return model

        options = model.model_options.get("transformer_options", {})
        if PRED_CACHE_KEY in options:
            return model

        cache = BSAIH3PredCache(threshold=threshold, device=device, depth=depth, mcs=mcs, verbose=verbose)
        if not cache.enabled:
            return model

        patched = model.clone()
        k = cache.warm_blocks(len(blocks))
        patched.set_model_patch_replace(cache, "dit", "block_loop", 0)
        patched.set_model_patch_replace(_SnapshotPatch(cache), "dit", "double_block", k)
        if verbose:
            print(f"[H3 PredCache] 已启用残差预测块缓存: depth={depth:.2f} → 缓存步只跑前 {k}/{len(blocks)} 个 block, "
                  f"mcs={mcs}, sigma阈值={threshold:.3f}, 残差驻留={device}", flush=True)
        return patched
    except Exception as exc:
        print(f"[H3 PredCache] 启用失败，回落原速: {type(exc).__name__}: {exc}", flush=True)
        return model
