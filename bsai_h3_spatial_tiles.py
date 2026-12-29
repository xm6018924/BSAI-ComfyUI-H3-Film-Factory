# BSAI-H3 分块二采（spatial tiling）模块
# 代码移植自 ComfyUI_MiniMaxH3_Director/director/spatial_tiled_sampling.py
# 原作者: Copyright 2026 ComfyUI-Bernini Contributors, Apache License 2.0 (见 Director LICENSE).
# 本文件按 Apache-2.0 第4节保留版权与许可声明, 仅做文件名/导入路径调整, 未改算法.
# 用途: 供 Film-Factory extender.py 的"分块二采"开关调用 wrap_sampler_spatial_tiles().

"""Optional spatial tiling for Director refine sampling.

Cuts the video latent along the long spatial axis, keeps audio whole, and
blends overlapping tile predictions inside each model call so the outer
sampler (Euler / res_multistep / …) still steps a single shared canvas.

Off by default. When disabled the caller never wraps the sampler, so the
path matches the previous full-frame sample.
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

try:  # v14.377: 中断检查用; 单独导入本模块做单测时允许缺失
    import comfy.model_management as _mm_interrupt
except Exception:  # pragma: no cover
    _mm_interrupt = None

# v14.379 (2026-11-12): 进程级 TST 跳过开关的兜底查找（见 vendor/selflift_tst/h3_tst.py）。
# v14.377 只查 model_k._bsai_tst_state —— 实测拿不到: model_k 是 BaseModel 外层,
# state 挂在被 patch 的内层 MiniMaxH3Model 上, 于是 skip 从未置位, 二采仍在每个 tile
# 每层每个 attention 里白跑 eigvalsh (py-spy 栈顶 _spectral_tension, GPU 100%/96W)。
# 第二次实机(10:16)又被证明: 模块级开关也打不通 —— extender 用 importlib 按文件把
# h3_tst 载成 "bsai_selflift_tst", 且**不登记 sys.modules**, 宿主按模块名扫不到。
# 因此主通道改成 builtins 上的进程级计数器(与模块身份、对象层级全部无关), 模块
# push/pop 只作为附带的记账。
import builtins as _builtins
import os as _os
import sys as _sys

_TST_SKIP_KEY = "_BSAI_TST_TILE_SKIP"

# v2.161: 进程级计数器, 标记当前处于空间分块 tile forward 段。供 PredCache 残差
# 预测块缓存识别并直通(残差按整帧几何缓存, 跨 tile 复用会崩 dim0 形状)。
_PRED_CACHE_TILE_KEY = "_BSAI_PRED_CACHE_TILE_ACTIVE"

# v14.396: 默认仍在 tile forward 内暂停 SelfLift TST(与 v14.380 一致, 规避谱分解
# 主机烧穿)。设 BSAI_H3_TST_IN_TILES=1/true/on 可保留 TST 在分块二采内生效, 用于
# A/B 验证「恢复临时一致性校正」是否缓解成片帧间闪烁; 该路径未经实机性能验证,
# 默认关闭, 不要在默认档打开。
_TST_IN_TILES = str(_os.environ.get("BSAI_H3_TST_IN_TILES", "0")).strip().lower() in (
    "1", "true", "on", "yes")


def _find_tst_module():
    """在已加载的模块里找 h3_tst（可能按文件加载、名字也不带 h3_tst 后缀）。

    只认「文件是 h3_tst.py 或名字带 h3_tst」的模块: 全量按属性扫描会误中
    torch.ops 这类惰性命名空间(它对任意属性名都 hasattr 为真)。
    """
    for _name in ("h3_tst", "bsai_selflift_tst", "vendor.selflift_tst.h3_tst"):
        _m = _sys.modules.get(_name)
        if _m is not None and hasattr(_m, "push_tile_skip"):
            return _m
    for _name, _m in list(_sys.modules.items()):
        try:
            _f = getattr(_m, "__file__", "") or ""
        except Exception:
            _f = ""
        if not (_f.endswith("h3_tst.py") or "h3_tst" in str(_name).lower()):
            continue
        if callable(getattr(_m, "push_tile_skip", None)) and callable(
                getattr(_m, "pop_tile_skip", None)):
            return _m
    return None


def _find_tst_state(*objs):
    """沿 BaseModel -> cfg -> 内层扩散模型的链条找 TST state（哪一层挂都认）。"""
    for _o in objs:
        if _o is None:
            continue
        for _attr in ("_bsai_tst_state", "model", "inner_model"):
            try:
                _v = getattr(_o, _attr, None)
            except Exception:
                _v = None
            if _attr == "_bsai_tst_state":
                if isinstance(_v, dict):
                    return _v
            elif _v is not None and _v is not _o:
                _hit = _find_tst_state(_v)
                if _hit is not None:
                    return _hit
    return None

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.spatial_tiles")

VAE_SPATIAL = 16
# Long-side pixel size at or below this skips tiling (same 16× latent grid as H3).
MAX_PIXELS_NO_TILE = 384
# H3 patchify 是 (1, 2, 2): latent 高宽必须是偶数, 否则 _pad_even_hw 会 replicate
# 复制末行补成偶数。块高对齐到该网格, 分块裁剪就是原始 latent 的干净切片。
PATCH_SPATIAL = 2


def clamp_n_tiles(raw: Any) -> int:
    try:
        n = int(raw if raw is not None else 2)
    except (TypeError, ValueError):
        n = 2
    return max(1, min(16, n))


def clamp_tile_overlap(raw: Any) -> int:
    try:
        n = int(raw if raw is not None else 128)
    except (TypeError, ValueError):
        n = 128
    return max(0, min(2048, n))


def compute_tile_starts(total: int, n_tiles: int, overlap: int) -> tuple[list[int], int]:
    if n_tiles <= 1:
        return [0], int(total)
    stride = int(round(total / n_tiles))
    tile_size = stride + 2 * overlap
    starts: list[int] = []
    for i in range(n_tiles):
        starts.append(max(0, i * stride - overlap))
    dedup: list[int] = []
    for start in starts:
        if not dedup or start > dedup[-1]:
            dedup.append(start)
    return dedup, tile_size


def _raised_cosine_1d(length: int, ov_left: int, ov_right: int, *, dtype, device) -> torch.Tensor:
    w = torch.ones(length, dtype=dtype, device=device)
    if ov_left > 0:
        n = min(ov_left, length // 2 + 1)
        if n > 0:
            t = torch.linspace(0, 1, n + 1, dtype=dtype, device=device)[:-1]
            fade = 0.5 - 0.5 * torch.cos(t * math.pi)
            w[:n] = torch.minimum(w[:n], fade)
    if ov_right > 0:
        n = min(ov_right, length // 2 + 1)
        if n > 0:
            t = torch.linspace(0, 1, n + 1, dtype=dtype, device=device)[:-1]
            fade = 0.5 - 0.5 * torch.cos((1.0 - t) * math.pi)
            w[-n:] = torch.minimum(w[-n:], fade)
    return w


def _overlap_latent(overlap_pixels: int) -> int:
    overlap_pixels = max(0, int(overlap_pixels))
    units = int(round(overlap_pixels / float(VAE_SPATIAL)))
    if overlap_pixels > 0 and units == 0:
        return 1
    return units


def _crop_spatial_5d(tensor: torch.Tensor, axis: str, start: int, end: int) -> torch.Tensor:
    if axis == "H":
        return tensor[:, :, :, start:end, :].contiguous()
    return tensor[:, :, :, :, start:end].contiguous()


def _pad_even_hw(video: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    pad_h = (-int(video.shape[-2])) % 2
    pad_w = (-int(video.shape[-1])) % 2
    if pad_h or pad_w:
        video = F.pad(video, (0, pad_w, 0, pad_h, 0, 0), mode="replicate")
    return video, pad_h, pad_w


def _unpad_hw(video: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    if pad_h:
        video = video[:, :, :, : video.shape[-2] - pad_h, :]
    if pad_w:
        video = video[:, :, :, :, : video.shape[-1] - pad_w]
    return video


def _crop_packed(packed, full_shapes, axis: str, start: int, end: int):
    import comfy.utils

    if packed is None:
        return None, full_shapes, (0, 0)
    streams = list(comfy.utils.unpack_latents(packed, full_shapes))
    video = streams[0]
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        return packed, full_shapes, (0, 0)
    cropped = _crop_spatial_5d(video, axis, start, end)
    cropped, pad_h, pad_w = _pad_even_hw(cropped)
    streams[0] = cropped
    packed_out, tile_shapes = comfy.utils.pack_latents(streams)
    return packed_out, tile_shapes, (pad_h, pad_w)


def _crop_matching_video(tensor, full_h: int, full_w: int, axis: str, start: int, end: int):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 5:
        return tensor
    if int(tensor.shape[-2]) != int(full_h) or int(tensor.shape[-1]) != int(full_w):
        return tensor
    cropped = _crop_spatial_5d(tensor, axis, start, end)
    cropped, _, _ = _pad_even_hw(cropped)
    return cropped


def _iter_payloads(cfg_guider):
    conds = getattr(cfg_guider, "conds", None) or {}
    for group in conds.values():
        if not group:
            continue
        for cond in group:
            if not isinstance(cond, dict):
                continue
            model_conds = cond.get("model_conds") or {}
            yield model_conds


def _rebuild_layout(payload: dict, latent_t: int, tile_h: int, tile_w: int, audio_t: int):
    from comfy.ldm.minimax.model import PackedLayout

    old = payload.get("layout")
    text_len = 0
    signature = getattr(old, "signature", None) if old is not None else None
    if signature:
        text_len = int(signature[0])
    elif old is not None and getattr(old, "segments", None):
        start, stop, kind = old.segments[0]
        if kind == "text":
            text_len = int(stop - start)
    kwargs: dict[str, Any] = {
        "keyframes": payload.get("keyframes"),
        "refs": payload.get("refs"),
    }
    try:
        params = inspect.signature(PackedLayout.__init__).parameters
        if "frame_count" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            kwargs["frame_count"] = payload.get("frame_count")
    except (TypeError, ValueError):
        pass
    args = (text_len, int(latent_t), int(tile_h), int(tile_w), int(audio_t))
    try:
        return PackedLayout(*args, **kwargs)
    except TypeError:
        kwargs.pop("frame_count", None)
        return PackedLayout(*args, **kwargs)


def _install_tile_payloads(cfg_guider, *, axis: str, start: int, end: int, tile_shapes, full_h: int, full_w: int):
    restorations: list[tuple[Any, str, Any]] = []
    vs = tile_shapes[0]
    tile_h = (int(vs[3]) + 1) // 2 * 2
    tile_w = (int(vs[4]) + 1) // 2 * 2
    latent_t = int(vs[2])
    audio_t = int(tile_shapes[1][-1]) if len(tile_shapes) > 1 else 0

    for model_conds in _iter_payloads(cfg_guider):
        shape_cond = model_conds.get("latent_shapes")
        if shape_cond is not None and hasattr(shape_cond, "cond"):
            restorations.append((shape_cond, "cond", shape_cond.cond))
            shape_cond.cond = tile_shapes

        # denoise_mask 在 process_conds 时按全幅一次性编码进 cond (model_base extra_conds),
        # tile forward 必须同步裁剪, 否则 model.py out[0](tile W) * mask(full W) 维度不匹配。
        # audio_denoise_mask 不随空间分块裁剪(audio 流整段保留), 无需处理。
        mask_cond = model_conds.get("denoise_mask")
        mask_val = getattr(mask_cond, "cond", None) if mask_cond is not None else None
        if isinstance(mask_val, torch.Tensor) and mask_val.ndim == 5:
            restorations.append((mask_cond, "cond", mask_val))
            mask_cond.cond = _crop_matching_video(mask_val, full_h, full_w, axis, start, end)

        payload_cond = model_conds.get("minimax_payload")
        payload = getattr(payload_cond, "cond", None) if payload_cond is not None else None
        if not isinstance(payload, dict):
            continue
        restorations.append((payload_cond, "cond", payload))
        new_payload = dict(payload)
        keyframes = []
        for item in list(payload.get("keyframes") or []):
            copied = dict(item)
            kf_latent = item.get("latent")
            if isinstance(kf_latent, torch.Tensor) and kf_latent.ndim == 5:
                # v1.71: keyframes(motion context) latent 尺寸必须与目标 tile 对齐。
                # _crop_matching_video 尺寸不匹配时原样返回(1X context 60x34),
                # 但 _rebuild_layout 按 tile(2X) grid 算 keyframes 行数, latent 仍 1X 时
                # model.py:706 all_video_rows[~img_update] = cond_video_rows 行数不齐
                # (clip=1 实测 14544=24*606(2X grid) vs 11280=24*470(1X grid), 差 3264),
                # 二采整体回退一采结果。
                # v1.72: 空间语义修正 —— 先放大到全幅(与目标同尺寸), 再按 tile 裁剪,
                # 保证每个 tile 看到正确的空间区域(而非全幅压缩)。
                if (
                    int(kf_latent.shape[-2]) != int(full_h)
                    or int(kf_latent.shape[-1]) != int(full_w)
                ):
                    kf_latent = torch.nn.functional.interpolate(
                        kf_latent,
                        size=(int(kf_latent.shape[2]), int(full_h), int(full_w)),
                        mode="trilinear",
                        align_corners=False,
                    )
                kf_latent = _crop_matching_video(
                    kf_latent, full_h, full_w, axis, start, end
                )
                if (
                    int(kf_latent.shape[-2]) != int(tile_h)
                    or int(kf_latent.shape[-1]) != int(tile_w)
                ):
                    kf_latent = torch.nn.functional.interpolate(
                        kf_latent,
                        size=(int(kf_latent.shape[2]), int(tile_h), int(tile_w)),
                        mode="trilinear",
                        align_corners=False,
                    )
                copied["latent"] = kf_latent
            keyframes.append(copied)
        if keyframes:
            new_payload["keyframes"] = keyframes
        # v1.63: cond_video_latents 与 refs 同源(同尺寸), refs 段行数基于原始尺寸;
        # 若此处裁剪 cond_video_latents 而 refs 不裁剪, model.py:706 的
        # all_video_rows[~img_update] = cond_video_rows 会 shape mismatch(11280 vs 10860).
        # 修复: 保持全量, 分块只省 video 目标行. (cond_video 即 refs 的 patchify 输入)
        # v1.71: cond_video_latents 必须与裁剪/resize 后的 keyframes 对齐。
        # model.py _cond_video_rows 逐 latent patchify(按 latent 自身尺寸),
        # 与 PackedLayout 的 ~img_update 行数必须一致。顺序保持与
        # comfy/model_base.py extra_conds 拼接一致(keyframes latents + refs latents)。
        cvl_new = []
        for kf in new_payload.get("keyframes") or []:
            if kf.get("latent") is not None:
                cvl_new.append(kf["latent"])
        for r in payload.get("refs") or []:
            if "latent" in r:
                cvl_new.append(r["latent"])
        if cvl_new:
            new_payload["cond_video_latents"] = cvl_new
        new_payload["layout"] = _rebuild_layout(new_payload, latent_t, tile_h, tile_w, audio_t)
        payload_cond.cond = new_payload
    return restorations


def _restore_payloads(restorations: list[tuple[Any, str, Any]]) -> None:
    for obj, attr, value in restorations:
        setattr(obj, attr, value)


def _plan_regions(video_shape, n_tiles: int, overlap_pixels: int):
    _b, _c, _t, height, width = video_shape
    axis = "H" if int(height) >= int(width) else "W"
    axis_size = int(height if axis == "H" else width)
    max_latent = max(1, int(round(MAX_PIXELS_NO_TILE / float(VAE_SPATIAL))))
    if axis_size <= max_latent or n_tiles <= 1:
        return None
    overlap = _overlap_latent(overlap_pixels)
    starts, tile_size = compute_tile_starts(axis_size, n_tiles, overlap)
    if len(starts) <= 1:
        return None
    if tile_size >= axis_size * 0.9:
        log.warning(
            "spatial tiles: single tile %s is ~full axis %s (overlap %spx); little VRAM saved",
            tile_size,
            axis_size,
            overlap_pixels,
        )
    ranges = []
    for idx, ax_start in enumerate(starts):
        ax_end = min(ax_start + tile_size, axis_size)
        if idx == 0:
            ax_start = 0
        elif ax_start % PATCH_SPATIAL:
            # 起点前移 1 行(而非后移): 只多覆盖 1 行, 由重叠区吸收, 不会留缝。
            ax_start -= ax_start % PATCH_SPATIAL
        if idx == len(starts) - 1:
            ax_end = axis_size
        elif ax_end % PATCH_SPATIAL:
            ax_end = min(axis_size, ax_end + PATCH_SPATIAL - ax_end % PATCH_SPATIAL)
        ranges.append((ax_start, ax_end))
    regions = []
    for idx, (ax_start, ax_end) in enumerate(ranges):
        actual = ax_end - ax_start
        ov_left = 0
        ov_right = 0
        if idx > 0:
            prev_end = ranges[idx - 1][1]
            ov_left = min(actual, max(0, min(prev_end, ax_end) - ax_start))
        if idx < len(ranges) - 1:
            next_start = ranges[idx + 1][0]
            ov_right = min(actual, max(0, ax_end - max(ax_start, next_start)))
        regions.append((ax_start, ax_end, ov_left, ov_right))
    return {
        "axis": axis,
        "axis_size": axis_size,
        "tile_size": tile_size,
        "overlap_pixels": overlap_pixels,
        "overlap_latent": overlap,
        "n_tiles": len(starts),
        "regions": regions,
    }


def _invoke_model(model_k, x, sigma, denoise_mask, call_kw: dict):
    kwargs = {key: value for key, value in call_kw.items() if value is not None}
    # v1.96: 分块二采时模型按 DynamicVRAM staged 调度(大部分权重 offload),
    # tile forward 前强制同步, 消除异步 paging 搬运与 in-place modulation
    # (model.py _mod_scale_shift) 的竞态 —— 否则偶发 Fatal Python error: Aborted。
    if x.is_cuda and getattr(model_k, "_tiled_active", False):
        torch.cuda.synchronize()
    return type(model_k).__call__(model_k, x, sigma, denoise_mask, **kwargs)


# ---------------------------------------------------------------- v2.289
# 分块二采 × 按步预测缓存 = 互斥。
#
# 2026-12-27 17:45 真机（085 档61 第 2 条）：
#   tile 9/9 用时 31.2s（第 1 步 9 块全过）→ 第 2 步 tile 1/9 →
#   nodes_easycache.observe → `dx = x2 - x1`
#   RuntimeError: The size of tensor a (22) must match the size of tensor b (20) at dim 4
# 根因：LiteCa / ForecastCache / EasyCache 这类「按 step 复用预测」的补丁把
# **上一个 tile** 的 x 记成本 step 的 x（末块宽 20，下一轮首块宽 22），形状对不上。
# 形状恰好相同时更糟：缓存会把上一块的预测当本步结果，静默把 tile 2 画成 tile 1。
# 因此分块期间必须把这些补丁整层摘掉（只摘 DIFFUSION_MODEL / PREDICT_NOISE /
# CALC_COND_BATCH / APPLY_MODEL 这一层，outer_sample 与 sampler_sample 留着 ——
# 它们一次采样只进一次，不随 tile 变形状），tile 循环结束立刻复位。
_CACHE_HINT_KEYS_289 = (
    "easycache", "lazycache", "forecast_cache", "forecastcache", "liteca",
    "teacache", "cachedit", "cache_dit", "blockcache", "magcache",
)
# v2.290 (2026-12-27 18:08 真机 TDR): 只摘「无 forward hook 的纯包装层」缓存。
# 实测教训: 把 LiteCa 的 50 条 patches_replace["dit"] block patch 摘掉、而它注册在
# 各 block 上的 register_forward_hook 仍在跑 → 补丁与钩子不再配套 → GPU 非法访问,
# 驱动直接 TDR(nvlddmkm 事件 153, 进程 -1 退出、无 Python 栈)。而 17:45 那次真正的
# 22 vs 20 崩溃来自 ForecastCache(纯 wrapper, 无 hook)。所以: 只动 wrappers, 不动
# patches_replace; LiteCa 在 2 步二采上本来就 0 跳过(全 full), 不需要摘。
_CACHE_STRIP_ONLY_KEYS_290 = (
    "forecast_cache", "forecastcache", "lazycache", "easycache",
    "teacache", "cachedit", "cache_dit", "blockcache", "magcache",
)


def _is_plain_cache_key_290(key) -> bool:
    low = str(key).lower()
    return any(h in low for h in _CACHE_STRIP_ONLY_KEYS_290)


def _is_plain_cache_obj_290(obj) -> bool:
    fn = getattr(obj, "func", obj)
    tag = f"{getattr(fn, '__module__', '')} {getattr(fn, '__qualname__', '')} {fn!r}".lower()
    return any(h in tag for h in _CACHE_STRIP_ONLY_KEYS_290)


def _is_cache_key_289(key) -> bool:
    low = str(key).lower()
    return any(h in low for h in _CACHE_HINT_KEYS_289)


def _is_cache_obj_289(obj) -> bool:
    fn = getattr(obj, "func", obj)
    tag = f"{getattr(fn, '__module__', '')} {getattr(fn, '__qualname__', '')} {fn!r}".lower()
    return any(h in tag for h in _CACHE_HINT_KEYS_289)


def _strip_step_caches_289(model_k):
    """v2.291: 退化为空操作。

    历史：v2.289 在这里逐 forward 摘 wrappers，会在采样中途留下「包装器还在、
    状态被删」的半截状态（真机 KeyError 'forecast_cache'）。现在统一由
    `strip_step_caches_for_sample` 在建 guider 前把持有者置成「每步整算」，
    这里不再动任何字典，只保留调用点为将来留钩子。
    """
    return []


def _restore_step_caches_289(saved):
    for container, key, val in reversed(saved or []):
        try:
            container[key] = val
        except Exception:
            pass


_CACHE291_PATCHED = []
_CACHE291_CLASS = []   # [(class, attr, 原值或None)]
# v2.293: 分块二采要摘的「按步预测」缓存族（持有者键 + 同名包装器键都按这个匹配）
_CACHE291_HINT_KEYS = ("forecast_cache", "forecastcache", "easycache",
                       "lazycache", "teacache", "cache_dit", "blockcache", "magcache")


def _patch_forecast_class_291():
    """在**类**上关掉 ForecastCacheHolder 的按步预测/观察。

    为什么必须打到类：真机取证显示 `forecast_forward_wrapper` 读的是
    `transformer_options["forecast_cache"]`，而分块代理内部那份 model_options
    与外面不是同一个字典 —— 逐个实例打会漏。类级打则任何实例都生效。
    2 步二采上该缓存收益≈0（每步都要真算），关掉只丢预测不能丢正确性。
    """
    if _CACHE291_CLASS:
        return 0
    n = 0
    try:
        import comfy_extras.nodes_easycache as _ec
    except Exception as exc:
        print(f"[H3 Extender] v2.292 载入 easycache 失败(跳过类级关缓存): "
              f"{type(exc).__name__}: {exc}", flush=True)
        return 0
    for cname in ("ForecastCacheHolder", "EasyCacheHolder", "LazyCacheHolder"):
        cls = getattr(_ec, cname, None)
        if not isinstance(cls, type):
            continue
        patched = False
        for attr in ("observe", "is_full_step", "is_fresh"):
            orig = cls.__dict__.get(attr)
            if orig is None:
                continue
            try:
                if attr == "observe":
                    setattr(cls, attr, lambda self, *a, **k: None)
                else:
                    setattr(cls, attr, lambda self, *a, **k: True)
                _CACHE291_CLASS.append((cls, attr, orig))
                patched = True
            except Exception:
                pass
        if patched:
            n += 1
    return n


def _unpatch_forecast_class_291():
    while _CACHE291_CLASS:
        cls, attr, orig = _CACHE291_CLASS.pop()
        try:
            setattr(cls, attr, orig)
        except Exception:
            pass


def _disable_step_cache_291(cache):
    """把按步预测缓存的**实例**改成「每步整算 + 不记观察」，就地打，不换对象。

    为什么必须打实例：ForecastCache 的包装器读的是 `transformer_options`
    里的持有者；而分块代理会另建一份 model_options，换字典里的对象并不保证
    分块内部看到的是同一个 —— 真机两轮取证（KeyError → 形状 22vs20）都指向
    「持有的还是原始对象」。就地打实例则任何持有路径都生效。
    """
    if cache is None or getattr(cache, "_bsai_off_291", False):
        return False
    had = {k: (k in cache.__dict__, cache.__dict__.get(k))
           for k in ("is_full_step", "is_fresh", "observe")}
    try:
        cache.is_full_step = lambda *a, **k: True   # 永不走预测分支
        cache.is_fresh = lambda *a, **k: True
        cache.observe = lambda *a, **k: None        # 不记历史 → 形状永不参与比较
    except Exception:
        return False
    try:
        setattr(cache, "_bsai_off_291", True)
    except Exception:
        pass
    _CACHE291_PATCHED.append((cache, had))
    return True


def restore_step_caches_291():
    """把被 v2.292 就地打掉的缓存实例/类还原（二采结束后调用，让后续 clip 恢复加速）。"""
    _unpatch_forecast_class_291()
    n = 0
    while _CACHE291_PATCHED:
        cache, had = _CACHE291_PATCHED.pop()
        for k, (existed, orig) in had.items():
            try:
                if existed:
                    cache.__dict__[k] = orig
                else:
                    cache.__dict__.pop(k, None)
            except Exception:
                pass
        try:
            cache.__dict__.pop("_bsai_off_291", None)
        except Exception:
            pass
        n += 1
    return n


def strip_step_caches_for_sample(model):
    """v2.292: 分块二采期间关掉「按步预测复用」——只就地打缓存实例，不删任何补丁。

    三代教训（都是真机取证）：
      v2.289 摘 patches_replace["dit"] → LiteCa block patch 没了而 forward hook
             还在 → GPU 非法访问 → 驱动 TDR（进程 -1，无 Python 栈）。
      v2.290 摘 wrappers + 弹 transformer_options["forecast_cache"] →
             包装器仍在跑 → KeyError 'forecast_cache'，二采整段回退。
      v2.291 换字典里的持有者为浅拷贝 → 分块内部仍拿到原对象 →
             observe 里 x2-x1 形状不符（22 vs 20），二采整段回退。
      v2.292(本版) 直接就地打原对象的方法：is_full_step 恒 True、observe 空操作。
             块与块之间不再有跨形状的预测/比较，LiteCa 与其它补丁一个不动。
    返回 (model, 说明)。
    """
    hits = []
    try:
        cn = _patch_forecast_class_291()
        if cn:
            hits.append(f"类级关预测({cn} 类)")
        m = model.clone()
        base = dict(getattr(m, "model_options", None) or {})
        options = dict(base.get("transformer_options") or {})
        # ① 持有者键：forecast_cache / easycache / lazycache / teacache …
        for key in list(options.keys()):
            low = str(key).lower()
            if any(h in low for h in _CACHE291_HINT_KEYS) and not isinstance(options.get(key), dict):
                if "patches" in low:
                    continue
                options.pop(key, None)
                hits.append(f"state:{key}")
        # ② 每个持有者都对应一个 sampler/predict 包装器：**必须一起摘**，
        #    否则包装器还在而状态没了（真机 KeyError 'forecast_cache'）。
        #    位置是 ModelPatcher 的 `m.wrappers`（wtype → {key: wrapper}），
        #    不是 transformer_options["wrappers"] —— 后者是运行时拼接出来的。
        wrappers = getattr(m, "wrappers", None)
        if isinstance(wrappers, dict):
            new_wrappers = {}
            for wtype, keyed in wrappers.items():
                if isinstance(keyed, dict):
                    kept = {}
                    for wk, wv in keyed.items():
                        if any(h in str(wk).lower() for h in _CACHE291_HINT_KEYS):
                            hits.append(f"wrap:{wtype}:{wk}")
                        else:
                            kept[wk] = wv
                    new_wrappers[wtype] = kept
                else:
                    new_wrappers[wtype] = keyed
            m.wrappers = new_wrappers
        base["transformer_options"] = options
        m.model_options = base
    except Exception as exc:
        print(f"[H3 Extender] v2.293 关闭按步缓存出错(按原 model 继续): "
              f"{type(exc).__name__}: {exc}", flush=True)
        return model, ""
    return m, ", ".join(hits)


def _resolve_blocks(obj, depth=6):
    """沿 diffusion_model / model / inner_model 链找到带 blocks[*].attn 的扩散模型。"""
    seen = set()

    def walk(o, d):
        if o is None or d < 0 or id(o) in seen:
            return None
        seen.add(id(o))
        blocks = getattr(o, "blocks", None)
        try:
            # ModuleList 不是 list/tuple, 统一按「可索引且非空」判断
            if blocks is not None and len(blocks) > 0 and hasattr(blocks[0], "attn"):
                return o
        except Exception:
            pass
        for attr in ("diffusion_model", "model", "inner_model"):
            try:
                child = getattr(o, attr, None)
            except Exception:
                child = None
            if child is not None and child is not o:
                hit = walk(child, d - 1)
                if hit is not None:
                    return hit
        return None

    return walk(obj, depth)


def _reside_attn_norms(model_k, device):
    """v14.417: 把每个 block 的 attn.q_norm / k_norm 参数常驻计算设备。

    KJNodes 的 minimax_attn_lowmem_forward 每次 attention 都要
    mm.cast_to(self.q_norm.weight, device=device)。权重留在 CPU 时这一步是
    **阻塞式** H2D（comfy/model_management.py:1598 的 r.copy_(weight,
    non_blocking=False)），等于每个 block 都把 GPU 流水线整体排空一次：
    本机 py-spy 20Hz × 30s 采样 599/600 次落在这一句上。
    norm 权重只有 head_dim 量级（每块几十 KB），搬上卡常驻后 cast_to 命中
    「device 已相同」的早返回分支，阻塞拷贝与流水线排空一起消失。
    数学完全不变（同一份权重、同一 dtype）。
    """
    if device is None:
        return 0
    dm = _resolve_blocks(model_k)
    if dm is None:
        return 0
    moved = 0
    for blk in getattr(dm, "blocks", []) or []:
        attn = getattr(blk, "attn", None)
        if attn is None:
            continue
        for norm_name in ("q_norm", "k_norm"):
            norm = getattr(attn, norm_name, None)
            if norm is None:
                continue
            for p_name in ("weight", "bias"):
                p = getattr(norm, p_name, None)
                if not isinstance(p, torch.Tensor):
                    continue
                # device 无 index 时(如 torch.device("cuda"))与 cuda:0 不算相等,
                # 这里按 type(+index) 比较, 避免每次 forward 重复搬同一份权重
                if p.device == device or (device.index is None and p.device.type == device.type):
                    continue
                try:
                    with torch.no_grad():
                        new = p.detach().to(device)
                        if isinstance(p, torch.nn.Parameter):
                            setattr(norm, p_name,
                                    torch.nn.Parameter(new, requires_grad=False))
                        else:
                            setattr(norm, p_name, new)
                    moved += 1
                except Exception:
                    continue
    return moved


def _tiled_model_call(
    model_k,
    x,
    sigma,
    *,
    denoise_mask=None,
    model_options=None,
    seed=None,
    n_tiles: int,
    overlap_pixels: int,
    **kwargs,
):
    import comfy.utils

    cfg = getattr(model_k, "inner_model", None)
    base = getattr(cfg, "inner_model", None) if cfg is not None else None
    full_shapes = getattr(base, "latent_shapes", None) if base is not None else None
    # v2.287 (2026-12-27, 085 档61): 块形状**必须**用 base.latent_shapes —— 它与本次
    # forward 的 x 元素数是严格对应的(实测 809,280 = 24x4x68x120 + 音频 32x2x405,
    # 即二采预热 dummy; 真步 14,126,400 = 24x72x68x120 + 音频)。
    # 教训: 曾把 x.unbind()/.shape 当成逐流形状去覆盖它 —— x 是扁平打包张量
    # ((1, 14126400)), 覆盖后 unpack_latents 只解出一维视频, 走到下方 ndim!=5 分支
    # 静默直通整帧, 587K tokens → 循环 OOM。此处只做一致性校验并出声, 不覆盖。
    try:
        if isinstance(x, torch.Tensor) and full_shapes:
            _sum_sh = 1
            _sum_sh = int(sum(int(torch.tensor(s).prod().item()) for s in full_shapes))
            if _sum_sh != int(x.numel()):
                print(f"[H3 Extender] v2.287 警告: latent_shapes 元素数 {_sum_sh:,} 与本次输入 "
                      f"{int(x.numel()):,} 不一致, 分块布局可能错位(请连同本条上报)", flush=True)
    except Exception:
        pass
    call_kw = dict(kwargs)
    if model_options is not None:
        call_kw["model_options"] = model_options
    if seed is not None:
        call_kw["seed"] = seed

    if not full_shapes or not isinstance(x, torch.Tensor):
        # v2.285 (2026-12-27): 静默直通会让「分块二采」变成纯日志(085 真机: 宣称
        # 2 块, 实跑整帧 587K → 权重换页硬撑 → 出片 32px 色块)。这里必须出声,
        # 且用 print 而不是 log.info(ComfyUI 以 --verbose WARNING 启动会过滤 info)。
        print(f"[H3 Extender] v2.285 分块二采跳过(直通整帧): full_shapes="
              f"{'有' if full_shapes else '无'}, x_type={type(x).__name__} —— "
              f"整帧采样若权重装不下会退化成换页硬跑，画质不可信", flush=True)
        return _invoke_model(model_k, x, sigma, denoise_mask, call_kw)

    streams = list(comfy.utils.unpack_latents(x, full_shapes))
    _prev_tiled = getattr(model_k, "_tiled_active", False)
    model_k._tiled_active = True
    video = streams[0]
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        # v2.287: 这里以前是静默直通 —— 一旦布局解错就变成整帧 587K tokens 硬跑
        # (085 真机 15:30 就踩到这个, 循环 OOM on lora qkv_proj)。必须出声。
        print(f"[H3 Extender] v2.287 分块二采放弃(布局非 5D): video_type="
              f"{type(video).__name__} ndim={getattr(video, 'ndim', '?')} "
              f"shapes={list(full_shapes) if full_shapes else '无'} —— 退回整帧前向, 可能 OOM",
              flush=True)
        model_k._tiled_active = _prev_tiled
        return _invoke_model(model_k, x, sigma, denoise_mask, call_kw)

    plan = getattr(model_k, "_director_spatial_plan", None)
    # v2.287: 分块计划绑定 video 形状 —— 形状变了(如 v2.287 修正前的 T=4 错形状)必须重算,
    # 不能沿用上一次的块边界。
    if getattr(model_k, "_director_spatial_plan_shape", None) != tuple(video.shape):
        plan = None
    if plan is None:
        plan = _plan_regions(tuple(video.shape), n_tiles, overlap_pixels)
        model_k._director_spatial_plan = plan
        model_k._director_spatial_plan_shape = tuple(video.shape)
        if plan is None:
            log.info(
                "spatial tiling skipped (axis %dx%d, n_tiles=%s)",
                int(video.shape[-2]),
                int(video.shape[-1]),
                n_tiles,
            )
        else:
            log.info(
                "spatial tiles: axis=%s size=%s n=%s overlap=%spx/%s latent ranges=%s",
                plan["axis"],
                plan["axis_size"],
                plan["n_tiles"],
                plan["overlap_pixels"],
                plan["overlap_latent"],
                [(a, b) for a, b, *_ in plan["regions"]],
            )
    if plan is None:
        # v2.285: 同上, 计划切不出来也必须出声, 不能静默整帧。
        print(f"[H3 Extender] v2.285 分块二采跳过(直通整帧): 切不出计划 "
              f"axis={int(video.shape[-2])}x{int(video.shape[-1])} n_tiles={n_tiles} "
              f"overlap={overlap_pixels}px", flush=True)
        model_k._tiled_active = _prev_tiled
        return _invoke_model(model_k, x, sigma, denoise_mask, call_kw)

    axis = plan["axis"]
    full_h = int(video.shape[-2])
    full_w = int(video.shape[-1])
    device = video.device
    # v14.417: 分块前把 attention 的 q_norm/k_norm 权重常驻计算设备。
    # 否则每块每个 block 都要做一次阻塞式 H2D 把流水线排空（见 _reside_attn_norms）。
    try:
        _moved_norms = _reside_attn_norms(model_k, device)
        if _moved_norms:
            log.warning("v14.417 attention norm 权重常驻 GPU: %d 个参数"
                        "（消除每个 block 的阻塞式 H2D 排空）", _moved_norms)
            print(f"[H3 Extender] v14.417 attention norm 权重常驻 GPU: {_moved_norms} 个参数"
                  "（消除每个 block 的阻塞式 H2D 排空）", flush=True)
    except Exception:
        pass
    dtype = torch.float32
    video_acc = torch.zeros_like(video, dtype=dtype)
    weight_shape = (1, 1, 1, full_h if axis == "H" else 1, full_w if axis == "W" else 1)
    weights = torch.zeros(weight_shape, dtype=dtype, device=device)
    audio_acc = None
    saved_shapes = base.latent_shapes
    saved_latent_image = getattr(model_k, "latent_image", None)
    saved_noise = getattr(model_k, "noise", None)
    # v14.377 (2026-11-11): 分块二采期间暂停 SelfLift TST 注意力 override。
    # h3_tst.py 自己声明与 highres_tiling 不兼容、tile 调用应当跳过, 但它的长度
    # guard 是按「当前 forward 的输入 latent」推 frames/rows 的, tile forward 推出
    # 的正好是 tile 几何 → guard 放行 → 每块每层每个 attention 都白算一遍帧级
    # 谱分解。实机 py-spy(10s/1000 样本) 有 50% 主机时间落在此处, GPU 仅
    # ~100W/450W。
    # v14.379 (2026-11-12): v14.377 的 per-model 属性查找在实机上取不到 state
    # (model_k 是 BaseModel 外层), skip 从未置位 —— 二采 16 分钟零进展、栈顶仍在
    # _spectral_tension。改成双保险: ① 深链查找 state; ② h3_tst 模块级 push/pop
    # 开关(与对象层级无关, 一定生效)。tile 结束即复位, 一采/全帧二采不受影响。
    # v14.379 (2026-11-12): v14.377 的 per-model 属性查找在实机上取不到 state
    # (model_k 是 BaseModel 外层); 第二版只走 h3_tst 模块级开关, 实机(10:16)又被
    # 证明打不通 —— 该模块是 importlib 按文件载成 "bsai_selflift_tst" 且不进
    # sys.modules。第三版以 builtins 上的进程级计数器为主通道, 与模块身份/对象
    # 层级全无关; state 与模块 push/pop 都作为附带的第二、第三通道。
    _tst_state = _find_tst_state(model_k, cfg, base)
    _tst_module = _find_tst_module()
    _tst_prev_skip = None
    _tst_pushed = False
    _tst_flag_prev = int(getattr(_builtins, _TST_SKIP_KEY, 0))
    if not _TST_IN_TILES:
        if _tst_state is not None:
            _tst_prev_skip = bool(_tst_state.get("skip_tiles"))
            _tst_state["skip_tiles"] = True
        if _tst_module is not None:
            try:
                _tst_module.push_tile_skip()
                _tst_pushed = True
            except Exception:
                _tst_pushed = False
        setattr(_builtins, _TST_SKIP_KEY, _tst_flag_prev + 1)
        log.info(
            "v14.380 分块二采: tile forward 内已暂停 SelfLift TST 注意力 override "
            "(builtins_flag=%s, module=%s, state=%s; TST 与 highres_tiling 不兼容, "
            "按模块自身声明跳过)",
            int(getattr(_builtins, _TST_SKIP_KEY, 0)),
            "found" if _tst_module is not None else "missing",
            "found" if _tst_state is not None else "missing",
        )
    else:
        log.info(
            "v14.396 BSAI_H3_TST_IN_TILES=1: 分块二采保留 SelfLift TST 注意力 override "
            "(A/B 模式, 未暂停临时一致性校正; 谱分解开销需实机观察)")

    # v2.161: 标记进入 tile forward 段, PredCache 钩子据此直通(与 TST 同一 builtins 通道)。
    _pred_cache_prev = int(getattr(_builtins, _PRED_CACHE_TILE_KEY, 0))
    setattr(_builtins, _PRED_CACHE_TILE_KEY, _pred_cache_prev + 1)

    # v2.289: 分块与按步缓存互斥 —— 见 _strip_step_caches_289 注释。整层摘掉,
    # 循环结束复位; 摘到的条数落日志(判读: 至少应看到 liteca / forecast 之类)。
    _caches289 = _strip_step_caches_289(model_k)
    if _caches289:
        _names289 = sorted({str(k) for _c, k, _v in _caches289})
        print(f"[H3 Extender] v2.289 分块二采: 已摘除按步缓存补丁 {len(_caches289)} 处 "
              f"({', '.join(_names289[:6])}{'…' if len(_names289) > 6 else ''})"
              "—— 缓存按 step 记 x, 分块每块形状不同, 不摘会错位/静默错画", flush=True)
    try:
        for _ti, (ax_start, ax_end, ov_left, ov_right) in enumerate(plan["regions"]):
            # v14.377: 每块前检查中断。此前分块二采是一个不可打断的长循环 ——
            # 实机实测一轮二采 46 分钟日志零增长、ComfyUI /queue 已清空
            # (running=0) 却仍在算, 前端「取消」对它无效。补上后取消即可生效。
            if _mm_interrupt is not None:
                _mm_interrupt.throw_exception_if_processing_interrupted()

            tile_x, tile_shapes, (pad_h, pad_w) = _crop_packed(x, full_shapes, axis, ax_start, ax_end)
            tile_mask = None
            if denoise_mask is not None:
                tile_mask, _, _ = _crop_packed(denoise_mask, full_shapes, axis, ax_start, ax_end)
            if saved_latent_image is not None:
                model_k.latent_image, _, _ = _crop_packed(
                    saved_latent_image, full_shapes, axis, ax_start, ax_end
                )
            if saved_noise is not None:
                model_k.noise, _, _ = _crop_packed(saved_noise, full_shapes, axis, ax_start, ax_end)
            restorations = []
            try:
                restorations = _install_tile_payloads(
                    cfg,
                    axis=axis,
                    start=ax_start,
                    end=ax_end,
                    tile_shapes=tile_shapes,
                    full_h=full_h,
                    full_w=full_w,
                )
            except Exception as exc:
                _restore_payloads(restorations)
                base.latent_shapes = saved_shapes
                model_k.latent_image = saved_latent_image
                model_k.noise = saved_noise
                log.warning(
                    "spatial tile layout failed (%s); this step uses a full-frame forward",
                    exc,
                )
                return _invoke_model(model_k, x, sigma, denoise_mask, call_kw)
            base.latent_shapes = tile_shapes
            _t_tile = time.perf_counter()
            # v14.383 (2026-11-12): 每块落「起算时空闲显存 + 本块 tokens」。
            # 实机 11:00 那轮 resident 14.4GB 但 free 只剩 0.2GB, 单块 forward
            # 内部不得不反复腾挪权重(py-spy 全命中 cast_bias_weight), tile 1
            # 20 分钟没结束 —— 光看 resident 判断不了, 必须看 free。
            try:
                _fti, _ = torch.cuda.mem_get_info()
                _fti_gb = _fti / 1024 ** 3
            except Exception:
                _fti_gb = -1.0
            _tok_ti = 0
            try:
                for _sh_ti in tile_shapes:
                    if getattr(_sh_ti, "__len__", None) and len(_sh_ti) >= 5:
                        _tok_ti = int(_sh_ti[2]) * int(_sh_ti[-2]) * int(_sh_ti[-1])
                        break
            except Exception:
                _tok_ti = 0
            log.info(
                "v14.383 分块二采: tile %d/%d 起算 free=%.1fGB tokens≈%s",
                _ti + 1, len(plan["regions"]), _fti_gb, f"{_tok_ti:,}" if _tok_ti else "-",
            )
            try:
                pred = _invoke_model(model_k, tile_x, sigma, tile_mask, call_kw)
            finally:
                _restore_payloads(restorations)
                base.latent_shapes = saved_shapes
                model_k.latent_image = saved_latent_image
                model_k.noise = saved_noise
            # v14.379: 每块耗时落日志 —— 二采此前 16~90 分钟"无动静"就是因为
            # 块内没有任何进度输出, 分不清是在算还是卡死。
            _tile_dt = time.perf_counter() - _t_tile
            log.info("v14.380 分块二采: tile %d/%d 用时 %.1fs",
                     _ti + 1, len(plan["regions"]), _tile_dt)
            # v14.417: 同一条也打到 stdout —— ComfyUI 常以 --verbose WARNING 启动,
            # log.info 会被过滤掉, 于是用户只能看到 tqdm 停在 0/2, 无法判断快慢。
            print(f"[H3 Extender] v14.417 分块二采: tile {_ti + 1}/{len(plan['regions'])} "
                  f"用时 {_tile_dt:.1f}s (tokens≈{_tok_ti or '-'})", flush=True)
            try:
                _ftj, _ = torch.cuda.mem_get_info()
                log.info("v14.383 分块二采: tile %d/%d 收尾 free=%.1fGB",
                         _ti + 1, len(plan["regions"]), _ftj / 1024 ** 3)
            except Exception:
                pass
            # v2.287 (2026-12-27, 085 档61 实机): 块间必须归位。15:10 那一跑每块后
            # free 从 3.9GB 掉到 0.1GB, 于是 tile 2 起全程权重换页 —— 单块 10 分钟,
            # 6 块就是 1 小时/步。这里主动 gc + 归还 allocator 缓存, 并把
            # allocated/reserved 落日志, 便于区分「真持有」与「缓存没还」。
            try:
                import gc as _gc287
                _gc287.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                _fa287, _ = torch.cuda.mem_get_info()
                log.info(
                    "v2.287 块间归位: free=%.2fGB allocated=%.2fGB reserved=%.2fGB",
                    _fa287 / 1024 ** 3,
                    torch.cuda.memory_allocated() / 1024 ** 3,
                    torch.cuda.memory_reserved() / 1024 ** 3,
                )
            except Exception:
                pass

            pred_streams = list(comfy.utils.unpack_latents(pred, tile_shapes))
            pred_video = _unpad_hw(pred_streams[0], pad_h, pad_w).float()
            actual = ax_end - ax_start
            window = _raised_cosine_1d(
                actual, ov_left, ov_right, dtype=dtype, device=device
            )
            if axis == "H":
                win = window.view(1, 1, 1, -1, 1)
                video_acc[:, :, :, ax_start:ax_end, :] += pred_video * win
                weights[:, :, :, ax_start:ax_end, :] += win
            else:
                win = window.view(1, 1, 1, 1, -1)
                video_acc[:, :, :, :, ax_start:ax_end] += pred_video * win
                weights[:, :, :, :, ax_start:ax_end] += win
            # 音频 latent 没有空间维度: 每块都会预测同一段完整音频, 但预测随
            # 各块的视觉上下文不同而相位不同。求平均会把它们互相抵消成低频
            # 轰鸣/发闷(v14.199 实测), 所以只取第一块的音频预测作为整帧结果。
            if len(pred_streams) > 1 and audio_acc is None:
                audio_acc = pred_streams[1].float()
            del tile_x, pred, pred_streams, pred_video
            # v14.251 (2026-10-29): 提速 —— 移除块间 empty_cache。
            # 4 块串行时每块结束都 empty_cache 会强制同步 GPU + 整池回收,
            # 下一块 forward 重新 cudaMalloc + 冷池分配, 每块多付一次分配税。
            # 串行块峰值不叠加(池=历史峰值=单块峰值), 保留缓存池无 OOM 风险,
            # 改为整步(finally)后一次回收, 与采样器步间行为一致。
    finally:
        base.latent_shapes = saved_shapes
        model_k.latent_image = saved_latent_image
        model_k.noise = saved_noise
        model_k._tiled_active = _prev_tiled
        if _tst_state is not None and _tst_prev_skip is not None:
            _tst_state["skip_tiles"] = _tst_prev_skip
        if _tst_pushed and _tst_module is not None:
            try:
                _tst_module.pop_tile_skip()
            except Exception:
                pass
        setattr(_builtins, _TST_SKIP_KEY, _tst_flag_prev)
        setattr(_builtins, _PRED_CACHE_TILE_KEY, _pred_cache_prev)
        # v2.289: 复位按步缓存补丁(分块只在本 forward 内摘)
        _restore_step_caches_289(_caches289)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    merged = [video_acc / weights.clamp(min=1e-8)]
    if audio_acc is not None and len(streams) > 1:
        merged.append(audio_acc.to(dtype=streams[1].dtype))
        merged[0] = merged[0].to(dtype=streams[0].dtype)
    else:
        merged[0] = merged[0].to(dtype=streams[0].dtype)
        if len(streams) > 1:
            merged.extend(streams[1:])
    packed, _ = comfy.utils.pack_latents(merged)
    return packed.to(dtype=x.dtype)


class _TiledModelProxy:
    """Instance ``__call__`` assignment is ignored by ``obj()``; proxy instead."""

    def __init__(self, inner, *, n_tiles: int, overlap_pixels: int):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_n_tiles", n_tiles)
        object.__setattr__(self, "_overlap_pixels", overlap_pixels)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_inner"), name, value)

    def __call__(self, x, sigma, denoise_mask=None, model_options=None, seed=None, **call_kw):
        inner = object.__getattribute__(self, "_inner")
        return _tiled_model_call(
            inner,
            x,
            sigma,
            denoise_mask=denoise_mask,
            model_options=model_options,
            seed=seed,
            n_tiles=object.__getattribute__(self, "_n_tiles"),
            overlap_pixels=object.__getattribute__(self, "_overlap_pixels"),
            **call_kw,
        )


def wrap_sampler_spatial_tiles(
    sampler,
    *,
    n_tiles: int,
    overlap_pixels: int,
) -> Callable[[], None]:
    """Patch ``sampler.sampler_function`` so each model eval is spatially tiled.

    Returns a restore callback. No-op when n_tiles <= 1.
    """
    n_tiles = clamp_n_tiles(n_tiles)
    overlap_pixels = clamp_tile_overlap(overlap_pixels)
    if n_tiles <= 1 or sampler is None:
        return lambda: None
    orig_fn = getattr(sampler, "sampler_function", None)
    if orig_fn is None:
        return lambda: None

    def wrapped(model_k, noise, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        proxy = _TiledModelProxy(model_k, n_tiles=n_tiles, overlap_pixels=overlap_pixels)
        return orig_fn(
            proxy,
            noise,
            sigmas,
            extra_args=extra_args,
            callback=callback,
            disable=disable,
            **kwargs,
        )

    sampler.sampler_function = wrapped

    def restore() -> None:
        sampler.sampler_function = orig_fn

    return restore
