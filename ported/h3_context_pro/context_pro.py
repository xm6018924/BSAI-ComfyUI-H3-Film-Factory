"""H3 运动上下文/裁剪：把上一片段尾部的画面与音频固定为本片段开头的引导。

「视频图像」模式经视频/音频 VAE 编码为关键帧；「潜空间」模式直接切片上一段 AV 潜空间；
「解码模式」只解码不裁切。端口、参数与输出槽随模式显隐（见 web/js）。
"""

import hashlib
import math
import os
import re

import numpy as np
import folder_paths
import node_helpers
import torch
import torchaudio

import comfy.utils
import comfy.ldm.minimax.model as mm
import comfy.model_base as model_base
from comfy.nested_tensor import NestedTensor
from server import PromptServer
from aiohttp import web

from .yuan_common import handle_chunk_upload

try:
    from safetensors.torch import load_file as _st_load, save_file as _st_save
    from safetensors import safe_open as _st_safe_open
except ImportError:  # ComfyUI 总是自带 safetensors，此处仅是双保险
    _st_load = _st_save = _st_safe_open = None


# ============================================================================
# H3 常量与潜空间工具函数
# ============================================================================

# 与 H3 核心保持一致（FRAME_PER_TOKEN / FRAME_RESCALE 由 comfy.ldm.minimax.model 定义）
FRAME_PER_TOKEN = tuple(mm.FRAME_PER_TOKEN)
FPS = 24
FRAME_RESCALE = float(mm.FRAME_RESCALE)
AUDIO_HZ = 40.0

# Legacy input-key aliases: old workflows serialize Chinese widget/port keys.
# ComfyUI passes only keys declared in INPUT_TYPES, so each legacy Chinese key is
# also registered as an optional input, then normalized to its English internal
# name at the entry point. Enum native values are preserved (persisted in old
# workflows and used as branch criteria).
_LEGACY_KEY_ALIASES = {
    "条件化": "conditioning",
    "潜空间": "latent",
    "衔接模式": "transition_mode",
    "模式": "mode",
    "启用上下文": "enable_context",
    "存储位置": "storage_dir",
    "片段序号": "clip_index",
    "上下文长度": "context_length",
    "音频上下文长度": "audio_context_length",
    "原音频": "original_audio",
    "上下文图像": "context_image",
    "上下文音频": "context_audio",
    "上下文潜空间": "context_latent",
    "手动上传": "manual_upload",
    "裁剪帧数": "trim_frames",
    "保存到本地": "save_local",
    "衔接余量": "transition_margin",
}

# Legacy enum VALUES (Chinese) -> English option values. Only values that were
# once persisted in saved graphs are listed; unknown values fall through and are
# caught by the nodes' VALIDATE_INPUTS.
_LEGACY_VALUE_ALIASES = {
    "transition_mode": {
        "视频图像": "video_image",
        "潜空间": "latent",
        "解码模式": "decode",
    },
    "mode": {
        "上传": "upload",
        "端口": "port",
        "自动索引": "auto_index",
    },
}


def _map_enum_value(key, value):
    """Translate a persisted legacy enum value to its English option value."""
    table = _LEGACY_VALUE_ALIASES.get(key, {})
    if isinstance(value, str) and value in table:
        return table[value]
    return value


def _normalize_inputs(kwargs):
    """Map legacy Chinese input keys onto the English internal names (first wins).

    Enum VALUES are also normalized: graphs saved while the dropdowns were
    still Chinese carry `视频图像` / `潜空间` / `解码模式` / `上传` / `端口` /
    `自动索引`, which are translated to the English option values here.
    """
    out = dict(kwargs)
    for legacy, canonical in _LEGACY_KEY_ALIASES.items():
        if legacy in out and canonical not in out:
            out[canonical] = out[legacy]
    for key, table in _LEGACY_VALUE_ALIASES.items():
        value = out.get(key)
        if isinstance(value, str) and value in table:
            out[key] = table[value]
    return out

# 可干净裁剪的整组窗口长度：一个 VRF 组 = 5 个潜空间步 = 17 个像素帧；
# 非整组裁剪会让剩余潜空间的起点落在周期中间，导致画面闪烁。
VIDEO_RUN_GRID = (68, 51, 34, 17, 5)

# ANCHOR_MODE="head" 把固定段放在片段开头（由裁剪节点移除）；
# AUDIO_MODE="timeline" 把固定音频放在本片段时间轴上，让模型续写而非模仿。
ANCHOR_MODE = "head"
AUDIO_MODE = "timeline"


def _pixel_frames(latent_t):
    """latent_t 个潜空间步覆盖的像素帧数。"""
    period = len(FRAME_PER_TOKEN)
    return sum(FRAME_PER_TOKEN[k % period] for k in range(latent_t))


def _streams_from_latent(latent):
    """解包 H3 AV 潜空间为所含各流。

    NestedTensor 用 unbind() 取流；普通张量视为单流，不能对它 unbind（那会按批维拆开）。
    """
    samples = latent["samples"]
    if getattr(samples, "is_nested", False):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    elif isinstance(samples, torch.Tensor):
        parts = [samples]
    else:
        raise ValueError(
            "h3_motion_context: expected a MiniMax H3 AV latent (a nested "
            "video/audio pair), got %r" % type(samples))
    if not parts:
        raise ValueError("h3_motion_context: AV latent contains no streams")
    return parts


# ============================================================================
# 共享 ABI 标记（潜空间模式）
# ============================================================================

# 关键帧真实位置在 keyframe dict 中的键，由布局补丁读取
MC_KEY = "motion_context_index"
# 音频引用尾端目标帧在 ref dict 中的键，由布局补丁读取
MC_AUDIO_KEY = "motion_context_audio_end_frame"


# ============================================================================
# 布局补丁
# 解除 MiniMax H3 仅首/末帧关键帧锚点的限制
# ============================================================================

# 本包装器上的标记：另一份内置本补丁的拷贝可识别并退出而非再包装一层。
# 与 MC_KEY/MC_AUDIO_KEY 同属共享 ABI，改名须所有拷贝同步。
PATCH_MARKER_LAYOUT = "_h3_motion_context_layout_patch"

# MiniMax_H3.py 反向移植包装器（旧核心）上的标记：布局补丁在其上叠加、
# 载荷补丁视为已应用。与 PATCH_MARKER_* 同属共享 ABI，改名须两文件同步。
BACKPORT_MARKER_LAYOUT = "_yuan_minimax_h3_v034_layout"
BACKPORT_MARKER_PAYLOAD = "_yuan_minimax_h3_v034_extra_conds"

_layout_orig_init = None
_layout_applied = False

REF_SEGMENT_KINDS = ("ref_img", "ref_audio")


def _target_origin(layout):
    """目标片段起始坐标，直接从已构建的布局上读出。

    参考块从 text_len 起的游标布局，目标行取游标终值作为原点；关键帧
    坐标按 text_len 直接计算且从不补偿，因此必须加上该项，否则参考会
    使锚点相对目标片段整体后移。从布局读回而非重算游标，上游改动时
    无需同步。
    """
    a, b, kind = layout.segments[-1]
    if kind != "video" or b <= a:
        raise RuntimeError(
            "h3_motion_context: expected the target video rows to be the "
            "last layout segment, found %r spanning %d rows. Upstream "
            "layout change; refusing to rewrite positions." % (kind, b - a))
    return float(layout.position_ids[a, 0])


def _expected_ref_segments(blk):
    """一个参考块按发射顺序应产生的段类型。

    image→ref_img；audio→窗口为空时无段；video_audio→音频行紧邻视频行之前，
    故为 ref_audio 再 ref_img。
    """
    kind = blk.get("kind")
    if kind == "image":
        return ("ref_img",)
    if kind == "audio":
        return ("ref_audio",) if int(blk.get("ref_audio_t", 0)) > 0 else ()
    if kind in ("video", "video_audio"):
        if int(blk.get("ref_audio_t", 0)) > 0:
            return ("ref_audio", "ref_img")
        return ("ref_img",)
    raise RuntimeError(
        "h3_motion_context: unknown reference kind %r; cannot tell which "
        "layout rows belong to it." % (kind,))


def _ref_segment_map(layout, refs):
    """返回 {块序号: {段类型: (起, 止)}}，即每个参考块实际产出的行。

    布局已发布段表，参考块按列表顺序发射段，因此直接按序配对即可。
    """
    ref_segs = [(a, b, k) for a, b, k in layout.segments
                if k in REF_SEGMENT_KINDS]
    want = [(i, k) for i, blk in enumerate(refs or [])
            for k in _expected_ref_segments(blk)]
    if len(want) != len(ref_segs):
        raise RuntimeError(
            "h3_motion_context: %d reference blocks should have produced %d "
            "layout segments, the layout has %d. Upstream layout change; "
            "refusing to move rows." % (len(refs or []), len(want),
                                        len(ref_segs)))
    out = {}
    for (i, kind), (a, b, got) in zip(want, ref_segs):
        if got != kind:
            raise RuntimeError(
                "h3_motion_context: reference block %d (%r) should have "
                "emitted a %s segment, the layout has %s. Upstream layout "
                "change; refusing to move rows."
                % (i, refs[i].get("kind"), kind, got))
        out.setdefault(i, {})[kind] = (a, b)
    return out


def _cond_t(text_len, p):
    """锚定在像素帧 p 的关键帧时间坐标。"""
    if p == 0:
        return float(text_len)
    return float(text_len) + mm.FRAME_RESCALE * float(p)


def _fixup(layout, text_len, keyframes, refs=None):
    """把条件行时间坐标重写为通用位置公式；参考块补偿取自目标实际落点。"""
    offset = _target_origin(layout) - float(text_len)
    if offset and any(kf.get(MC_KEY) is None for kf in keyframes):
        # 无 MC_KEY 的关键帧会与 MC 关键帧相对滑动，直接拒绝
        raise RuntimeError(
            "h3_motion_context: stock and motion-context keyframes mixed in "
            "one graph alongside a ref; their coordinates would disagree. "
            "Give every keyframe a %s entry or remove the refs." % MC_KEY)
    cond_spans = [(a, b) for a, b, kind in layout.segments if kind == "cond"]
    if len(cond_spans) != len(keyframes):
        raise RuntimeError(
            "h3_motion_context: expected %d cond segments, layout has %d. "
            "Refusing to rewrite positions."
            % (len(keyframes), len(cond_spans)))
    for (a, b), kf in zip(cond_spans, keyframes):
        p = kf.get(MC_KEY)
        if p is None:
            continue
        layout.position_ids[a:b, 0] = _cond_t(text_len, p) + offset


def _fixup_audio(layout, text_len, refs):
    """把被标记的音频引用行整体平移到目标时间轴。

    只平移时间坐标，保留引用行原有的行结构与声道顺序，使窗口尾端落在
    MC_AUDIO_KEY 指定的时刻；其他参考块不受影响。
    """
    marked = [i for i, r in enumerate(refs or [])
              if r.get(MC_AUDIO_KEY) is not None]
    if len(marked) != 1:
        raise RuntimeError(
            "h3_motion_context: audio timeline placement needs exactly one "
            "reference marked with %s; the layout has %d references and %d "
            "marked. If this appeared during startup, check for more than "
            "one H3 Motion Context folder in custom_nodes."
            % (MC_AUDIO_KEY, len(refs or []), len(marked)))
    idx = marked[0]
    blk = refs[idx]
    if blk.get("kind") != "audio":
        raise RuntimeError(
            "h3_motion_context: %s set on a %r ref; only audio refs can be "
            "moved onto the timeline." % (MC_AUDIO_KEY, blk.get("kind")))
    rt = int(blk.get("ref_audio_t", 0))
    if rt <= 0:
        return

    seg = _ref_segment_map(layout, refs).get(idx, {}).get("ref_audio")
    if seg is None:
        raise RuntimeError(
            "h3_motion_context: the marked audio reference produced no "
            "ref_audio segment. Upstream layout change; refusing to move "
            "rows.")
    a, b = seg
    if b - a != 2 * rt:
        # 每个立体声声道恰好产出 rt 行；数量不符说明布局结构已变，拒绝平移
        raise RuntimeError(
            "h3_motion_context: the marked audio reference has %d rows for "
            "%d latent steps, expected %d (stereo, channel-major). Upstream "
            "layout change; refusing to move rows." % (b - a, rt, 2 * rt))

    target_origin = _target_origin(layout)
    slot_start = float(layout.position_ids[a, 0])
    end_frame = float(blk[MC_AUDIO_KEY])
    # 窗口尾端位于目标时刻 FRAME_RESCALE*end_frame，宽度 rt 步
    desired_start = target_origin + mm.FRAME_RESCALE * end_frame - float(rt)
    layout.position_ids[a:b, 0] = (layout.position_ids[a:b, 0]
                                   + (desired_start - slot_start))


def _patched_init(self, text_len, latent_t, latent_h, latent_w, audio_t,
                  keyframes=None, refs=None, frame_count=None):
    _layout_orig_init(self, text_len, latent_t, latent_h, latent_w, audio_t,
                      keyframes=keyframes, refs=refs)
    has_mc_kf = bool(keyframes) and any(
        kf.get(MC_KEY) is not None for kf in keyframes)
    has_mc_audio = bool(refs) and any(
        r.get(MC_AUDIO_KEY) is not None for r in refs)
    if has_mc_kf:
        _fixup(self, text_len, keyframes, refs)
    if has_mc_audio:
        _fixup_audio(self, text_len, refs)
    # 两者皆未标记：保持原始布局


def _layout_self_test():
    """校验重写后的关键帧位置与原始布局逐位一致；不一致则拒绝安装补丁。"""
    text_len, latent_t, lh, lw, audio_t = 7, 7, 22, 38, 16
    frame_count = sum(mm.FRAME_PER_TOKEN[k % len(mm.FRAME_PER_TOKEN)] for k in range(latent_t))

    def build(keyframes=None, refs=None, fix=False, move=False):
        lay = mm.PackedLayout.__new__(mm.PackedLayout)
        _layout_orig_init(lay, text_len, latent_t, lh, lw, audio_t,
                          keyframes=keyframes, refs=refs)
        if fix:
            _fixup(lay, text_len, keyframes, refs)
        if move:
            _fixup_audio(lay, text_len, refs)
        return lay

    def cond_ts(lay):
        return [float(lay.position_ids[a, 0])
                for a, _, k in lay.segments if k == "cond"]

    # 1. 未标记的关键帧必须与原始布局逐位一致
    dummy_lat = torch.zeros(1, 24, 1, lh // 2, lw // 2)
    plain_kf = [{"resolved_frame_index": 0, "latent": dummy_lat},
                {"resolved_frame_index": frame_count - 1, "latent": dummy_lat}]
    ours_kf = [{"resolved_frame_index": 0, MC_KEY: 0, "latent": dummy_lat},
               {"resolved_frame_index": 0, MC_KEY: frame_count - 1, "latent": dummy_lat}]
    a = build(keyframes=plain_kf)
    b = build(keyframes=ours_kf, fix=True)
    if a.position_ids.shape != b.position_ids.shape:
        raise RuntimeError("position_ids shape mismatch in self-test")
    if not torch.equal(a.position_ids, b.position_ids):
        bad = (a.position_ids != b.position_ids).any(dim=1).nonzero().flatten()
        raise RuntimeError("position mismatch at rows %s" % bad[:8].tolist())

    # 2. 连续锚点须在两端点界定的区间内严格递增
    run = [{"resolved_frame_index": 0, MC_KEY: i, "latent": dummy_lat} for i in range(4)]
    c = build(keyframes=run, fix=True)
    ts = cond_ts(c)
    if len(ts) != len(run):
        raise RuntimeError("expected %d cond segments, got %d" % (len(run), len(ts)))
    if any(ts[i] >= ts[i + 1] for i in range(len(ts) - 1)):
        raise RuntimeError("consecutive anchors not strictly increasing: %s" % ts)
    t_last = float(text_len) + mm.FRAME_RESCALE * (frame_count - 1)
    if not (ts[0] == float(text_len) and ts[-1] < t_last):
        raise RuntimeError("run %s escapes the [%.4f, %.4f] span"
                           % (ts, float(text_len), t_last))

    # 3. 加入参考不得使锚点相对目标移动：以目标行自身为基准，
    #    有/无参考时锚点到尾端的间距必须一致
    ref = [{"kind": "audio", "ref_audio_t": 8}]
    d = build(keyframes=run, refs=ref, fix=True)
    ts_ref = cond_ts(d)
    if len(ts_ref) != len(ts):
        raise RuntimeError("cond segment count changed when a ref was added")
    tol = 1e-3
    gap = float(c.position_ids[:, 0].max()) - ts[0]
    gap_ref = float(d.position_ids[:, 0].max()) - ts_ref[0]
    if abs(gap - gap_ref) > tol:
        raise RuntimeError(
            "ref compensation off by %.6f: anchor-to-target gap %.6f without "
            "ref, %.6f with. The target origin read back from the layout no "
            "longer matches its cursor arithmetic." % (gap_ref - gap, gap, gap_ref))
    shifts = [y - x for x, y in zip(ts, ts_ref)]
    if any(abs(sh - shifts[0]) > tol for sh in shifts):
        raise RuntimeError("ref shifted anchors unevenly: %s" % shifts)

    # 4. 音频平移：仅被标记块的行整体平移同一量，其余行逐位不变
    end_frame, rt = 4, 8
    ref_mc = [{"kind": "audio", "ref_audio_t": rt, MC_AUDIO_KEY: end_frame}]
    e = build(keyframes=run, refs=ref_mc, fix=True, move=True)
    _check_move(d, e, ref_mc, 0, "single-ref")

    # 5. 同一平移在 Ref2VA 布局中：图自身的图像/视频/音频引用须原样
    #    通过，被标记块故意放在列表中间（定位不依赖其位置）
    r_lh, r_lw, r_vt = 8, 12, 3
    others = [
        {"kind": "image", "latent_h": r_lh, "latent_w": r_lw},
        {"kind": "video_audio", "latent_h": r_lh, "latent_w": r_lw,
         "latent_t": r_vt, "ref_audio_t": 5},
        {"kind": "audio", "ref_audio_t": 3},
    ]
    marked = {"kind": "audio", "ref_audio_t": rt, MC_AUDIO_KEY: end_frame}
    plain = {"kind": "audio", "ref_audio_t": rt}
    multi_plain = others[:2] + [plain] + others[2:]
    multi_marked = others[:2] + [marked] + others[2:]
    f = build(keyframes=run, refs=multi_plain, fix=True)
    g = build(keyframes=run, refs=multi_marked, fix=True, move=True)
    _check_move(f, g, multi_marked, 2, "multi-ref")

    # 6. 段表须与实际布局一致：不重算游标，而是校验平移依赖的结构
    #    性质——参考块按列表顺序出现、行位于目标之前、块间互不重叠
    smap = _ref_segment_map(f, multi_plain)
    prev_hi = float(text_len) - 1e-9
    origin = _target_origin(f)
    for i in range(len(multi_plain)):
        spans = smap.get(i)
        if not spans:
            continue
        rows = [r for a0, b0 in spans.values() for r in range(a0, b0)]
        lo = min(float(f.position_ids[r, 0]) for r in rows)
        hi = max(float(f.position_ids[r, 0]) for r in rows)
        if lo < prev_hi - 1e-9:
            raise RuntimeError(
                "reference block %d starts at %.6f, before block %d ended "
                "at %.6f. Reference blocks are not laid out in list order."
                % (i, lo, i - 1, prev_hi))
        if hi >= origin - 1e-9:
            raise RuntimeError(
                "reference block %d reaches %.6f, at or past the target "
                "origin %.6f. Reference rows should sit before the target."
                % (i, hi, origin))
        prev_hi = hi


def _check_move(before, after, refs, idx, label):
    """仅被标记块的行沿时间轴整体平移、且平移量一致。"""
    if after.position_ids.shape != before.position_ids.shape:
        raise RuntimeError("%s: audio move changed the layout shape" % label)
    if not torch.equal(before.position_ids[:, 1:], after.position_ids[:, 1:]):
        raise RuntimeError(
            "%s: audio move touched a non-time coordinate column" % label)
    a, b = _ref_segment_map(before, refs)[idx]["ref_audio"]
    expect_moved = set(range(a, b))
    tb, ta = before.position_ids[:, 0], after.position_ids[:, 0]
    moved = set(i for i in range(len(tb)) if float(tb[i]) != float(ta[i]))
    if not moved:
        raise RuntimeError("%s: audio move moved no rows" % label)
    if moved != expect_moved:
        raise RuntimeError(
            "%s: audio move touched the wrong rows: %d moved, %d expected, "
            "e.g. %s" % (label, len(moved), len(expect_moved),
                         sorted(moved ^ expect_moved)[:8]))
    deltas = [float(ta[i]) - float(tb[i]) for i in sorted(moved)]
    if any(abs(dd - deltas[0]) > 1e-9 for dd in deltas):
        raise RuntimeError("%s: audio rows shifted non-uniformly: %s"
                           % (label, deltas[:4]))
    # 平移量本身不断言（取决于参考游标前进多少），只校验窗口尾端位置
    blk = refs[idx]
    rt = int(blk["ref_audio_t"])
    want_end = (_target_origin(after)
                + mm.FRAME_RESCALE * float(blk[MC_AUDIO_KEY]))
    got_end = float(after.position_ids[a, 0]) + float(rt)
    if abs(got_end - want_end) > 1e-9:
        raise RuntimeError(
            "%s: audio window ends at %.6f, should end at %.6f"
            % (label, got_end, want_end))


setattr(_patched_init, PATCH_MARKER_LAYOUT, True)


def _layout_already_patched():
    """判断 PackedLayout.__init__ 当前由谁接管。

    返回 None（未接管）/"same"（本补丁）/"other"（同名旧拷贝）/
    "backport"（本插件旧核心适配层）/"foreign"（其他包的包装器）。
    已接管时不再叠加包装，避免多层包装与自测互相冲突。
    """
    cls = getattr(mm, "PackedLayout", None)
    init = getattr(cls, "__init__", None)
    if init is None:
        return None
    if getattr(init, PATCH_MARKER_LAYOUT, False):
        return "same"
    if getattr(init, BACKPORT_MARKER_LAYOUT, False):
        return "backport"
    if getattr(init, "__name__", "") == "_patched_init":
        return "other"
    if hasattr(init, "__wrapped__"):
        return "foreign"
    home = getattr(cls, "__module__", None)
    where = getattr(init, "__module__", None)
    if home and where and where != home:
        return "foreign"
    return None


_layout_fail_reason = None


def _apply_layout_patch():
    global _layout_orig_init, _layout_applied, _layout_fail_reason
    if _layout_applied:
        return True
    who = _layout_already_patched()
    if who == "foreign":
        _layout_fail_reason = (
            "PackedLayout.__init__ is already wrapped by a different pack "
            "from another module; refusing to stack a second wrapper.")
        return False
    if who == "backport":
        # 同插件反向移植（MiniMax_H3.py 在旧核心上已替换构造函数）：以它为
        # 基础叠加本文锚点修复。自测对反向移植基础同样有效（复现两端锚点），
        # 继续走到下方公共安装流程。
        pass
    elif who:
        # 补丁已生效（非本份），调用方节点运行前会检查 is_applied()
        _layout_applied = True
        return True
    if not hasattr(mm, "PackedLayout") or not hasattr(mm, "FRAME_RESCALE"):
        _layout_fail_reason = (
            "this ComfyUI lacks comfy.ldm.minimax.model.PackedLayout or "
            "FRAME_RESCALE; its H3 backend predates the layout machinery "
            "this node needs.")
        return False
    _layout_orig_init = mm.PackedLayout.__init__
    try:
        _layout_self_test()
    except Exception as e:
        _layout_orig_init = None
        _layout_fail_reason = "self-test failed: %s" % e
        return False
    mm.PackedLayout.__init__ = _patched_init
    _layout_applied = True
    return True


def _layout_patch_applied():
    return _layout_applied


# ============================================================================
# 载荷补丁
# 让关键帧和引用可以共存
# ============================================================================

# 本包装器上的标记：另一份内置本补丁的拷贝可识别并退出而非再包装一层。
# 是每个内置此补丁的包共享的 ABI。
PATCH_MARKER_PAYLOAD = "_h3_motion_context_payload_patch"

_payload_orig_extra_conds = None
_payload_applied = False


def _patched_extra_conds(self, **kwargs):
    out = _payload_orig_extra_conds(self, **kwargs)

    keyframes = kwargs.get("minimax_keyframes", None)
    refs = kwargs.get("minimax_refs", None)
    if not keyframes or not refs:
        return out  # 只有一种机制在起作用，原始行为即正确
    if not (any(MC_KEY in kf for kf in keyframes)
            or any(MC_AUDIO_KEY in r for r in refs)):
        # 与本包无关：不动 payload，保持与原始行为一致
        return out

    cond = out.get("minimax_payload", None)
    payload = getattr(cond, "cond", None) if cond is not None else None
    if not isinstance(payload, dict):
        return out

    kf_video = [kf["latent"] for kf in keyframes if "latent" in kf]
    ref_video = [r["latent"] for r in refs if "latent" in r]
    payload["cond_video_latents"] = kf_video + ref_video
    payload["cond_audio_latents"] = [r["audio_latent"] for r in refs
                                     if r.get("audio_latent") is not None]
    # 仅在确实拿到 frame_count 时才写入：本包装器对所有同时含关键帧和
    # 引用的图生效，缺 minimax_frame_count 时原值可能已有效，覆盖为
    # None 会破坏下游末帧锚点分支
    fc = kwargs.get("minimax_frame_count", None)
    if fc is not None:
        payload["frame_count"] = fc
    return out


setattr(_patched_extra_conds, PATCH_MARKER_PAYLOAD, True)


def _payload_already_patched(cls):
    """判断 MiniMaxH3.extra_conds 当前由谁接管，返回值含义同 _layout_already_patched。"""
    fn = getattr(cls, "extra_conds", None)
    if fn is None:
        return None
    if getattr(fn, PATCH_MARKER_PAYLOAD, False):
        return "same"
    if getattr(fn, BACKPORT_MARKER_PAYLOAD, False):
        return "backport"
    if getattr(fn, "__name__", "") == "_patched_extra_conds":
        return "other"
    if hasattr(fn, "__wrapped__"):
        return "foreign"
    home = getattr(cls, "__module__", None)
    where = getattr(fn, "__module__", None)
    if home and where and where != home:
        return "foreign"
    return None


_payload_fail_reason = None


def _apply_payload_patch():
    global _payload_orig_extra_conds, _payload_applied, _payload_fail_reason
    if _payload_applied:
        return True
    cls = getattr(model_base, "MiniMaxH3", None)
    if cls is None or not hasattr(cls, "extra_conds"):
        _payload_fail_reason = (
            "model_base.MiniMaxH3.extra_conds was not found; this ComfyUI "
            "predates the H3 extra_conds mechanism this node needs.")
        return False
    who = _payload_already_patched(cls)
    if who == "foreign":
        _payload_fail_reason = (
            "MiniMaxH3.extra_conds is already wrapped by a different pack "
            "from another module; refusing to stack a second wrapper.")
        return False
    if who == "backport":
        # 同插件反向移植 extra_conds（旧核心）已实现关键帧/引用共存合并，
        # 视为已应用；反向移植布局不消费 payload 的 frame_count，无需补写。
        _payload_applied = True
        return True
    if who:
        # 补丁已生效（非本份），调用方节点运行前会检查 is_applied()
        _payload_applied = True
        return True
    _payload_orig_extra_conds = cls.extra_conds
    cls.extra_conds = _patched_extra_conds
    _payload_applied = True
    return True


def _payload_patch_applied():
    return _payload_applied


# ============================================================================
# 补丁安装入口
# ============================================================================

def _ensure_layout_patch():
    """首次运行节点时安装布局补丁（仅一次）。

    导入时打补丁会让本包装器进入本机每个 H3 图的路径；首次使用时安装
    则安装本包不改动任何东西，直到真正衔接片段。代价是自测失败在首次
    渲染而非启动日志中出现，但信息相同，且仍是拒绝而非渲染错误结果。
    """
    if _layout_patch_applied():
        return
    if not _apply_layout_patch():
        raise RuntimeError(
            "h3_motion_context: the layout patch could not be applied, so "
            "interior anchors would be rejected by ComfyUI. Reason: %s"
            % (_layout_fail_reason or "unknown"))


def _ensure_payload_patch():
    """安装载荷补丁（仅一次），仅在固定音频（引用与关键帧须共存）时到达。"""
    if _payload_patch_applied():
        return
    if not _apply_payload_patch():
        raise RuntimeError(
            "h3_motion_context: the payload patch could not be applied. "
            "Without it the audio ref would overwrite the pinned video "
            "latents and the motion context would be lost. Reason: %s"
            % (_payload_fail_reason or "unknown"))


def _snap_guide_frames(n):
    """向下吸附到合法引导长度（17k+5：5/22/39/56…）；小于 5 帧返回 0 由调用方报错。"""
    n = int(n)
    if n < 5:
        return 0
    while n % 17 != 5:
        n -= 1
    return n


def _resize_guide(image, width, height):
    """把引导帧缩放为目标分辨率：取前 3 通道、lanczos、保宽高比的居中裁剪。"""
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos",
                                         "center")
    return samples.movedim(1, -1)


def _encode_guide_color_neutral(vae, guide, width, height, frames):
    """把引导帧编码为关键帧 latent，并按一次编码→解码往返测得的逐通道均值偏移做补偿。

    只补偿均值（DC），避免全量相减引入锐化；往返结果尺寸不符时跳过补偿直接编码。
    """
    latent = vae.encode(guide.contiguous())
    rendered = vae.decode(latent)
    if rendered.ndim == 5:
        rendered = rendered[0]
    if (rendered.ndim == 4 and int(rendered.shape[0]) == frames
            and tuple(rendered.shape[1:3]) == (height, width)):
        bias = (rendered.to(guide) - guide).mean(dim=(0, 1, 2), keepdim=True)
        guide = (guide - bias).clamp(0.0, 1.0)
        latent = vae.encode(guide.contiguous())
    return latent


def _tail_audio_latent(audio_vae, waveform, sample_rate, frames):
    """取波形尾部 frames 帧对应样本并编码为音频 latent。

    样本数向下对齐 hop，使编码前的长度裁剪不产生亚步偏移。"""
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if waveform.ndim == 2:
        waveform = waveform[None]
    if int(sample_rate) != vae_sr:
        waveform = torchaudio.functional.resample(
            waveform, int(sample_rate), vae_sr)
    try:
        hop = int(audio_vae.downscale_ratio)
    except (TypeError, ValueError, AttributeError):
        hop = 800
    if hop < 1:
        hop = 800
    need = int(round(frames / float(FPS) * vae_sr))
    need -= need % hop
    length = int(waveform.shape[-1])
    if need > length:
        need = length - (length % hop)
    if need < hop:
        raise ValueError(
            "h3_motion_context: audio context window is empty (fewer than %d samples available)."
            % hop)
    z = audio_vae.encode(waveform[:1, ..., length - need:].movedim(1, -1))
    if z.ndim == 3:
        z = z.unsqueeze(0)
    return z


# ============================================================================
# 潜空间模式：直接从 AV 潜空间切片（跳过解码/重编码）
# ============================================================================

def _video_from_latent(latent):
    """从 H3 潜空间中取出视频流（24 通道 5D），不依赖流的排列顺序。"""
    parts = _streams_from_latent(latent)
    for part in parts:
        candidate = part if part.ndim != 4 else part.unsqueeze(0)
        if candidate.ndim == 5 and candidate.shape[1] == 24:
            return candidate
    raise ValueError(
        "h3_motion_context: no 24-channel 5D video stream found; stream shapes=%s."
        % ([tuple(p.shape) for p in parts],))


def _split_av_streams(latent):
    """把 H3 AV 潜空间拆成 (视频流, 音频流)，按通道数识别视频流而非假设顺序。"""
    parts = _streams_from_latent(latent)
    video = None
    audio = None
    for part in parts:
        candidate = part if part.ndim != 4 else part.unsqueeze(0)
        if video is None and candidate.ndim == 5 and candidate.shape[1] == 24:
            video = candidate
        elif audio is None:
            audio = part
    if video is None:
        raise ValueError(
            "h3_motion_context: no 24-channel 5D video stream found; stream shapes=%s."
            % ([tuple(p.shape) for p in parts],))
    if audio is None:
        raise ValueError(
            "h3_motion_context: the AV latent has no audio stream; connect the H3 sampler output.")
    if audio.ndim == 3:  # 未批量化 [C,2,T]
        audio = audio.unsqueeze(0)
    if audio.ndim != 4:
        raise ValueError("h3_motion_context: expected an audio latent of [B,C,2,T], got %s."
                         % (tuple(audio.shape),))
    return video, audio


def _steps_for_frames(n):
    """从周期位置 0 起恰好覆盖 n 个像素帧所需的潜空间步数。

    无整数步数覆盖 n 时返回 None。视频 VAE 步长按 1,4,4,4,4 像素帧交替，
    只有特定总数可达：1,5,9,13,17,18,…；本节点提供的 17/34/51/68
    恰好落在 5/10/15/20 步上。
    """
    k, covered = 0, 0
    period = len(FRAME_PER_TOKEN)
    while covered < n:
        covered += FRAME_PER_TOKEN[k % period]
        k += 1
    return k if covered == n else None


def _extend_latent_with_context(latent, context_frames):
    """在 AV 潜空间前面扩展上下文对应的 latent 步数。

    「往后加」模式核心：总潜空间 = 上下文帧 + 原内容，
    后置裁剪掉上下文后，原内容时长保持不变（不会变短）。

    Args:
        latent: 原始 AV 潜空间（视频流+音频流）
        context_frames: 上下文帧数（像素帧，如22）

    Returns:
        扩展后的 AV 潜空间
    """
    video, audio = _split_av_streams(latent)

    # 视频扩展步数：从周期位置0起覆盖 context_frames 所需的步数
    video_steps = _steps_for_frames(context_frames)
    if video_steps is None:
        # 无法精确匹配时，向下取最近的可达步数兜底
        video_steps = 0
        covered = 0
        period = len(FRAME_PER_TOKEN)
        while covered < context_frames:
            video_steps += 1
            covered += FRAME_PER_TOKEN[(video_steps - 1) % period]
        video_steps = max(0, video_steps - 1)

    # 音频扩展步数：按 40Hz/24fps 比例换算
    audio_steps = int(round(context_frames * FRAME_RESCALE))

    if video_steps <= 0 and audio_steps <= 0:
        return latent

    # 零填充视频 latent（前 context_frames 的实际内容由关键帧引导覆盖，
    # 采样器会根据引导重新生成，零值只是占位）
    if video_steps > 0:
        pad_video = torch.zeros(
            video.shape[0], video.shape[1], video_steps,
            video.shape[3], video.shape[4],
            dtype=video.dtype, device=video.device)
        new_video = torch.cat([pad_video, video], dim=2)
    else:
        new_video = video

    # 零填充音频 latent
    if audio_steps > 0:
        pad_audio = torch.zeros(
            audio.shape[0], audio.shape[1], audio.shape[2], audio_steps,
            dtype=audio.dtype, device=audio.device)
        new_audio = torch.cat([pad_audio, audio], dim=3)
    else:
        new_audio = audio

    # 保持输入的流容器类型：NestedTensor 或普通 list
    samples = latent["samples"]
    new_samples = (NestedTensor([new_video, new_audio])
                   if getattr(samples, "is_nested", False)
                   else [new_video, new_audio])
    new_latent = dict(latent)
    new_latent["samples"] = new_samples
    return new_latent


def _video_tail_from_latent(latent, n):
    """直接从生成的 H3 潜空间切出视频尾部 n 个像素帧，跳过 h264 解码与
    VAE 编码。返回 (blocks, offsets, covered)，形状与编码路径产物一致，
    下游无需改动。

    窗口不必从周期位置 0 起：offsets 是每个块在窗口内的真实帧起点（读自
    源潜空间中的实际位置），从组边界起得 1,4,4,4,4 累积位，中途起得
    4,4,4,1,4…，保证固定潜空间与写入的位置始终一致。节点只提供整组，
    其尾部窗口恰落在周期中间，因此这点很关键。
    """
    video = _video_from_latent(latent)
    total = int(video.shape[2])
    steps = _steps_for_frames(n)
    if steps is None:
        raise ValueError(
            "h3_motion_context: a %d frame window is not a whole number of "
            "latent steps, so it cannot be sliced from a latent. Use 17, 34, "
            "51 or 68, or unwire context_latent to encode pixels." % n)
    if steps > total:
        raise ValueError(
            "h3_motion_context: asked for %d latent steps, context_latent "
            "has %d." % (steps, total))
    start = total - steps
    covered = _pixel_frames(steps)
    if covered != n:
        raise RuntimeError(
            "h3_motion_context: %d steps cover %d frames, expected %d."
            % (steps, covered, n))
    base = _pixel_frames(start)
    offsets = [_pixel_frames(start + k) - base for k in range(steps)]
    blocks = [video[:1, :, start + k:start + k + 1].clone()
              for k in range(steps)]
    return blocks, offsets, covered


def _audio_tail_from_latent(latent, a_frames):
    """从 AV 潜空间尾部切出 a_frames 帧对应的音频步，返回 (尾段, 步数)。"""
    _, audio = _split_av_streams(latent)
    total_t = int(audio.shape[-1])
    rt = int(round(a_frames / float(FPS) * AUDIO_HZ))
    if rt > total_t:
        rt = total_t
    if rt < 1:
        raise ValueError("h3_motion_context: audio context window is empty")
    tail = audio[:1, ..., total_t - rt:].clone()
    return tail, rt


def _silence_audio_latent(audio_vae, audio_t):
    """把真实的零波形编码为恰好 audio_t 步的音频潜空间（潜空间直接填零不是静音）。"""
    hop = int(getattr(audio_vae, "downscale_ratio", 800))
    samples = int(audio_t) * hop
    waveform = torch.zeros(1, 2, samples)  # [B, 声道, 样本] 立体声数字静音
    z = audio_vae.encode(waveform.movedim(1, -1))
    if z.ndim == 3:
        z = z.unsqueeze(0)
    if int(z.shape[-1]) != int(audio_t):
        raise ValueError(
            "h3_motion_context: silent audio encoded to %d latent steps, expected %d."
            "Is the audio_vae port wired to an H3 audio VAE?"
            % (int(z.shape[-1]), int(audio_t)))
    return z[:1].clone()


# ============================================================================
# 上下文媒体标记与加载（自动索引 / 手动上传共用）
# ============================================================================

# 空标记键：片段序号为 0 / 文件未找到时，加载输出带此标记的空媒体，
# 运动上下文据此直通、不裁头
CONTEXT_EMPTY_MARKER = "_h3_motion_context_empty"
# 原因键：空标记的原因（first_clip / file_not_found）
CONTEXT_EMPTY_REASON = "_h3_motion_context_empty_reason"
# 细节键：原因细节（如未找到的片段序号）
CONTEXT_EMPTY_REASON_DETAIL = "_h3_motion_context_empty_reason_detail"
# 正常加载时携带的片段序号键，用于生成"已关联片段 N"提示
CONTEXT_CLIP_INDEX_KEY = "_h3_motion_context_clip_index"

# 尾段媒体文件名约定：存储位置目录下 clip_%05d.mp4（片段序号 2 → clip_00002.mp4）
CLIP_FILE_PREFIX = "clip"
CLIP_FILE_EXT = ".mp4"
# 加载上下文媒体时解码帧的最长边上限：超过该值先等比缩到最长边=1536 再参与
# 引导，降低解码量与后续 VAE 编码开销；未超限原样返回（字节不变），不破坏
# 链条内小分辨率尾段的逐字节精确。固定默认，不暴露参数。
CONTEXT_LOAD_MAX_SIDE = 1536


def _load_media_file(path, clip_index=None):
    """加载「H3 运动裁剪」保存的尾段媒体：.mp4 经 av 解码为像素帧+波形；
    旧版 .safetensors（uint8 帧+波形）仍兼容读取。

    返回 {"pixels": [t,H,W,3] float[0,1], "waveform": [1,2,L]（无音轨为 None）,
    "sample_rate": int}。
    """
    lower = (path or "").lower()
    if lower.endswith(".mp4"):
        return _read_mp4(path, clip_index=clip_index)
    return _read_st_media(path, clip_index=clip_index)


def _cap_longest_side(frames_u8):
    """把 uint8 视频帧等比缩到最长边 ≤ CONTEXT_LOAD_MAX_SIDE。

    仅当超上限时才缩放，未超限原样返回（字节不变）——链条内小分辨率尾段
    保持逐字节精确。支持单帧 [H,W,3] 与帧序列 [T,H,W,3]；解码循环里逐帧
    调用可在堆叠成大张量前先降内存。"""
    h, w = int(frames_u8.shape[-3]), int(frames_u8.shape[-2])
    if max(h, w) <= CONTEXT_LOAD_MAX_SIDE:
        return frames_u8
    ratio = CONTEXT_LOAD_MAX_SIDE / float(max(h, w))
    nh = max(int(h * ratio + 0.5), 2)
    nw = max(int(w * ratio + 0.5), 2)
    batched = frames_u8.ndim == 4
    x = frames_u8 if batched else frames_u8[None]
    x = x.float().div_(255.0).movedim(-1, 1)  # [*,3,H,W]
    y = comfy.utils.common_upscale(x, nw, nh, "area", "disabled")
    out = (y.movedim(1, -1).mul_(255.0).clamp_(0.0, 255.0)
           .round_().to(torch.uint8))
    return out if batched else out[0]


def _read_st_media(path, clip_index=None):
    """读取旧版 .safetensors 格式的尾段媒体（uint8 帧 + 音频波形）。"""
    if _st_load is None:
        raise RuntimeError("h3_motion_context: safetensors is not "
                           "available; cannot load context media.")
    data = _st_load(path)
    if "video" not in data or "audio" not in data:
        raise ValueError(
            "h3_motion_context: %s is not a context media file saved by H3 Motion Trim"
            " (video/audio data is missing)." % path)
    video = data["video"]
    # 与主路径一致：4D [T,H,W,3] 即帧序列本身，只有 5D [B,T,H,W,3] 才去批维
    if video.ndim == 5:
        video = video[0]
    if video.ndim == 3:
        video = video[None]
    if video.dtype != torch.uint8:
        raise ValueError(
            "h3_motion_context: %s is the legacy latent format; regenerate the segment with the new "
            "H3 Motion Trim node." % path)
    video = _cap_longest_side(video)  # 解码即统一缩放（超上限才缩）
    pixels = video.float().div_(255.0)
    wave = data["audio"]
    if wave.ndim == 3:
        wave = wave[:1]
    elif wave.ndim == 2:
        wave = wave[None]
    sample_rate = 32000
    if _st_safe_open is not None:
        try:
            with _st_safe_open(path, framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                sample_rate = int(meta.get("sample_rate", 32000))
                if clip_index is None and meta.get("clip_index"):
                    clip_index = int(meta["clip_index"])
        except Exception:
            pass
    out = {"pixels": pixels, "waveform": wave, "sample_rate": sample_rate}
    if clip_index is not None:
        out[CONTEXT_CLIP_INDEX_KEY] = clip_index
    return out


def _read_mp4(path, clip_index=None):
    """把「H3 运动裁剪」保存的 .mp4（音视频一体）解码为像素帧与波形。

    视频帧 → uint8 → [0,1] float 的 [t,H,W,3]；音频重采样为 float32 立体声
    [2,L]（保留容器原始采样率，由调用方后续转 32kHz）；无音轨时 waveform 为 None。"""
    import av
    video_frames = []
    audio_parts = []
    sample_rate = 32000
    container = av.open(path)
    try:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if video_stream is None:
            raise ValueError("h3_motion_context: %s has no video track." % path)
        resampler = None
        if audio_stream is not None:
            sample_rate = int(audio_stream.codec_context.sample_rate or 48000)
            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout="stereo", rate=sample_rate)
        # 视频/音频须在同一次 decode 中交错取帧：先取完单流会把文件读到 EOF，
        # 后续再 decode 另一流将拿不到任何帧
        targets = [s for s in (video_stream, audio_stream) if s is not None]
        for frame in container.decode(*targets):
            if isinstance(frame, av.VideoFrame):
                arr = frame.to_ndarray(format="rgb24")  # [H,W,3] uint8
                # 解码即统一缩放：逐帧等比缩到最长边 ≤ 1536（超上限才缩，
                # 在堆叠成大张量前先降内存），再参与引导
                video_frames.append(_cap_longest_side(
                    torch.from_numpy(np.ascontiguousarray(arr))))
            elif resampler is not None:
                for rf in resampler.resample(frame):
                    # to_ndarray 返回 [声道,样本]，且会按实际样本裁剪——
                    # 直接用 planes buffer 会连带对齐填充读到多余样本
                    nd = rf.to_ndarray()
                    audio_parts.append(torch.from_numpy(
                        np.ascontiguousarray(nd)))
        if resampler is not None:
            for rf in resampler.resample(None):  # 冲刷重采样器尾部
                nd = rf.to_ndarray()
                audio_parts.append(torch.from_numpy(
                    np.ascontiguousarray(nd)))
    finally:
        container.close()
    if not video_frames:
        raise ValueError("h3_motion_context: %s decoded to zero video frames." % path)
    pixels = torch.stack(video_frames, 0).float().div_(255.0)
    waveform = None
    if audio_parts:
        wave = torch.cat(audio_parts, 1)  # [声道, L]
        if wave.shape[0] == 1:  # 单声道提升为立体声
            wave = wave.repeat(2, 1)
        elif wave.shape[0] > 2:
            wave = wave[:2]
        waveform = wave.unsqueeze(0)  # [1,2,L]
    out = {"pixels": pixels, "waveform": waveform, "sample_rate": sample_rate}
    if clip_index is not None:
        out[CONTEXT_CLIP_INDEX_KEY] = clip_index
    return out


def _load_context_media(storage_dir, clip_index=1):
    """按 存储位置+片段序号 加载本地尾段媒体：序号 0（首片段）返回 first_clip 空标记；
    >0 按 存储位置/clip_%05d.mp4 加载，未找到时返回 file_not_found 空标记。
    两种空标记调用方均直通、不裁头。"""
    try:
        idx = int(clip_index)
    except (TypeError, ValueError):
        raise ValueError("h3_motion_context: clip_index must be an integer, got %r"
                         % (clip_index,))
    if idx == 0:
        return {CONTEXT_EMPTY_MARKER: True,
                CONTEXT_EMPTY_REASON: "first_clip"}
    try:
        path = _clip_file_path(storage_dir, idx)
    except FileNotFoundError:
        # 兜底：主「存储位置」目录缺失（参数错位）时，扫描 output 目录实际保存位置
        path = _find_clip_in_output(idx)
        if path is None:
            return {CONTEXT_EMPTY_MARKER: True,
                    CONTEXT_EMPTY_REASON: "file_not_found",
                    CONTEXT_EMPTY_REASON_DETAIL: str(idx)}
    return _load_media_file(path, clip_index=idx)


def _context_latent_fingerprint(storage_dir, clip_index, manual_upload, latent_mode=False):
    """IS_CHANGED 缓存指纹：手动上传用文件指纹；片段序号常量 0 输出确定性 0；
    否则对存储目录全部尾段媒体做综合指纹（内容变→指纹变→下游重跑；同内容→命中）；
    异常统一返回 NaN 保守重跑。潜空间模式下改为对 latent_*.safetensors 做指纹，
    并用对应的目录兜底扫描。"""
    if (manual_upload or "").strip():
        try:
            path = _resolve_manual_media_path(manual_upload)
            st = os.stat(path)
            return "manual:%s:%s:%s" % (path, st.st_mtime_ns, st.st_size)
        except Exception:
            return float("NaN")
    try:
        if int(clip_index) == 0:
            return 0
    except (TypeError, ValueError):
        pass
    try:
        fp = _dir_fingerprint(_build_latent_load_path(storage_dir)
                              if latent_mode else _build_load_path(storage_dir))
    except Exception:
        return float("NaN")
    # 与加载时的兜底扫描保持一致：主存储位置目录不存在（参数错位）时，
    # 改扫 output 目录下实际保存的文件做指纹，避免缓存漏跑/误缓存
    if fp.startswith("missing"):
        alt = (_find_latent_in_output(clip_index) if latent_mode
               else _find_clip_in_output(clip_index))
        if alt:
            try:
                st = os.stat(alt)
                return "found:%s:%d:%d" % (alt, st.st_mtime_ns, st.st_size)
            except OSError:
                return float("NaN")
    return fp


# ============================================================================
# 潜空间模式：本地 latent 存取（存储位置目录下 latent_%05d_.safetensors）
# ============================================================================

def _load_context_latent(storage_dir, clip_index=1, manual_upload=""):
    """上下文潜空间端口未连接时，按 存储位置+片段序号+手动上传 加载本地潜空间。

    - 手动上传非空：优先加载该文件，完全忽略存储位置与片段序号
      （即使序号为 0 也照样加载）；
    - 片段序号 0：链条第一个片段（无前序上下文），不读文件，输出带空标记；
    - 片段序号 >0：按 存储位置/latent_0000N_.safetensors 加载，文件未找到
      时输出带 file_not_found 空标记的潜空间，直通、不裁头。
    """
    if _st_load is None:
        raise RuntimeError("h3_motion_context: safetensors is not "
                           "available; cannot load latents.")
    manual_path = _resolve_manual_media_path(manual_upload)
    if manual_path is not None:
        data = _st_load(manual_path)
        if "video" not in data or "audio" not in data:
            raise ValueError(
                "h3_motion_context: %s is not an h3_motion_context latent "
                "(missing video/audio streams). Was it saved by the stock "
                "Save Latent node instead?" % manual_path)
        return {"samples": [data["video"], data["audio"]]}
    try:
        idx = int(clip_index)
    except (TypeError, ValueError):
        raise ValueError("h3_motion_context: clip_index must be an integer, got %r"
                         % (clip_index,))
    if idx == 0:
        return {"samples": [], CONTEXT_EMPTY_MARKER: True,
                CONTEXT_EMPTY_REASON: "first_clip"}
    try:
        path = _resolve_latent_path(_build_latent_load_path(storage_dir), idx)
    except FileNotFoundError:
        # 主「存储位置」解析失败：兜底扫描 output 目录。可能「存储位置」
        # 参数因工作流错位而错误（如被保存为 1 而非 H3-Mubu），但文件
        # 实际由「H3 运动裁剪」保存在输出目录的某个子目录中，扫描即可命中。
        path = _find_latent_in_output(idx)
        if path is None:
            return {"samples": [], CONTEXT_EMPTY_MARKER: True,
                    CONTEXT_EMPTY_REASON: "file_not_found",
                    CONTEXT_EMPTY_REASON_DETAIL: str(idx)}
    data = _st_load(path)
    if "video" not in data or "audio" not in data:
        raise ValueError(
            "h3_motion_context: %s is not an h3_motion_context latent "
            "(missing video/audio streams). Was it saved by the stock "
            "Save Latent node instead?" % path)
    return {"samples": [data["video"], data["audio"]],
            CONTEXT_CLIP_INDEX_KEY: idx}


def _save_av_latent(latent, storage_dir, clip_index):
    """将 AV 潜空间保存为 {存储位置}/latent_%05d_.safetensors。

    重新生成同一片段会覆盖自身的废弃文件，不会堆叠新文件。
    """
    if _st_save is None:
        raise RuntimeError("h3_motion_context: safetensors is not "
                           "available; cannot save latents.")
    video, audio = _split_av_streams(latent)
    video = video.cpu().contiguous()
    audio = audio.cpu().contiguous()
    # 文件前缀固定为 latent，用户只能设置存储目录（已校验在 output 内）
    loc = _resolve_storage_dir(storage_dir)
    rel_loc = os.path.relpath(loc, os.path.realpath(folder_paths.get_output_directory()))
    full_prefix = os.path.join(rel_loc, "latent")
    folder, filename, _, _, _ = folder_paths.get_save_image_path(
        full_prefix, folder_paths.get_output_directory())
    os.makedirs(folder, exist_ok=True)
    # 片段序号 2 -> latent_00002_.safetensors
    path = os.path.join(folder, "%s_%05d_.safetensors"
                        % (filename, int(clip_index)))
    _st_save({"video": video, "audio": audio}, path,
             metadata={"format": "h3_motion_context_av_v1"})


def _tail_portion_latent(delivered, tail_len):
    """从已裁头的交付潜空间尾部切出至多 tail_len 帧，供下一片段衔接。

    切点对齐整 VRF 组（17 的倍数），使尾段相位从步 0 开始；交付帧数不足时原样返回。
    """
    video, audio = _split_av_streams(delivered)
    total = _pixel_frames(int(video.shape[2]))
    m = max(0, int(tail_len))
    m -= m % 17
    cut = total - m if 0 < m < total else 0
    cut -= cut % 17  # 切点吸附整组边界（尾段长度随之微调，仍为可达帧数）
    if cut <= 0:
        return delivered
    # cut 为 17 的倍数 → 恰有整数步覆盖，切片后尾段相位锚定在步 0
    video_t = video[:, :, _steps_for_frames(cut):].clone()
    audio_t = audio[..., int(round(cut * FRAME_RESCALE)):].clone()
    # 与交付潜空间同款尾部对齐：音频步数收敛到尾段帧数 × 5/3（向上取整）
    want = int(math.ceil((total - cut) * FRAME_RESCALE))
    if int(audio_t.shape[-1]) > want:
        audio_t = audio_t[..., :want]
    samples = delivered["samples"]
    new_samples = (NestedTensor([video_t, audio_t])
                   if getattr(samples, "is_nested", False)
                   else [video_t, audio_t])
    out = dict(delivered)
    out["samples"] = new_samples
    return out


def _build_latent_load_path(storage_dir):
    """把用户输入的存储位置转换为内部路径前缀（存储位置/latent）。

    用户只设置目录名（如 H3-Mubu），文件前缀 latent 内部固定、不可改。
    """
    return os.path.join(_resolve_storage_dir(storage_dir), "latent")


def _resolve_latent_path(path, clip_index=1):
    """把加载器的路径输入解析为具体文件。

    接受两种形式（绝对路径或相对 ComfyUI 输出文件夹）：
      1. 文件路径      直接加载该文件；
      2. 文件前缀      与保存节点同款（如 "H3-Mubu/latent"），
                       clip_index 选择 {prefix}_0000N_.safetensors，
                       使加载与保存可用完全相同的默认值。
    """
    p = (path or "").strip().strip('"').strip("'")
    if not p:
        p = "H3-Mubu/latent"
    candidates = [p, os.path.join(folder_paths.get_output_directory(), p)]
    for c in candidates:
        if os.path.isfile(c):
            return c
        # 按文件前缀解析：如 "H3-Mubu/latent" → 在 H3-Mubu/ 下找
        # latent_*.safetensors（与保存节点默认值一致）
        dir_part = os.path.dirname(c)
        prefix = os.path.basename(c)
        if dir_part and prefix and os.path.isdir(dir_part):
            return _resolve_prefix(dir_part, prefix, int(clip_index))
    raise FileNotFoundError(
        "h3_motion_context: %r is neither a file nor a file "
        "prefix (also tried relative to the ComfyUI output directory)." % p)


def _resolve_prefix(dir_part, prefix, idx):
    """按文件名前缀解析潜空间文件（与保存节点的 filename_prefix 一致）。

    例：prefix="latent", idx=2 → latent_00002_.safetensors；同时兼容
    云端导出带任意后缀的文件名（latent_00002_etaar_1786585381.safetensors）。
    """
    pat = re.compile(r"^%s_%05d(?:_[^.]*)?\.safetensors$"
                     % (re.escape(prefix), int(idx)))
    pat_clip = re.compile(r"^%s_clip%03d\.safetensors$"
                          % (re.escape(prefix), int(idx)))
    files = [os.path.join(dir_part, f) for f in os.listdir(dir_part)
             if pat.match(f) or pat_clip.match(f)]
    if not files:
        raise FileNotFoundError(
            "h3_motion_context: no saved latent for clip %d "
            "(no %s_%05d_.safetensors in %s)."
            % (idx, prefix, idx, dir_part))
    return max(files, key=os.path.getmtime)


def _find_latent_in_output(idx):
    """兜底搜索：主「存储位置」解析失败时，扫描 ComfyUI 输出目录下所有
    子目录，查找文件名匹配 latent_%05d_.safetensors 的文件。

    用于「H3 运动上下文」自动索引模式——该模式依赖「存储位置」参数，
    而工作流中该参数可能因节点合并/参数错位而错误（例如被保存为数字
    1 而非 H3-Mubu）。只要文件实际存在于输出目录任意子目录（即「H3
    运动裁剪」保存的位置），就能找到，消除"未找到片段 N 文件"。
    命中多个时取修改时间最新的一个。
    """
    try:
        idx_i = int(idx)
    except (TypeError, ValueError):
        return None
    target = "latent_%05d_" % idx_i
    out = folder_paths.get_output_directory()
    if not out or not os.path.isdir(out):
        return None
    try:
        subs = sorted(os.listdir(out))
    except OSError:
        return None
    for sub in subs:
        subp = os.path.join(out, sub)
        if not os.path.isdir(subp):
            continue
        try:
            files = [os.path.join(subp, f) for f in os.listdir(subp)
                     if f.startswith(target) and f.endswith(".safetensors")]
        except OSError:
            continue
        if files:
            return max(files, key=os.path.getmtime)
    return None


# ============================================================================
# H3 运动上下文：把上一片段尾部媒体固定为本片段的关键帧引导
# ============================================================================

class H3ContextInjectPro:
    """把上一片段尾部画面/音频固定为本片段开头。

    「视频图像」：画面/音频经 VAE 编码为关键帧，追加进 minimax_keyframes；
    「潜空间」：直接切片上一段 AV 潜空间，要求分辨率一致、窗口为整 VRF 组。
    上下文来源：上传 / 端口 / 自动索引。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {
                    "tooltip": "Positive conditioning. This node appends keyframe "
                               "guides to it and outputs the result; can be chained "
                               "with official Add Guide and other H3 conditioning nodes."}),
                "latent": ("LATENT", {
                    "tooltip": "This clip's H3 AV latent (sampler or empty latent "
                               "node output). Only its shape is read (duration / "
                               "resolution / audio track length); content is not modified."}),
                "transition_mode": (["video_image", "latent"], {
                    "default": "video_image",
                    "tooltip": "Transition data path, two options. video_image — "
                               "decode the previous clip's tail media (.mp4), encode "
                               "it through the video VAE as the opening keyframe "
                               "guide, same path as the official Add Guide; "
                               "resolution may differ (scaled to this clip). latent — "
                               "slice directly from the previous clip's H3 AV latent "
                               "(.safetensors), skipping decode/re-encode with no "
                               "quality loss, but both clips must share resolution and "
                               "the window must be a whole VRF group (multiple of 17)."}),
                "mode": (["upload", "port", "auto_index"], {
                    "default": "auto_index",
                    "tooltip": "Context source, three options. upload — only use the "
                               "manually uploaded media file. port — only use the "
                               "context image / context audio (video_image mode) or "
                               "context latent (latent mode) port link (e.g. directly "
                               "connect the previous clip's H3 motion trim output). "
                               "auto_index — load the saved tail media locally by "
                               "storage_dir + clip_index."}),
                "enable_context": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Master switch. When off the conditioning passes "
                               "through with no fixed guide and outputs \"0:tail "
                               "length\" — this clip is generated fully independently, "
                               "but the trim node still saves the tail at the larger "
                               "of the two windows for the next clip to reuse."}),
                "storage_dir": ("STRING", {
                    "default": "H3-Mubu",
                    "tooltip": "Directory name loaded in auto_index mode "
                               "(subfolder under the ComfyUI output folder). Keep it "
                               "identical to the trim node's storage_dir to match "
                               "the saved file."}),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 9999,
                    "tooltip": "Clip index loaded in auto_index mode: use the same "
                               "index as the previous clip's trim save to match the "
                               "loaded file (clip_00002.mp4 style). 0 means the first "
                               "clip in the chain: no load, pass through."}),
                "context_length": (["5", "22"], {
                    "default": "5",
                    "tooltip": "Number of frames fixed to the opening of this clip."}),
                "audio_context_length": (["5", "22"], {
                    "default": "5",
                    "tooltip": "Audio duration fixed from the previous clip's tail "
                               "(converted by frame count)."}),
            },
            "optional": {
                "VAE": ("VAE", {
                    "tooltip": "H3 video VAE. Encodes the previous clip's tail frame "
                               "into a keyframe latent."}),
                "audio_vae": ("VAE", {
                    "tooltip": "H3 audio VAE. Encodes the previous clip's tail audio "
                               "waveform into a keyframe audio latent."}),
                "original_audio": ("AUDIO", {
                    "tooltip": "Original FLAC audio segment cut by TrimAudioDuration. "
                               "The first clip (clip_index=0) is passed through as-is; "
                               "from the second clip the opening seconds matching the "
                               "context length are trimmed to align with the picture. "
                               "Passed through to the H3 motion trim V2."}),
                # Hidden/unlinked context ports used by port mode (kept here so an
                # old workflow that links them still passes the input through).
                "context_image": ("IMAGE", {"tooltip": "Context image port (port mode)."}),
                "context_audio": ("AUDIO", {"tooltip": "Context audio port (port mode)."}),
                "context_latent": ("LATENT", {"tooltip": "Context latent port (latent mode)."}),
                "manual_upload": ("STRING", {"tooltip": "Manual upload path (upload mode)."}),
                "transition_margin": ("INT", {"default": 0, "min": 0, "max": 9999, "tooltip": "Transition margin in frames."}),
                # Legacy input-key aliases: registered as optional inputs so old
                # saved workflows that serialize these keys still deliver values.
                # The entry point normalizes them onto the English internal names.
                # UI labels and combo values are English; legacy Chinese values are
                # mapped in _normalize_inputs before any branch uses them.
                "条件化": ("CONDITIONING", {"display_name": "Conditioning (legacy)"}),
                "潜空间": ("LATENT", {"display_name": "Latent (legacy)"}),
                "衔接模式": (["video_image", "latent"],
                          {"display_name": "Transition mode (legacy)"}),
                "模式": (["upload", "port", "auto_index"],
                       {"display_name": "Mode (legacy)"}),
                "启用上下文": ("BOOLEAN", {"display_name": "Enable context (legacy)"}),
                "存储位置": ("STRING", {"display_name": "Storage folder (legacy)"}),
                "片段序号": ("INT", {"display_name": "Clip index (legacy)"}),
                "上下文长度": (["5", "22"], {"display_name": "Context length (legacy)"}),
                "音频上下文长度": (["5", "22"], {"display_name": "Audio context length (legacy)"}),
                "原音频": ("AUDIO", {"display_name": "Original audio (legacy)"}),
                "上下文图像": ("IMAGE", {"display_name": "Context image (legacy)"}),
                "上下文音频": ("AUDIO", {"display_name": "Context audio (legacy)"}),
                "上下文潜空间": ("LATENT", {"display_name": "Context latent (legacy)"}),
                "手动上传": ("STRING", {"display_name": "Manual upload (legacy)"}),
                "衔接余量": ("INT", {"display_name": "Transition margin (legacy)"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING", "AUDIO", "INT", "LATENT")
    RETURN_NAMES = ("conditioning", "trim_frames", "original_audio", "context_frames", "extended_latent")
    FUNCTION = "apply"
    CATEGORY = "Yuan Tool/MiniMax"
    DESCRIPTION = ("Fixes the previous clip's tail picture and audio as the opening "
                   "guide of this clip. Two data paths: video_image mode fully aligns "
                   "with the official Add Guide for MiniMax H3 (image encoded by the "
                   "video VAE, audio by the audio VAE, anchored at frame 0 and appended "
                   "to positive conditioning); latent mode slices directly from the "
                   "previous clip's AV latent tail, skipping decode/re-encode. Context "
                   "source supports upload / port / auto_index. trim_frames is output as "
                   "a \"state:length\" string (e.g. 1:22) for the trim node to parse.")

    # ── 几何守卫（20261115）──────────────────────────────────────────
    # 条件化链上可能残留上游（尤其一采）留下的关键帧/引用潜空间：它们的空间网格
    # 与本节点拿到的潜空间不一致时，模型侧打包行数会对不上，直接抛
    #   RuntimeError: shape mismatch ... all_video_rows[~img_update] = cond_video_rows
    # 因此注入前统一校正：网格不匹配的关键帧剔除；引用块声明尺寸与实际张量对齐，
    # 只声明尺寸却拿不出张量的引用块剔除（模型会为它预留行却没行可填）。
    @staticmethod
    def _guard_cond_geometry(cond, latent):
        try:
            cur = _video_from_latent(latent)
            th, tw = int(cur.shape[3]), int(cur.shape[4])
        except Exception:
            return cond, 0, 0
        dropped_kf = dropped_ref = 0
        cleaned = []
        for item in cond:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                cleaned.append(item)
                continue
            c = item[0]
            d = dict(item[1]) if isinstance(item[1], dict) else {}
            kfs = d.get("minimax_keyframes")
            if isinstance(kfs, (list, tuple)) and kfs:
                kept = []
                for kf in kfs:
                    lat = kf.get("latent") if isinstance(kf, dict) else None
                    if lat is None:
                        kept.append(kf)
                        continue
                    q = lat if lat.ndim == 5 else lat.unsqueeze(0)
                    if int(q.shape[3]) != th or int(q.shape[4]) != tw:
                        dropped_kf += 1
                        continue
                    kept.append(kf)
                if kept:
                    d["minimax_keyframes"] = kept
                else:
                    d.pop("minimax_keyframes", None)
            refs = d.get("minimax_refs")
            if isinstance(refs, (list, tuple)) and refs:
                kept_refs = []
                for r in refs:
                    if not isinstance(r, dict):
                        kept_refs.append(r)
                        continue
                    kind = r.get("kind")
                    lat = r.get("latent")
                    if kind in ("video", "video_audio", "image"):
                        if lat is None:
                            dropped_ref += 1
                            continue
                        q = lat if lat.ndim == 5 else lat.unsqueeze(0)
                        r = dict(r)
                        r["latent_t"] = int(q.shape[2])
                        r["latent_h"] = int(q.shape[3])
                        r["latent_w"] = int(q.shape[4])
                        kept_refs.append(r)
                    elif kind == "audio":
                        if r.get("audio_latent") is None and int(r.get("ref_audio_t", 0)) > 0:
                            dropped_ref += 1
                            continue
                        kept_refs.append(r)
                    else:
                        kept_refs.append(r)
                if kept_refs:
                    d["minimax_refs"] = kept_refs
                else:
                    d.pop("minimax_refs", None)
            cleaned.append([c, d])
        if dropped_kf or dropped_ref:
            print("[H3 Context Inject] geometry guard: dropped %d keyframes on a mismatched grid and %d reference blocks without a tensor"
                  " (left-over conditioning does not match this %dx%d latent)" % (dropped_kf, dropped_ref, tw, th), flush=True)
        return cleaned, dropped_kf, dropped_ref

    def apply(self, conditioning, latent, enable_context=True, mode="auto_index",
              storage_dir="H3-Mubu", clip_index=1, context_length="5",
              audio_context_length="5", transition_mode="video_image", VAE=None,
              audio_vae=None, original_audio=None, **kwargs):
        kwargs = _normalize_inputs(kwargs)
        conditioning = kwargs.get("conditioning", conditioning)
        latent = kwargs.get("latent", latent)
        enable_context = kwargs.get("enable_context", enable_context)
        mode = _map_enum_value("mode", kwargs.get("mode", mode))
        storage_dir = kwargs.get("storage_dir", storage_dir)
        clip_index = kwargs.get("clip_index", clip_index)
        context_length = kwargs.get("context_length", context_length)
        audio_context_length = kwargs.get("audio_context_length", audio_context_length)
        transition_mode = _map_enum_value("transition_mode", kwargs.get("transition_mode", transition_mode))
        original_audio = kwargs.get("original_audio", original_audio)
        manual_upload = kwargs.get("manual_upload", "")
        context_image = kwargs.get("context_image", None)
        context_audio = kwargs.get("context_audio", None)
        if transition_mode == "latent":
            raise ValueError("V2 nodes only support the video_image transition mode")
        # 注入前先剔除网格不匹配的关键帧/引用块，避免模型打包行数错位
        conditioning, _, _ = self._guard_cond_geometry(conditioning, latent)
        # 引导窗口与音频窗口的请求值；无上下文/直通路径下，尾段保存长度
        # 仍按两窗口较大值输出，保证下一片段有可衔接的媒体文件
        g_req = _snap_guide_frames(int(context_length or 0))
        a_req = int(audio_context_length or 0)
        idle_tail = max(g_req, a_req)
        # --- V2 新增：原音频裁剪 ---
        # V2: 原音频直接透传，不裁剪（时长对齐由 Trim V2 节点负责）
        out_audio = original_audio
        if not enable_context:
            return {"result": (conditioning, "0:%d" % idle_tail, out_audio, int(context_length), latent), "ui": {
                "h3_hint": "context disabled, pass-through"}}
        # 上下文来源由「模式」决定：上传（只用上传文件）/ 端口（只用连线）/ 自动索引
        if mode == "upload":
            if not (manual_upload or "").strip():
                raise ValueError(
                    "h3_motion_context: in upload mode, upload the context media first with the Upload Context "
                    "button (.mp4), or fill in the manual_upload path.")
            media = _load_media_file(_resolve_manual_media_path(manual_upload),
                                     clip_index=None)
            hint = "context file uploaded"
        elif mode == "port":
            if context_image is None:
                raise ValueError(
                    "h3_motion_context: in port mode the context_image "
                    "port must be connected.")
            waveform = None
            sample_rate = 32000
            if isinstance(context_audio, dict):
                waveform = context_audio.get("waveform")
                sample_rate = int(context_audio.get("sample_rate", 32000))
            media = {"pixels": context_image, "waveform": waveform,
                     "sample_rate": sample_rate}
            hint = "context linked"
        else:  # 自动索引
            media = _load_context_media(storage_dir, clip_index)
            if media.get(CONTEXT_EMPTY_MARKER):
                reason = media.get(CONTEXT_EMPTY_REASON, "first_clip")
                if reason == "file_not_found":
                    detail = media.get(CONTEXT_EMPTY_REASON_DETAIL, "?")
                    return {"result": (conditioning, "0:%d" % idle_tail, out_audio, int(context_length), latent), "ui": {
                        "h3_hint": "clip %s file not found" % detail}}
                return {"result": (conditioning, "0:%d" % idle_tail, out_audio, int(context_length), latent), "ui": {
                    "h3_hint": "clip 0, pass-through"}}
            hint = "linked clip %s file" % media.get(
                CONTEXT_CLIP_INDEX_KEY, "?")

        # 仅读取本片段形状：按通道数识别视频流，兼容 NestedTensor 与普通元组；
        # 纯视频 latent（无音频流）也允许，此时不做音频轨长度裁剪
        video = _video_from_latent(latent)
        audio_stream = None
        for part in _streams_from_latent(latent):
            candidate = part if part.ndim != 4 else part.unsqueeze(0)
            if candidate.ndim == 5 and candidate.shape[1] == 24:
                continue
            audio_stream = part
            break
        latent_t = int(video.shape[2])
        width = int(video.shape[4]) * 16
        height = int(video.shape[3]) * 16
        frame_count = _pixel_frames(latent_t)
        track_steps = int(audio_stream.shape[-1]) if audio_stream is not None else None

        pixels = media["pixels"]
        # 媒体像素约定 [T,H,W,3]；只有 5D [B,T,H,W,3] 才去掉批维，
        # 4D 本身就是帧序列，不能再截断
        if pixels.ndim == 5:
            pixels = pixels[0]
        elif pixels.ndim == 3:  # 单帧 [H,W,3] 补帧轴，交由下方帧数校验兜底
            pixels = pixels[None]
        available = int(pixels.shape[0])
        # 引导长度：min(请求,可用) 后吸附 17k+5（官方对多帧引导同款向下裁剪）
        g = _snap_guide_frames(min(g_req, available))
        if g < 5:
            raise ValueError(
                "h3_motion_context: the context media has only %d frames; at least 5 are required "
                "to fix the guide." % available)
        if g > frame_count:
            raise ValueError(
                "h3_motion_context: the %d-frame guide exceeds this clip's %d frames."
                % (g, frame_count))

        # 引导帧：取尾部 g 帧，按官方 Add Guide 同款 center 裁剪缩放到
        # 本片段分辨率，经视频 VAE 编码为关键帧 latent（编码时做逐通道均值
        # 往返偏色闭环补偿，切断链条逐段累积的发黄漂移）
        guide = _resize_guide(pixels[available - g:], width, height)
        if width % 16 or height % 16:
            raise ValueError(
                "h3_motion_context: this clip resolution %dx%d is not a multiple of 16; the guide "
                "cannot be encoded. Change the target resolution of the workflow."
                % (width, height))
        if VAE is None:
            raise ValueError(
                "h3_motion_context: video_image mode needs a VAE (H3 video "
                "VAE) to encode the guide picture; to skip decode/re-encode set transition_mode "
                "to latent.")
        try:
            keyframe = {"resolved_frame_index": 0,
                        "latent": _encode_guide_color_neutral(
                            VAE, guide, width, height, g)}
        except RuntimeError as e:
            raise RuntimeError(
                "h3_motion_context: VAE failed to encode the guide segment.\n"
                "  guide frame shape=%s (g=%d frames, target resolution %dx%d)\n"
                "  this clip video latent shape=%s (pixels %dx%d, %d frames total)\n"
                "  original error: %s\n"
                "Check that the H3 Motion Context latent input comes from the H3 sampler output "
                "and that the context picture resolution matches the clip (it is scaled to the clip resolution "
                "when it differs)."
                % (tuple(guide.shape), g, width, height,
                   tuple(video.shape), width, height, frame_count, e))

        # 音频引导：取尾部音频窗（帧数换算样本）经音频 VAE 编码，按官方规则裁到本片段音频轨剩余长度（frame_idx=0→全轨可用）
        a = 0
        waveform = media.get("waveform")
        if a_req > 0:
            if waveform is None or int(waveform.shape[-1]) < 1:
                raise ValueError(
                    "h3_motion_context: audio_context_length is above 0 but the current "
                    "context%s has no audio. Port mode needs context_audio connected, "
                    "or set audio_context_length to 0."
                    % ("" if mode == "port" else " file"))
            if audio_vae is None:
                raise ValueError(
                    "h3_motion_context: audio_context_length above 0 requires "
                    "audio_vae (the H3 audio VAE).")
            if waveform.ndim == 2:
                waveform = waveform[None]
            sr = int(media.get("sample_rate") or 32000)
            avail_frames = int(waveform.shape[-1]) / float(sr) * FPS
            # 音频锚窗上限收窄到画面锚窗 g：音频引导不应覆盖出画面引导之外
            # （否则该区段只有音频、无画面可对应，且下方裁剪量 max(g,a) 会
            # 白白多裁 a-g 帧新画面）
            a = min(a_req, int(avail_frames), g)
            if a < 1:
                raise ValueError(
                    "h3_motion_context: the context audio is shorter than one frame; the audio guide "
                    "cannot be fixed.")
            z = _tail_audio_latent(audio_vae, waveform, sr, a)
            if track_steps is not None and int(z.shape[-1]) > track_steps:
                z = z[..., :track_steps].clone()
            keyframe["audio_latent"] = z

        # 裁剪量：覆盖画面引导窗与音频窗的较大值——音频窗比画面窗长时只裁
        # 画面窗会让固定音频泄漏进交付部分
        cut = max(g, a)
        if cut >= frame_count:
            raise ValueError(
                "h3_motion_context: the %d-frame trim reaches or exceeds this clip's %d frames."
                "Reduce context_length or audio_context_length."
                % (cut, frame_count))

        # 追加进正向条件化（与官方 Add Guide 相同：读取已有列表、追加、
        # 整表写回，可与官方引导节点自由混用）
        keyframes = list(conditioning[0][1].get("minimax_keyframes", []))
        keyframes.append(keyframe)
        out = node_helpers.conditioning_set_values(
            conditioning, {"minimax_keyframes": keyframes})
        if a > 0:
            hint += " (with audio)"
        # 「往后加」核心：扩展潜空间，总长度 = 上下文帧 + 原内容，
        # 后置裁剪掉上下文后，原内容时长保持不变（不会变短）
        extended_latent = _extend_latent_with_context(latent, cut)
        hint += ", latent extended by %d frames" % cut
        return {"result": (out, "1:%d" % cut, out_audio, int(context_length), extended_latent), "ui": {
            "h3_hint": hint}}

    @classmethod
    def VALIDATE_INPUTS(cls, transition_mode="video_image", mode="auto_index", **kwargs):
        # Legacy Chinese VALUES are accepted here so graphs saved before the
        # dropdowns were translated still validate; they are normalized in
        # `apply()` via `_normalize_inputs`. Same normalization is applied here,
        # otherwise the raw persisted value (`视频图像` / `自动索引`) would be
        # rejected before apply() ever runs.
        kwargs = _normalize_inputs(kwargs)
        transition_mode = _map_enum_value(
            "transition_mode", kwargs.get("transition_mode", transition_mode))
        mode = _map_enum_value("mode", kwargs.get("mode", mode))
        if transition_mode not in ("video_image", "latent"):
            return "transition_mode must be video_image or latent (got %r)" % (transition_mode,)
        if mode not in ("upload", "port", "auto_index"):
            return "mode must be upload, port or auto_index (got %r)" % (mode,)
        return True

    def _apply_latent(self, conditioning, latent, enable_context, mode, storage_dir,
                      clip_index, context_length, audio_context_length, transition_margin,
                      audio_vae, context_latent, manual_upload, original_audio=None):
        """潜空间衔接：直接从上一片段的 AV 潜空间切片，不做解码/重编码。

        要求分辨率一致、窗口为整 VRF 组；内部锚点与关键帧/引用共存由布局、载荷两补丁支持。
        """
        out_audio = original_audio
        if not enable_context:
            # 直通：尾段保存长度固定一个整组（17 帧）
            return {"result": (conditioning, "0:17", out_audio, int(context_length)), "ui": {
                "h3_hint": "context disabled, pass-through"}}
        # 上下文来源由「模式」决定：上传（只用上传文件）/ 端口（只用连线）/ 自动索引
        if mode == "upload":
            if not (manual_upload or "").strip():
                raise ValueError(
                    "h3_motion_context: in upload mode, upload the latent first with the Upload Context "
                    "button (.safetensors latent), or fill in the manual_upload path.")
            context_latent = _load_context_latent(storage_dir, clip_index, manual_upload)
        elif mode == "port":
            if context_latent is None:
                raise ValueError(
                    "h3_motion_context: in port mode the context_latent "
                    "port must be connected.")
        else:  # 自动索引
            context_latent = _load_context_latent(storage_dir, clip_index, "")
        # 第一个片段：上下文潜空间带空标记（片段序号 0 / 文件未找到），
        # 无前序上下文，条件化直通、裁 0，并在节点下方显示提示
        if isinstance(context_latent, dict) and context_latent.get(
                CONTEXT_EMPTY_MARKER):
            reason = context_latent.get(CONTEXT_EMPTY_REASON, "first_clip")
            if reason == "file_not_found":
                detail = context_latent.get(CONTEXT_EMPTY_REASON_DETAIL, "?")
                return {"result": (conditioning, "0:17", out_audio, int(context_length)), "ui": {
                    "h3_hint": "clip %s file not found" % detail}}
            return {"result": (conditioning, "0:17", out_audio, int(context_length)), "ui": {
                "h3_hint": "clip 0, pass-through"}}

        video = _video_from_latent(latent)
        latent_t = int(video.shape[2])
        width = int(video.shape[4]) * 16
        height = int(video.shape[3]) * 16
        frame_count = _pixel_frames(latent_t)

        # 潜空间不可缩放：直接从上片段 AV latent 切片视频尾部（跳过解码/编码）
        src_video = _video_from_latent(context_latent)
        if (int(src_video.shape[4]) * 16 != width
                or int(src_video.shape[3]) * 16 != height):
            # 分辨率不一致时无法在同一 latent 网格上拼接前段画面/声音，
            # 跳过上下文，本次作为独立片段直通（效果等同重启链条）
            return {"result": (conditioning, "0:17", out_audio, int(context_length)), "ui": {
                "h3_hint": "resolution mismatch, skipped"}}
        _ensure_layout_patch()
        if int(src_video.shape[1]) != int(video.shape[1]):
            raise ValueError(
                "h3_motion_context: the context latent has %d channels, this clip has %d."
                "It is not an H3 video latent from the same model."
                % (int(src_video.shape[1]), int(video.shape[1])))

        available = _pixel_frames(int(src_video.shape[2]))
        n = min(int(context_length), available)
        if n < 5:
            raise ValueError(
                "h3_motion_context: the context latent has only %d frames; the minimum guide window is 5."
                % available)
        # 切片前对齐到整组网格，使切出的帧正好是整 VRF 组覆盖的帧
        n = next((g for g in VIDEO_RUN_GRID if g <= n), 0)

        # 衔接余量：在锚定窗之外、可见剪起点之前多留一段整组长度的沉降区
        margin = int(transition_margin or 0)
        # 裁剪量取画面窗、音频窗、画面窗+衔接余量 的较大值并吸附整组
        trim_frames = next((g for g in VIDEO_RUN_GRID
                            if g <= max(n, int(audio_context_length), n + margin)), 0)
        if trim_frames < 5:
            raise RuntimeError(
                "h3_motion_context: no trim length can be chosen from VIDEO_RUN_GRID;"
                "check that the node matches this H3 VAE.")

        if n >= frame_count:
            raise ValueError(
                "h3_motion_context: cannot anchor %d frames into a clip with only %d frames;"
                "the anchor window must be far shorter than the clip." % (n, frame_count))
        if trim_frames >= frame_count:
            raise ValueError(
                "h3_motion_context: transition_margin makes the %d-frame trim reach or exceed this clip's "
                "%d frames. Reduce transition_margin or the latent context length."
                % (trim_frames, frame_count))
        if _steps_for_frames(n) is None:
            # 节点提供的窗口都是完整步数，到达这里说明网格变了
            raise RuntimeError(
                "h3_motion_context: the %d-frame window is not a whole number of latent steps."
                "VIDEO_RUN_GRID no longer matches this VAE; rendering is refused to avoid seam misalignment." % n)

        blocks, offsets, covered = _video_tail_from_latent(context_latent, n)
        span = covered
        indices = ([o - span for o in offsets] if ANCHOR_MODE == "before"
                   else list(offsets))
        # 追加到已有 keyframes（而非整表替换），可与其他关键帧节点混用
        existing_keyframes = list(conditioning[0][1].get("minimax_keyframes", []))
        keyframes = existing_keyframes + [
            {"resolved_frame_index": 0, MC_KEY: p, "latent": blk}
            for p, blk in zip(indices, blocks)
        ]
        values = {"minimax_keyframes": keyframes,
                  "minimax_frame_count": frame_count}

        # 音频上下文：大于 0 时切上下文潜空间尾部声音；为 0 且连接音频 VAE 时
        # 固定真实编码的静音，避免固定画面诱导模型带出上一片段的声音
        audio_ref = None
        audio_silent = False
        if int(audio_context_length) > 0:
            audio_latent, ref_audio_t = _audio_tail_from_latent(
                context_latent, int(audio_context_length))
            audio_ref = {"kind": "audio", "ref_audio_t": ref_audio_t,
                         "audio_latent": audio_latent}
        elif audio_vae is not None:
            ref_audio_t = int(round(span * FRAME_RESCALE))
            audio_ref = {"kind": "audio", "ref_audio_t": ref_audio_t,
                         "audio_latent": _silence_audio_latent(
                             audio_vae, ref_audio_t)}
            audio_silent = True
        # 只有关键帧与引用需要共存时才安装载荷补丁
        if audio_ref is not None or (conditioning and conditioning[0][1].get("minimax_refs")):
            _ensure_payload_patch()
        if audio_ref is not None:
            if AUDIO_MODE == "timeline":
                # 音频窗口尾端与「运动裁剪」的音频裁剪量用同一表达式，
                # 使固定窗口整体落在被裁头部内
                end_frame = float(trim_frames if ANCHOR_MODE == "head" else 0)
                end_coord = int(round(end_frame * FRAME_RESCALE))
                audio_ref[MC_AUDIO_KEY] = end_coord / FRAME_RESCALE
            # APPEND 而非赋值：Ref2VA 条件化可能已携带图自身的引用块
            out = node_helpers.conditioning_set_values(conditioning, values)
            out = node_helpers.conditioning_set_values(
                out, {"minimax_refs": [audio_ref]}, append=True)
        else:
            # 音频上下文为 0 且未连接音频 VAE：不安装音频引用，模型自由生成
            out = node_helpers.conditioning_set_values(conditioning, values)

        trim = trim_frames if ANCHOR_MODE == "head" else 0
        trim_str = ("1:%d" % trim) if trim > 0 else "0:17"
        clip_idx = (context_latent.get(CONTEXT_CLIP_INDEX_KEY)
                    if isinstance(context_latent, dict) else None)
        hint = (("linked clip %s file" % clip_idx) if clip_idx is not None
                else "context linked")
        if audio_silent:
            hint += ", audio context = silence"
        return {"result": (out, trim_str, out_audio, int(context_length)), "ui": {"h3_hint": hint}}

    @classmethod
    def IS_CHANGED(cls, mode="auto_index", storage_dir="H3-Mubu", clip_index=1,
                   manual_upload="", transition_mode="video_image", **kwargs):
        # IS_CHANGED 只能拿 widget 值、无法感知端口连线：端口模式返回 0、按输入数据
        # 变化正常重跑；上传/自动索引模式按本地文件指纹判定（潜空间模式扫
        # latent_*.safetensors，视频图像模式扫 clip_*.mp4）。**kwargs 兼容其余端口值。
        kwargs = _normalize_inputs(kwargs)
        mode = _map_enum_value("mode", kwargs.get("mode", mode))
        storage_dir = kwargs.get("storage_dir", storage_dir)
        clip_index = kwargs.get("clip_index", clip_index)
        manual_upload = kwargs.get("manual_upload", manual_upload)
        transition_mode = _map_enum_value("transition_mode", kwargs.get("transition_mode", transition_mode))
        if mode == "port":
            return 0
        return _context_latent_fingerprint(storage_dir, clip_index, manual_upload,
                                           latent_mode=(transition_mode == "latent"))


# ============================================================================
# H3 运动裁剪：解码 AV 潜空间为图像+音频，裁头输出并保存尾段媒体
# ============================================================================

class H3ContextTrimPro:
    """按「裁剪帧数」对 AV 潜空间做两段式裁切，输出槽随「衔接模式」切换。

    - 视频图像：解码为图像+音频后按像素裁切，尾段存 clip_%05d.mp4，输出 IMAGE+AUDIO；
    - 潜空间：直接在 AV 潜空间按整 VRF 组裁切，尾段存 latent_%05d_.safetensors，输出 LATENT；
    - 解码模式：只解码，不裁切、不存盘。

    尾段供下一片段「H3 运动上下文」加载衔接。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {
                    "tooltip": "The H3 sampler's AV latent (carries both video and "
                               "audio streams). Decoded then cropped in video_image "
                               "mode; cropped directly on the latent in latent mode."}),
                # transition_mode is placed as the first widget, matching the context
                # node's same-named parameter position.
                "transition_mode": (["video_image", "decode", "latent"], {
                    "default": "video_image",
                    "tooltip": "Processing path, three options. video_image — decode "
                               "to image+audio then crop, output IMAGE+AUDIO, save the "
                               "tail as .mp4; resolution may differ from the next clip. "
                               "decode_only — same source but decode only, no crop: "
                               "outputs the whole IMAGE+AUDIO, neither cropping the head "
                               "nor saving to disk; the trim_frames port together with "
                               "clip_index / save_local / storage_dir are hidden by the "
                               "front end (this option is node-specific and need not match "
                               "the context node's transition_mode). latent — crop the "
                               "AV latent directly, output LATENT, save the tail as "
                               ".safetensors, no quality loss but both clips must share "
                               "resolution."}),
                "clip_index": ("INT", {
                    "default": 1, "min": 1, "max": 9999,
                    "tooltip": "This clip's index in the chain. video_image mode 2 "
                               "saves to clip_00002.mp4; latent mode saves to "
                               "latent_00002_.safetensors, repeated generations overwrite "
                               "the original file; the next clip's context node uses the "
                               "same clip_index to match the loaded file."}),
                "save_local": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Tail-save master switch. On: save the tail at the "
                               "trim-frames length (1:22→22 frames, 0:22→22 frames; even "
                               "when disabled it is saved for the next clip to reuse). "
                               "Off: output only, no file is generated, output ports are "
                               "unaffected. When the trim_frames port is not connected, "
                               "neither cropping nor saving happens and this switch does "
                               "not apply."}),
                "storage_dir": ("STRING", {
                    "default": "H3-Mubu",
                    "tooltip": "Subfolder name under the ComfyUI output directory. The "
                               "next clip's context node uses the same storage_dir to "
                               "match the loaded file."}),
            },
            "optional": {
                # forceInput inputs produce no same-name widget on the front end (only a
                # data port); when the port is not linked the field is absent from the
                # execution prompt — declaring it required would raise a missing-input
                # error. So it stays optional: when unlinked the backend gets None and
                # treats it as unlinked (no head crop, no tail save, no error). Placed
                # first in optional so the data-port order stays latent(0)/trim_frames
                # (1)/VAE(2)/audio_vae(3), and old workflow links do not shift.
                "trim_frames": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Force input port (read-only), connected to the context "
                               "node's trim-frames output: 1:22 = context enabled (crop "
                               "22 head frames, save 22 tail frames); 0:22 = disabled / "
                               "first clip (no head crop, still save 22 tail frames to "
                               "reuse). A bare number also works (enabled semantics: head "
                               "crop and tail equal that value). Unlinked: no head crop, "
                               "no tail save (equal to not saving locally), no error."}),
                "VAE": ("VAE", {
                    "tooltip": "H3 video VAE (video_image mode only). Decodes the latent "
                               "video stream into pixel frames."}),
                "audio_vae": ("VAE", {
                    "tooltip": "H3 audio VAE (video_image mode only). Decodes the latent "
                               "audio stream into a waveform."}),
                "original_audio": ("AUDIO", {
                    "tooltip": "Trimmed original FLAC audio passed through from the "
                               "context node V2. Output as-is and feed to the VHS video "
                               "composite audio input."}),
                # Legacy Chinese input-key aliases, optional, for old saved workflows.
                "潜空间": ("LATENT", {"display_name": "Latent (legacy)"}),
                "衔接模式": (["video_image", "decode", "latent"],
                          {"display_name": "Transition mode (legacy)"}),
                "片段序号": ("INT", {"display_name": "Clip index (legacy)"}),
                "保存到本地": ("BOOLEAN", {"display_name": "Save locally (legacy)"}),
                "存储位置": ("STRING", {"display_name": "Storage folder (legacy)"}),
                "裁剪帧数": ("STRING", {"forceInput": True,
                                     "display_name": "Trim frames (legacy)"}),
                "原音频": ("AUDIO", {"display_name": "Original audio (legacy)"}),
            },
        }

    # 输出槽类型/顺序由前端按「衔接模式」重建（视频图像：IMAGE+AUDIO；
    # 潜空间：LATENT）。此处声明为 AnyType 通配，避免静态声明与实际输出槽
    # 不一致；隐含模式（未加载前端脚本）下第 0 槽即潜空间输出。
    RETURN_TYPES = ("*", "*", "AUDIO")
    RETURN_NAMES = ("image", "audio", "original_audio")
    FUNCTION = "trim"
    OUTPUT_NODE = True
    CATEGORY = "Yuan Tool/MiniMax"
    DESCRIPTION = ("Two-stage crop of the H3 sampler's AV latent by the trim-frames "
                   "string \"state:length\" output by the context node; the tail is "
                   "saved for the next clip to reuse. video_image mode decodes to "
                   "image+audio then crops by pixels, outputting image/audio; latent mode "
                   "crops directly by whole VRF group, outputting latent; decode_only mode "
                   "decodes without cropping, outputting the whole image/audio.")

    @classmethod
    def VALIDATE_INPUTS(cls, transition_mode="video_image", **kwargs):
        # Legacy Chinese VALUES stay valid for graphs saved before the translation:
        # normalize them exactly like trim() does, or the persisted `视频图像`
        # would be rejected before the node ever runs.
        kwargs = _normalize_inputs(kwargs)
        transition_mode = _map_enum_value(
            "transition_mode", kwargs.get("transition_mode", transition_mode))
        if transition_mode not in ("video_image", "decode", "latent"):
            return ("transition_mode must be video_image, decode or latent (got %r)"
                    % (transition_mode,))
        return True

    def trim(self, latent, trim_frames=None, clip_index=1, save_local=True,
             storage_dir="H3-Mubu", transition_mode="video_image", VAE=None, audio_vae=None,
             original_audio=None, **kwargs):
        kwargs = _normalize_inputs(kwargs)
        latent = kwargs.get("latent", latent)
        trim_frames = kwargs.get("trim_frames", trim_frames)
        clip_index = kwargs.get("clip_index", clip_index)
        save_local = kwargs.get("save_local", save_local)
        storage_dir = kwargs.get("storage_dir", storage_dir)
        transition_mode = _map_enum_value("transition_mode", kwargs.get("transition_mode", transition_mode))
        original_audio = kwargs.get("original_audio", original_audio)
        if transition_mode == "latent":
            return (self._trim_latent(latent, trim_frames, clip_index,
                                      save_local, storage_dir, original_audio),)
        if VAE is None:
            raise ValueError(
                "h3_motion_context: video_image mode needs a VAE (H3 video VAE) "
                "to decode the AV latent; to slice the latent directly set "
                "transition_mode to latent.")
        if audio_vae is None:
            raise ValueError(
                "h3_motion_context: video_image mode needs audio_vae "
                "(the H3 audio VAE) to decode the audio stream; to slice the latent "
                "directly set transition_mode to latent.")
        # 「解码模式」：只走「视频图像」的解码段，不裁头、不存盘。前端在此模式已移除
        # 「裁剪帧数」输入端口并隐藏「片段序号」「保存到本地」「存储位置」，故这里
        # 不读这些参数，原样输出整段图像+音频。
        if transition_mode == "decode":
            return self._decode_only(latent, VAE, audio_vae, original_audio)
        # 解析裁剪帧数字符串"状态:长度"："1:22"→裁头22帧且尾段存22帧；"0:22"→不裁头、
        # 尾段仍存22帧供衔接；兼容纯数字手填输入（按启用语义：n=tail=该值）。
        # 端口未接入：forceInput 输入由前端直接建数据端口、没有同名 widget，未连线时
        # 该字段不会出现在执行提示里，后端收到 None → 归一化为空串，落到下面的纯数字
        # 分支得 n=tail=0：不裁头、不保存尾段（等于不保存本地），也不会报错。
        s = "" if trim_frames is None else str(trim_frames).strip()
        if ":" in s:
            state_str, _, len_str = s.partition(":")
            try:
                state = int(state_str or "1")
            except ValueError:
                state = 1
            try:
                maxlen = int(len_str or "0")
            except ValueError:
                maxlen = 0
            if state:
                n, tail = maxlen, maxlen
            else:
                n, tail = 0, maxlen
        else:
            try:
                n = int(float(s or 0))
            except ValueError:
                n = 0
            tail = n
        n = max(0, n)
        tail = max(0, tail)
        # 像素域裁切：任意帧数均可，无需吸附整组（无 VRF 相位约束）
        pixels, wave, sample_rate = self._decode_av(latent, VAE, audio_vae)
        total = int(pixels.shape[0])
        if n >= total:
            raise ValueError(
                "h3_motion_context: asked to trim %d frames from a %d frame "
                "clip" % (n, total))
        audio_cut = int(round(n / float(FPS) * sample_rate))
        audio_cut = min(audio_cut, int(wave.shape[-1]))
        delivered_pixels = pixels[n:]
        delivered_wave = wave[..., audio_cut:]
        # V2: 按原音频时长裁掉画面末尾多余帧，保证画面=音频时长（无缝拼接）
        if original_audio is not None:
            try:
                _owf = original_audio.get("waveform")
                _osr = int(original_audio.get("sample_rate", 32000))
                if _owf is not None and _osr > 0:
                    _audio_sec = float(_owf.shape[-1]) / float(_osr)
                    _target_frames = int(round(_audio_sec * FPS))
                    _has = int(delivered_pixels.shape[0])
                    if _has > _target_frames:
                        delivered_pixels = delivered_pixels[:_target_frames]
                    elif _has < _target_frames:
                        # 画面不够长：复制最后一帧补够，保持时长对齐
                        _pad = _target_frames - _has
                        _last = delivered_pixels[-1:].clone()
                        delivered_pixels = torch.cat(
                            [delivered_pixels, _last.repeat(_pad, 1, 1, 1)], dim=0)
            except Exception:
                pass
        # 第二次裁切（受「保存到本地」开关控制）：在交付部分尾部按解析长度再切后段存盘，
        # 供下一片段「H3 运动上下文」取尾部窗口；交付帧数不足时保存整个交付部分。
        if save_local and tail > 0:
            t_frames = min(tail, total - n)
            tail_pixels = delivered_pixels[delivered_pixels.shape[0] - t_frames:]
            tail_samples = int(round(t_frames / float(FPS) * sample_rate))
            tail_samples = min(tail_samples, int(delivered_wave.shape[-1]))
            tail_wave = (delivered_wave[..., delivered_wave.shape[-1] - tail_samples:]
                         if tail_samples > 0 else delivered_wave[..., :0])
            _save_av_media(tail_pixels, tail_wave, sample_rate,
                           storage_dir, clip_index)
        return (delivered_pixels,
                {"waveform": delivered_wave, "sample_rate": sample_rate},
                original_audio)

    def _decode_av(self, latent, VAE, audio_vae):
        """AV 潜空间 → 像素帧与波形（「视频图像」与「解码模式」共用的解码段）。

        返回 (pixels [T,H,W,3], wave [B,2,L], sample_rate)。"""
        video, audio = _split_av_streams(latent)
        # 解码：视频流 → [T,H,W,3] 像素帧；音频流 → [1,2,L] 波形
        # （VAE 包装器 decode 返回 [B,L,2]，movedim 回 ComfyUI AUDIO
        # 约定的 [B,声道,样本]）
        pixels = VAE.decode(video)
        if pixels.ndim == 5:
            pixels = pixels[0]
        sample_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
        wave = audio_vae.decode(audio)
        if wave.ndim == 3:
            wave = wave.movedim(1, -1)  # [1,L,2] → [1,2,L]
        elif wave.ndim == 2:
            wave = wave[None].movedim(1, -1)  # [L,2] → [1,2,L]
        return pixels, wave, sample_rate

    def _decode_only(self, latent, VAE, audio_vae, original_audio=None):
        """「解码模式」：把整段 AV 潜空间解码为图像+音频，不裁切、不存盘。"""
        pixels, wave, sample_rate = self._decode_av(latent, VAE, audio_vae)
        return (pixels, {"waveform": wave, "sample_rate": sample_rate}, original_audio)

    def _trim_latent(self, latent, trim_frames=None, clip_index=1,
                     save_local=True, storage_dir="H3-Mubu", original_audio=None):
        # 「潜空间」模式：不解码，直接在 AV 潜空间上裁切。解析裁剪帧数字符串
        # "状态:长度"："1:34"=启用上下文 → 头部裁 34 帧、尾段保存 34 帧；
        # "0:17"=未启用/无上下文 → 不裁头、尾段仍保存 17 帧供衔接。
        # 兼容纯数字输入（手填）→ 按启用语义：n=tail=该值
        # 端口未接入（后端收到 None）→ 归一化为空串：n=tail=0，不裁头、不保存尾段，
        # 也不会报错。
        s = "" if trim_frames is None else str(trim_frames).strip()
        if ":" in s:
            state_str, _, len_str = s.partition(":")
            try:
                state = int(state_str or "1")
            except ValueError:
                state = 1
            try:
                maxlen = int(len_str or "0")
            except ValueError:
                maxlen = 0
            if state:
                n, tail = maxlen, maxlen
            else:
                n, tail = 0, maxlen
        else:
            try:
                n = int(float(s or 0))
            except ValueError:
                n = 0
            tail = n
        n = max(0, n)
        # 向下吸附到最近的整组（17 的倍数）：非整组裁切会打乱剩余潜空间的
        # VRF 相位导致闪烁；小于 17 时吸附为 0（不裁剪，原样直通）
        n -= n % 17
        tail = max(0, tail)
        tail -= tail % 17
        video, audio = _split_av_streams(latent)
        total = _pixel_frames(int(video.shape[2]))
        if n >= total:
            raise ValueError(
                "h3_motion_context: asked to trim %d frames from a %d frame clip"
                % (n, total))
        # 前 n 帧覆盖的视频 latent 步数（每步覆盖 1/4/4/4/4 帧交替）
        k, removed = 0, 0
        period = len(FRAME_PER_TOKEN)
        while removed < n:
            removed += FRAME_PER_TOKEN[k % period]
            k += 1
        video = video[:, :, k:].clone()
        # 音频流按 40Hz/24fps = 5/3 同步裁掉头部步数
        audio_cut = int(round(removed * FRAME_RESCALE))
        audio = audio[..., audio_cut:].clone()
        # 尾部对齐固定开启：把音频潜空间截断到恰好等于剩余帧数 × 5/3 步，
        # 消除 H3 音频网格向上取整在每个衔接处累积的约 8ms 额外声音
        rem_frames = total - removed
        want = int(math.ceil(rem_frames * FRAME_RESCALE))
        have = int(audio.shape[-1])
        if have > want:
            audio = audio[..., :want]
        # 保持输入的流容器类型：NestedTensor 或普通 list
        samples = latent["samples"]
        new_samples = (NestedTensor([video, audio])
                       if getattr(samples, "is_nested", False)
                       else [video, audio])
        out = dict(latent)
        out["samples"] = new_samples
        # 第二次裁切（保存与否仅由「保存到本地」开关控制）：在第一次裁头
        # 结果的尾部按解析出的长度再切一段（保留后段）保存到本地，供下一
        # 片段「H3 运动上下文」取尾部窗口（连线传入或本地自动加载）。未启用
        # 上下文（"0:17"）时裁 0 帧但尾段仍保存 17 帧，保证链条任何配置下
        # 下一片段都有可衔接的上下文文件
        if save_local and tail > 0:
            _save_av_latent(_tail_portion_latent(out, tail),
                            storage_dir, clip_index)
        return (out, original_audio)


def _save_av_media(pixels, waveform, sample_rate, storage_dir, clip_index):
    """把尾段媒体（像素帧+音频波形）混流存为 {输出}/{存储位置}/clip_%05d.mp4。

    视频用 libx264 无损模式（yuv444p + crf 0），音频用 aac；同一片段重复生成会覆盖。
    """
    import av
    # pixels 约定 [T,H,W,3]；仅当仍带 [B,...] 批维（5D）时才塌缩首帧轴
    if pixels.ndim == 5:
        pixels = pixels[0]
    if waveform is not None and waveform.ndim == 2:
        waveform = waveform[None]
    has_audio = waveform is not None and int(waveform.shape[-1]) > 0
    loc = _resolve_storage_dir(storage_dir)
    clip_dir = loc
    os.makedirs(clip_dir, exist_ok=True)
    path = os.path.join(clip_dir, "%s_%05d%s" % (CLIP_FILE_PREFIX,
                                                 int(clip_index),
                                                 CLIP_FILE_EXT))
    # 原子写：先写同目录临时文件，编码成功后再 os.replace 覆盖目标——
    # 读取方永远不会读到半截文件；失败时旧文件保留
    tmp_path = "%s.tmp%d" % (path, os.getpid())
    try:
        os.remove(tmp_path)  # 清理上一次异常遗留的临时文件
    except OSError:
        pass
    h, w = int(pixels.shape[1]), int(pixels.shape[2])
    video_u8 = (pixels.clamp(0.0, 1.0).mul(255.0).round_()
                .to(torch.uint8).cpu().numpy())
    # 写入模式靠文件扩展名推断封装格式；tmp 后缀 .tmp<pid> 无法识别，
    # 必须显式指定 format="mp4"
    container = av.open(tmp_path, mode="w", format="mp4")
    try:
        # 两个流须先于任何写包建好，避免已有时间戳后再加流导致封装器报错
        vstream = container.add_stream("libx264", rate=FPS)
        vstream.width = w
        vstream.height = h
        # 无损引导中间格式：h264 无损仅支持 4:4:4（yuv444p）+ qp 0。
        # crf 16/yuv420p 的量化与色度抽样伪影会随多段再生逐段累积成画面污染，
        # 故引导源用 crf 0 无损（文件较大，但仅尾段短窗、且不对外分发）
        vstream.pix_fmt = "yuv444p"
        vstream.options = {"crf": "0", "preset": "slow"}
        astream = None
        if has_audio:
            astream = container.add_stream("aac", rate=int(sample_rate))
            astream.layout = "stereo"
        for i in range(video_u8.shape[0]):
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(video_u8[i]), format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        if astream is not None:
            wave = waveform[0]
            if wave.shape[0] == 1:
                wave = wave.repeat(2, 1)
            elif wave.shape[0] > 2:
                wave = wave[:2]
            wave = wave.to(torch.float32).cpu()
            total = int(wave.shape[-1])
            chunk = int(sample_rate) // 10  # 0.1s 一块，控内存
            n = 0
            while n < total:
                seg = wave[:, n:n + chunk]
                aframe = av.AudioFrame(format="fltp", layout="stereo",
                                       samples=int(seg.shape[-1]))
                aframe.sample_rate = int(sample_rate)
                for ch in range(2):
                    aframe.planes[ch].update(
                        np.ascontiguousarray(seg[ch].numpy()))
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
                n += chunk
            for pkt in astream.encode():
                container.mux(pkt)
    finally:
        container.close()
    # 封装全部成功且容器已关闭落盘后，才将临时文件原子替换为正式文件；
    # 中途任何异常都会在上方上抛（跳过此行），旧文件保持完整可用
    os.replace(tmp_path, path)


# ============================================================================
# 存储位置/文件名解析（约定：存储位置目录下 clip_%05d.mp4）
# ============================================================================

def _unsafe_path_text(text):
    """Return an error string when raw widget text must be refused as-is.

    Text-only: runs before any join/isdir/listdir/open. A `\\\\host\\share`
    path on Windows authenticates to that host with the current user's
    credentials, so network shares never reach the filesystem layer.
    """
    value = (text or "").strip().strip('"').strip("'")
    if not value:
        return None
    if value.replace("\\", "/").startswith("//"):
        return "network shares are not allowed"
    if any(part == ".." for part in value.replace("\\", "/").split("/")):
        return "'..' path segments are not allowed"
    return None


def _resolve_storage_dir(storage_dir):
    """Resolve the storage_dir widget to an absolute directory inside output/.

    Defaults to H3-Mubu when empty; network shares and `..` are refused on the
    raw text, then the realpath must stay under the output directory.
    """
    loc = (storage_dir or "").strip().strip('"').strip("'") or "H3-Mubu"
    reason = _unsafe_path_text(loc)
    if reason:
        raise ValueError("h3_motion_context: storage_dir refused: %s (%r)" % (reason, loc))
    root = os.path.realpath(folder_paths.get_output_directory())
    candidate = loc if os.path.isabs(loc) else os.path.join(root, loc)
    full = os.path.realpath(os.path.normpath(candidate))
    try:
        inside = os.path.commonpath([root, full]) == root
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(
            "h3_motion_context: storage_dir refused: must stay inside the output "
            "directory (%r)" % loc)
    return full


def _clip_file_path(storage_dir, idx):
    """返回 clip_%05d.mp4 绝对路径（不存在抛 FileNotFoundError，由调用方兜底扫描 output 目录）。"""
    loc = _resolve_storage_dir(storage_dir)
    path = os.path.join(loc, "%s_%05d%s" % (CLIP_FILE_PREFIX, int(idx),
                                            CLIP_FILE_EXT))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "h3_motion_context: no clip media for index %d (%s)."
            % (int(idx), path))
    return path


def _find_clip_in_output(idx):
    """兜底搜索：主「存储位置」解析失败时（工作流参数可能错位），扫描 output 目录
    全部子目录找 clip_%05d.mp4，命中多个取 mtime 最新的。"""
    try:
        idx_i = int(idx)
    except (TypeError, ValueError):
        return None
    target = "%s_%05d%s" % (CLIP_FILE_PREFIX, idx_i, CLIP_FILE_EXT)
    out = folder_paths.get_output_directory()
    if not out or not os.path.isdir(out):
        return None
    try:
        subs = sorted(os.listdir(out))
    except OSError:
        return None
    for sub in subs:
        subp = os.path.join(out, sub)
        if not os.path.isdir(subp):
            continue
        try:
            files = [os.path.join(subp, f) for f in os.listdir(subp)
                     if f == target]
        except OSError:
            continue
        if files:
            return max(files, key=os.path.getmtime)
    return None


def _build_load_path(storage_dir):
    """存储位置参数 → 目录级指纹前缀（用户只设目录名，clip 前缀内部固定、不可改）。"""
    loc = _resolve_storage_dir(storage_dir)
    return os.path.join(loc, CLIP_FILE_PREFIX)


def _dir_fingerprint(prefix_path):
    """目录级综合指纹：对 prefix_path 所在目录下所有 clip_*.mp4/.safetensors 按
    「文件名+mtime+size」哈希（仅读元数据），任一文件增/删/改都改变指纹。

    IS_CHANGED 专用：链接输入拿不到真实片段序号、无法定位单文件，故对整目录做指纹
    ——保存节点每次覆盖写同一路径（mtime 必变）→ 指纹变 → 下游重跑；同内容重试→命中。
    目录不存在返回确定性 "missing"（可缓存），首次保存出现文件后自然触发重跑。
    """
    p = (prefix_path or "").strip().strip('"').strip("'")
    if not p:
        p = "H3-Mubu/clip"
    h = hashlib.sha256()
    h.update(p.encode("utf-8"))
    # 候选目录顺序与 _clip_file_path 一致：先 output 目录下的原路径
    for c in (os.path.join(folder_paths.get_output_directory(), p), p):
        dir_part = os.path.dirname(c)
        prefix = os.path.basename(c)
        if dir_part and prefix and os.path.isdir(dir_part):
            files = sorted(f for f in os.listdir(dir_part)
                           if f.startswith(prefix)
                           and (f.endswith(CLIP_FILE_EXT)
                                or f.endswith(".safetensors")))
            for fname in files:
                h.update(fname.encode("utf-8"))
                try:
                    st = os.stat(os.path.join(dir_part, fname))
                    h.update(("%d:%d;" % (st.st_mtime_ns, st.st_size))
                             .encode("utf-8"))
                except OSError:
                    pass
            return "%s:%s" % (p, h.hexdigest())
    return "missing:%s" % p


# ============================================================================
# 手动上传上下文媒体：分块上传 .mp4（兼容旧版 .safetensors）到
# input/h3_motion_latent/
# ============================================================================

_MANUAL_UPLOAD_SUBDIR = "h3_motion_latent"


@PromptServer.instance.routes.post("/yuan_h3_motion_upload_latent")
async def _yuan_h3_motion_upload_latent(request):
    """接收「H3 运动上下文」节点手动上传的媒体文件（分块追加写入）。"""

    def _normalize(name):
        return os.path.basename(name)

    def _validate(file_path):
        upload_dir = os.path.join(folder_paths.get_input_directory(),
                                  _MANUAL_UPLOAD_SUBDIR)
        if not os.path.basename(file_path).lower().endswith(
                (".mp4", ".safetensors")):
            return web.json_response(
                {"error": "only .mp4 context media is supported (legacy .safetensors is accepted)"},
                status=400)
        if not os.path.realpath(file_path).startswith(os.path.realpath(upload_dir)):
            return web.json_response({"error": "invalid file name"}, status=400)
        return None

    def _response_name(stored):
        return "%s/%s" % (_MANUAL_UPLOAD_SUBDIR, stored)

    upload_dir = os.path.join(folder_paths.get_input_directory(),
                              _MANUAL_UPLOAD_SUBDIR)
    return await handle_chunk_upload(request, upload_dir,
                                     normalize_name=_normalize,
                                     validate=_validate,
                                     response_name=_response_name)


def _resolve_manual_media_path(manual_upload):
    """解析「手动上传」媒体路径为绝对路径（空输入返回 None）。

    只接受 ComfyUI input/output/temp 目录内的文件：支持 input:/output:/temp:
    前缀，无前缀时依次在这三个目录下查找；绝对路径、网络共享与 `..` 一律拒绝，
    解析出的 realpath 还必须落在上述目录内。
    """
    p = (manual_upload or "").strip().strip('"').strip("'")
    if not p:
        return None
    roots = []
    for prefix, base in (
        ("input:", folder_paths.get_input_directory()),
        ("output:", folder_paths.get_output_directory()),
        ("temp:", folder_paths.get_temp_directory()),
    ):
        if base:
            roots.append((prefix, os.path.realpath(base)))
    candidates = []
    matched = False
    for prefix, base in roots:
        if p.startswith(prefix):
            rest = p[len(prefix):].lstrip("/\\")
            reason = _unsafe_path_text(rest)
            if reason:
                raise ValueError(
                    "h3_motion_context: manual_upload refused: %s (%r)" % (reason, p))
            candidates.append(os.path.join(base, rest))
            matched = True
            break
    if not matched:
        reason = _unsafe_path_text(p)
        if reason:
            raise ValueError(
                "h3_motion_context: manual_upload refused: %s (%r)" % (reason, p))
        if os.path.isabs(p):
            raise ValueError(
                "h3_motion_context: manual_upload refused: absolute paths are not "
                "allowed; use input:/output:/temp: or a file name (%r)" % p)
        for _prefix, base in roots:
            candidates.append(os.path.join(base, p))
    roots_only = [base for _prefix, base in roots]
    for c in candidates:
        full = os.path.realpath(c)
        if not os.path.isfile(full):
            continue
        for base in roots_only:
            try:
                if os.path.commonpath([base, full]) == base:
                    return full
            except ValueError:
                continue
        raise ValueError(
            "h3_motion_context: manual_upload refused: %r is outside the input, "
            "output and temp directories" % p)
    raise FileNotFoundError(
        "h3_motion_context: manual upload media not found: %r "
        "(use the input:/output:/temp: prefix, or a file name under input, "
        "output or temp)." % p)


NODE_CLASS_MAPPINGS = {
    "H3ContextInjectPro": H3ContextInjectPro,
    "H3ContextTrimPro": H3ContextTrimPro,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ContextInjectPro": "H3 Context Inject Pro (lip-sync aligned)",
    "H3ContextTrimPro": "H3 Context Trim Pro (lip-sync aligned)",
}





