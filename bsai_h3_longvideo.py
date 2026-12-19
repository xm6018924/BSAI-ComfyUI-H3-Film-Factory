# -*- coding: utf-8 -*-
"""BSAI 长视频 5 种无劣化续接 —— 边界策略引擎 (H3LongVideo5 v1)

用途
----
把「上一段怎么交给下一段」从"一个全局 context_length"升级为 5 种显式语义,
供电影工厂 5 个长视频渲染档 (55-59) 共用。采样基线不在这里 (见 extender 分支:
BSAI6+2, 一采 6 步 / 二采 2 步, beta 8 步在 step=6 切开) —— 本模块只决定
**边界**: 带多少帧上下文、锁哪些行、音频锁多少 tick、要不要羽化、要不要复位。

5 种语义 (与链引擎 Plan Studio 的 Inherit/Cut/Guide/Hard AV/Soft AV 一一对应)
--------------------------------------------------------------------------
  inherit  继承链路 : 22 帧 latent 直承 + 24 帧音频直承; 段头凸形锁 (本厂现役口径)
  cut      视觉切换 : 0 帧; 关 motion context; 不写尾锁; 不更新二采锁尾缓存 (整链复位)
  guide22  引导22帧 : 22 帧条件引导; **不锁段头**; 不带音频 —— 允许换机位
  hard_av  硬衔接39 : 39 帧前缀 video 行全锁 0.0 + 62 audio tick 全锁 0.0
  soft_av  软衔接39 : 画面同 hard_av; 音频前 (62-8) tick 锁 0、末 8 tick 半余弦 0->1

换算口径 (本厂实测, 与 v14.241/v14.583 段头锁同源)
------------------------------------------------
  1 latent 行 = 3.4 帧   (H3 的 17k+5 网格)
  1 帧       = 5/3 audio tick (40Hz 音频 latent / 24fps 视频)
  39 帧 -> 11 行 (37.4 帧) / 62 tick;  22 帧 -> 6 行 (20.4 帧) / 36.7 tick
  AV 前缀合法长度只有 39/90/141/192/243 (双时钟同时落整点); 22 帧是纯视频引导,
  填进 AV 档会在加载/对齐阶段被拒 —— legalize_pin() 负责就近修正并告警。

设计约束
--------
* 纯逻辑 + 就地改张量切片, 不建图、不搬显存、不引新权重。
* 任何异常都只打印并放行 (返回原张量), 绝不让续接策略把整轮渲染搞挂。
* 不 import torch 到顶层以外的地方 (ComfyUI 进程内 torch 一定在)。
"""

from __future__ import annotations

import os

MODES = ("inherit", "cut", "guide22", "hard_av", "soft_av")

# 视频帧 <-> latent 行 <-> 音频 tick
FRAMES_PER_ROW = 3.4
TICKS_PER_FRAME = 5.0 / 3.0

# AV 前缀合法长度 (video 帧与 audio tick 同时落整点)
AV_LEGAL = (39, 90, 141, 192, 243)
# 纯视频引导合法长度 (5 + 17k)
VIDEO_LEGAL = tuple(5 + 17 * k for k in range(15))

# soft_av 音频尾部羽化 (上游 Soft AV 口径: 62 tick 里末 8 tick 羽化 = 12.9%)
AUDIO_FEATHER_TICKS = 8
AUDIO_FEATHER_FRAC = 8.0 / 62.0


# ---------------------------------------------------------------- 纯换算
def rows_for_frames(frames, minus_one=True):
    """视频帧 -> 段头锁 latent 行数。

    minus_one=True 时沿用工厂 v14.241 口径 (少 1 行), 让锁区严格落在 trim 内,
    避免 1x/2x 混尺度的锁区漏进成片段首 (v14.583 实机取证)。
    """
    try:
        frames = int(frames)
    except (TypeError, ValueError):
        return 0
    if frames <= 0:
        return 0
    rows = int(max(1, ((frames - 5) // 17) * 5 + 2))
    if minus_one:
        rows = max(1, rows - 1)
    # 3.4 帧/行 的物理上限: 锁区不得超过 trim
    rows = min(rows, max(1, int(frames / FRAMES_PER_ROW)))
    return int(rows)


def frames_for_rows(rows):
    return float(rows) * FRAMES_PER_ROW


def audio_ticks_for_frames(frames):
    """视频帧 -> 音频 latent tick (40Hz / 24fps)。"""
    try:
        return int(round(float(frames) * TICKS_PER_FRAME))
    except (TypeError, ValueError):
        return 0


def audio_ticks_for_rows(rows):
    return int(round(frames_for_rows(rows) * TICKS_PER_FRAME))


def snap_av_frames(frames):
    """把任意帧数就近吸附到 AV 合法长度, 返回 (帧, 是否改过)。"""
    try:
        f = int(frames)
    except (TypeError, ValueError):
        return AV_LEGAL[0], True
    if f in AV_LEGAL:
        return f, False
    best = min(AV_LEGAL, key=lambda x: abs(x - f))
    return best, True


def legalize_pin(frames, mode):
    """按语义校验前缀长度; 非法就就近修正并给出原因。"""
    if mode in ("hard_av", "soft_av"):
        f, changed = snap_av_frames(frames)
        if changed:
            return f, (f"AV 档前缀 {frames} 帧不合法(只有 39/90/141/192/243 能同时对齐"
                       f" video 行与 audio tick), 已修正为 {f} 帧")
        return f, ""
    try:
        f = int(frames)
    except (TypeError, ValueError):
        return 22, f"前缀值非法, 回退 22 帧"
    if f <= 0:
        return 0, ""
    if f not in VIDEO_LEGAL:
        best = min(VIDEO_LEGAL, key=lambda x: abs(x - f))
        return best, f"视频引导前缀 {f} 帧不在 5+17k 网格上, 已修正为 {best} 帧"
    return f, ""


# ---------------------------------------------------------------- 规格表
def spec(mode):
    """返回该语义的静态规格 (不含运行时实测的锁行数)。"""
    m = str(mode or "").strip().lower()
    table = {
        "inherit": dict(zh="继承链路", ctx=22, actx=24, lock="taper", audio="carry"),
        "cut": dict(zh="视觉切换", ctx=0, actx=0, lock="none", audio="none"),
        "guide22": dict(zh="引导22帧", ctx=22, actx=0, lock="none", audio="none"),
        "hard_av": dict(zh="硬衔接39帧", ctx=39, actx=39, lock="full", audio="lock"),
        "soft_av": dict(zh="软衔接39帧", ctx=39, actx=39, lock="full", audio="feather"),
    }
    return table.get(m)


def is_cut(mode):
    return str(mode or "").strip().lower() == "cut"


def no_head_lock(mode):
    """cut / guide22 都不写段头锁 (切场不带旧画面; 引导只借内容不锁构图)。"""
    return str(mode or "").strip().lower() in ("cut", "guide22")


# ---------------------------------------------------------------- 掩码改写
def _t_dim(t):
    """取视频掩码的时间维长度; 视频 latent 一律 (B,C,T,H,W)。"""
    try:
        if t is not None and hasattr(t, "dim") and t.dim() >= 3:
            return int(t.shape[2])
    except Exception:
        pass
    return 0


def _audio_time(t):
    """返回 (时间维长度, 时间维下标)。

    H3 的音频 latent 不是 (B,C,T,...) —— 实测 ma 是 (1,1,2,N) 这种形状(第 2 维是
    声道/vae 通道 = 2), 时间在更靠后的一维。硬按 shape[2] 取会得到 2, 于是
    "锁 62 tick" 实际只锁 2 个 —— 音频等于没锁。这里取 dim>=2 里最长的那一维
    当时间维; 音频没有 34/60 这种空间维, 最长一维必然是时间。
    """
    try:
        if t is None or not hasattr(t, "dim") or t.dim() < 3:
            return 0, -1
        best_n, best_i = -1, -1
        for i in range(2, t.dim()):
            n = int(t.shape[i])
            if n > best_n:
                best_n, best_i = n, i
        return max(0, best_n), best_i
    except Exception:
        return 0, -1


def _fill_time(t, dim, start, stop, value):
    idx = [slice(None)] * t.dim()
    idx[dim] = slice(int(start), int(stop))
    t[tuple(idx)] = value


def _ramp_audio(ma, dim, start, count):
    """把 ma 在时间维 [start, start+count) 写成 0->1 半余弦。"""
    import torch  # 只在真正需要时用
    w = torch.linspace(0.0, 1.0, int(count), device=ma.device, dtype=ma.dtype)
    w = 0.5 - 0.5 * torch.cos(w * 3.141592653589793)
    shape = [1] * ma.dim()
    shape[dim] = int(count)
    idx = [slice(None)] * ma.dim()
    idx[dim] = slice(int(start), int(start) + int(count))
    ma[tuple(idx)] = w.view(*shape)


def seed_audio_head(aa, prev_audio, head_rows, t_video):
    """把上一段音频 latent 的尾行搬进本段音频段头。

    为什么必须有这一步: 工厂只把**视频**尾 latent 搬进下一段段头(prev_video), 音频
    latent 从来不搬 —— 音频段头锁(noise_mask=0)锁住的是本段初始化时的**随机噪声**,
    锁得越准噪得越响(20261218 实测: 锁满整段 → 全段噪音; 锁 62 行 → 段头 1.6s 爆音)。
    这里按与视频相同的时长比例, 取上一段音频 latent 的尾 n 行填进本段前 n 行, 之后
    override_masks 再把这些行锁成 keep, 语义才是"音频接着上一段播"。

    返回 aa(就地改写)。任何形状不符都原样返回并打印, 不抛。
    """
    if aa is None or prev_audio is None:
        return aa
    try:
        t_a, dim_a = _audio_time(aa)
        if t_a <= 0:
            return aa
        pa = prev_audio
        if not hasattr(pa, "shape"):
            return aa
        while pa.dim() < 3:
            pa = pa.unsqueeze(0)
        pa_t, pa_dim = _audio_time(pa)
        if pa_t <= 0:
            return aa
        if pa.dim() != aa.dim():
            print(f"[H3 LongVideo] 音频段头承接跳过: 维数不同 {tuple(pa.shape)} vs {tuple(aa.shape)}",
                  flush=True)
            return aa
        # 非时间维必须逐个对齐(通道/vae 维), 否则不猜
        for _d in range(aa.dim()):
            if _d in (dim_a, pa_dim):
                continue
            if int(pa.shape[_d]) != int(aa.shape[_d]):
                if int(pa.shape[_d]) == 1:
                    continue
                print(f"[H3 LongVideo] 音频段头承接跳过: dim{_d} {int(pa.shape[_d])}"
                      f" != {int(aa.shape[_d])}", flush=True)
                return aa
        frac = (float(head_rows) / float(t_video)) if t_video else 0.0
        n = int(round(frac * t_a))
        n = max(1, min(int(t_a), n, int(pa_t)))
        idx_s = [slice(None)] * pa.dim()
        idx_s[pa_dim] = slice(int(pa_t) - n, int(pa_t))
        idx_d = [slice(None)] * aa.dim()
        idx_d[dim_a] = slice(0, n)
        src = pa[tuple(idx_s)]
        if src.shape != aa[tuple(idx_d)].shape:
            src = src.expand(aa[tuple(idx_d)].shape)
        aa[tuple(idx_d)] = src.to(device=aa.device, dtype=aa.dtype)
        print(f"[H3 LongVideo] 音频段头承接: 上一段尾 {n} 行 -> 本段前 {n}/{t_a} 行"
              f"(视频锁 {head_rows}/{t_video} 行, 同比例)", flush=True)
    except Exception as _e:
        print(f"[H3 LongVideo] 音频段头承接失败(忽略): {type(_e).__name__}: {_e}", flush=True)
    return aa


def override_masks(mode, mv, ma, head_rows, lock_desc=""):
    """按语义改写 video/audio 的 noise_mask。

    参数
    ----
    mode       : 5 种语义之一 (空 = 不改)
    mv, ma     : 本段 noise_mask 的 video / audio 成员
    head_rows  : 一采已算好的段头锁行数 (_n_head)
    lock_desc  : 原锁描述, 返回时拼上语义标签, 便于日志核对

    返回 (mv, ma, lock_desc)。任何异常都原样返回。

    音频锁的换算用「同时间比例」而不是帧→tick 常数: 视频锁 rows 行、视频掩码
    时间维 t_v 行, 就锁音频时间维的 round(rows/t_v * t_a) 行。音频 latent 的
    行率与视频行率不成整比(实测 ~3.36 音频行/帧), 用常数换算必然抖成半行。
    """
    m = str(mode or "").strip().lower()
    if m not in MODES or mv is None:
        return mv, ma, lock_desc
    sp = spec(m)
    if sp is None:
        return mv, ma, lock_desc

    try:
        rows = int(head_rows or 0)
        tag = f"[LongVideo:{m}]"

        # --- inherit: 什么都不改 —— 段头凸形锁(前1/3真锁 0.0 → 0.3 → 1.0·t²)
        #     是本厂现役口径, 由 extender 在调本函数之前就算好了; 这里若再按
        #     "前缀真锁" 铺一遍会把凸形锁压成硬 0.0, 等于偷偷换了继承档的画质口径。
        if m == "inherit":
            return mv, ma, f"{lock_desc} {tag} 继承·沿用工厂凸形锁"

        # --- cut: 一采已跳过尾锁/上下文, 这里把残留掩码全放开(整段全新生成) ---
        if m == "cut":
            if mv is not None and hasattr(mv, "fill_"):
                mv.fill_(1.0)
            if ma is not None and hasattr(ma, "fill_"):
                ma.fill_(1.0)
            return mv, ma, f"{lock_desc} {tag} 切场·掩码全放开(不承接)"

        # --- guide22: 只作条件引导, 不锁构图 ---
        if m == "guide22":
            t_v = _t_dim(mv)
            if t_v:
                mv[:, :, :rows].fill_(1.0)
            if ma is not None and hasattr(ma, "fill_"):
                ma.fill_(1.0)
            return mv, ma, f"{lock_desc} {tag} 引导·段头不锁(换机位)"

        # --- hard_av / soft_av: 画面前缀真锁 ---
        if rows <= 0:
            return mv, ma, lock_desc
        t_v = _t_dim(mv)
        if t_v:
            mv[:, :, :rows].fill_(0.0)

        t_a, dim_a = _audio_time(ma)
        if t_a <= 0:
            return mv, ma, f"{lock_desc} {tag} 画面{rows}行真锁(音频无掩码)"

        frac = (float(rows) / float(t_v)) if t_v else (float(rows) / float(rows + 1))
        lock = max(1, min(int(t_a), int(round(frac * t_a))))

        if m == "hard_av":
            _fill_time(ma, dim_a, 0, lock, 0.0)
            return mv, ma, f"{lock_desc} {tag} 画面{rows}行+音频{lock}行 全锁"

        # soft_av: 前段锁 0, 末 FEATHER_FRAC 比例的音频行做半余弦 0->1
        feather = max(1, min(int(lock), int(round(lock * AUDIO_FEATHER_FRAC))))
        head = max(0, lock - feather)
        if head > 0:
            _fill_time(ma, dim_a, 0, head, 0.0)
        if feather > 0:
            _ramp_audio(ma, dim_a, head, feather)
        return mv, ma, (f"{lock_desc} {tag} 画面{rows}行真锁 + 音频{head}行锁/"
                        f"末{feather}行半余弦羽化")
    except Exception as _e:  # 绝不因为边界策略把渲染搞挂
        print(f"[H3 LongVideo] override_masks 失败(沿用原掩码): {type(_e).__name__}: {_e}",
              flush=True)
        return mv, ma, lock_desc


# ---------------------------------------------------------------- 日志
def banner(mode, head_rows=0):
    """一行可 grep 的语义横幅 (由 extender 分支打印)。"""
    sp = spec(mode)
    if sp is None:
        return f"[H3 LongVideo] 未知语义 {mode!r}"
    extra = ""
    if head_rows:
        extra = (f", 锁 {int(head_rows)} 行(≈{frames_for_rows(head_rows):.1f}帧)"
                 f"/音频 {audio_ticks_for_rows(head_rows)} tick")
    return (f"[H3 LongVideo] {sp['zh']}: ctx={sp['ctx']}帧 actx={sp['actx']}帧 "
            f"lock={sp['lock']} audio={sp['audio']}{extra}")


def env_mode():
    """env 兜底: BSAI_H3_LONGVIDEO_MODE=inherit|cut|guide22|hard_av|soft_av。"""
    v = str(os.environ.get("BSAI_H3_LONGVIDEO_MODE", "") or "").strip().lower()
    return v if v in MODES else ""
