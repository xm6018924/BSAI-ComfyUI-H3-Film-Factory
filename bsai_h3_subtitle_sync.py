"""口播字幕轴同步 / Lip-audio-synced subtitle cues  (v2.163 / 2026-12-11)

背景
----
v2.140 的字幕只是「每段一张静态文字」：整段从第 0 帧显示到段尾，和口播语音
没有任何时间关系。口播（lip_voice）动辄 30~60s 被切成 3~5 段，一条长文案
贴在卡片上就只能整段糊着，用户真正要的是「说到哪句、出哪句」。

本模块做的事：把**口播音频的实际发声时间轴**作为字幕时基，把文案按句子
切分后对齐到语音上，输出每一段的本地 cue（start, end, text），交给
bsai_h3_subtitle_burn 用 drawtext 的 enable=between(t,a,b) 逐句上屏。

对齐原理（不依赖任何 ASR 模型，纯 DSP + 字符权重）
--------------------------------------------------
1. 短时能量 VAD：10ms hop / 20ms 窗算 RMS，噪声底取 15 分位、峰值取 95 分位，
   阈值 = max(噪声底*2.5, 峰值*0.06)；合并 <180ms 的停顿、丢弃 <120ms 的孤立
   尖峰、两侧各留 50ms 余量 → 得到「语音段」列表。
2. 把「语音时间」映射到「墙面时间」：语音段时间累加成一条单调折线，句子的
   起止都落在发声区间内，长停顿不会被字幕侵犯（字幕在停顿处消失）。
3. 句子时长按**有效字符数**（CJK/字母/数字计 1，标点空白不计）加权分配，
   总时长严格等于有效语音总长 → 不漏字、不提前收尾。

文案来源（按优先级）
--------------------
A. 某一段卡片的 Subtitle 框里贴了多行 → 视为**全片文案**，按整条 lip_voice
   时间轴对齐，再按时间交集分发到各段；
B. 每段卡片各写自己的句子 → **逐段独立对齐**（只在该段自己的发声区间里排布，
   比 A 更准）；
C. 卡片没写、但「全局提示词」里有 `……上屏字幕：` / `字幕：` 引导块 →
   取该块后续行作为全片文案。

开关
----
BSAI_H3_SUBTITLE_SYNC=0 关闭本功能（回到 v2.140 整段静态字幕）。
BSAI_H3_SUBTITLE_MIN_CUE 单条字幕最短显示秒数（默认 0.45）。
"""

from __future__ import annotations

import os
import re

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy 一定在
    np = None

_SYNC_ENV = "BSAI_H3_SUBTITLE_SYNC"

_PUNCT = set(
    "，。！？、；：\u201c\u201d\u2018\u2019（）《》〈〉【】…—·,.!?;:\"'()[]{}~～-/%$#@&*+=<>|\\^_`"
)

# 「分镜1：」「0-10秒：」这类前缀在卡片/提示词里很常见，切句前先剥掉
_LEAD_PREFIX = re.compile(
    r"^\s*(?:[\[【]?\s*(?:分镜|镜头|clip|shot)\s*\d+\s*[\]】]?\s*[：:]?\s*)?"
    r"(?:\d+(?:\.\d+)?\s*[-~～到]\s*\d+(?:\.\d+)?\s*(?:秒|s|S)?\s*[：:]?\s*)?"
)
_SUB_HEADER = re.compile(r"^.*(?:上屏字幕|字幕)\s*[：:]?\s*$")
_SECTION_BREAK = re.compile(r"^\s*[\[【]\s*(?:分镜|镜头|clip|shot)", re.I)


# ── 开关 ────────────────────────────────────────────────────────────────

def sync_enabled() -> bool:
    v = str(os.environ.get(_SYNC_ENV, "1")).strip().lower()
    return v not in ("0", "false", "off", "no", "")


def _min_cue() -> float:
    try:
        return max(0.15, float(os.environ.get("BSAI_H3_SUBTITLE_MIN_CUE", "0.45")))
    except Exception:
        return 0.45


# ── 文案切分 ────────────────────────────────────────────────────────────

def clean_line(line: str) -> str:
    s = str(line or "").replace("\u3000", " ")
    s = _LEAD_PREFIX.sub("", s).strip()
    return s.strip(" \t:：-—")


def split_sentences(text: str):
    """一段文本 → 句子列表。先按行，再按中文句末标点切（逗号不切）。"""
    out = []
    for raw in str(text or "").splitlines():
        line = clean_line(raw)
        if not line:
            continue
        parts = re.split(r"(?<=[。！？!?；;])\s*", line)
        for p in parts:
            p = p.strip()
            if p:
                out.append(p)
    return out


def char_weight(s: str) -> float:
    """有效字符数：CJK/字母/数字/假名各计 1，标点与空白不计。"""
    w = 0.0
    for ch in str(s or ""):
        if ch.isspace() or ch in _PUNCT:
            continue
        w += 1.0
    return max(w, 1.0)


def script_from_prompt(text: str):
    """从全局提示词里抽「上屏字幕：」引导块。找不到返回 []。"""
    lines = str(text or "").splitlines()
    out = []
    started = False
    for raw in lines:
        if not started:
            # 头部可能写成「主播讲话内容的上屏字幕：」也可能不带冒号，两种都认
            if _SUB_HEADER.match(str(raw).strip()) or _SUB_HEADER.match(clean_line(raw)):
                started = True
            continue
        if _SECTION_BREAK.match(raw):
            break
        line = clean_line(raw)
        if not line:
            if out:
                break
            continue
        out.append(line)
    return out


# ── 语音活动检测（纯 DSP）──────────────────────────────────────────────

def speech_spans(wav, sr: int, hop: float = 0.01, win: float = 0.02):
    """返回 [(start_sec, end_sec), ...]，代表真实发声区间。"""
    if np is None or wav is None:
        return []
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0 or not sr:
        return []
    dur = float(x.size) / float(sr)
    fl = max(16, int(sr * win))
    hl = max(8, int(sr * hop))
    if x.size <= fl:
        return [(0.0, dur)]
    n = 1 + (x.size - fl) // hl
    csum = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(n) * hl
    rms = np.sqrt(
        np.maximum(csum[starts + fl] - csum[starts], 0.0) / float(fl) + 1e-12
    )
    noise = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 95))
    # 口播连续无停顿（发声占比 >75%）时 15 分位会落在语音里 → 阈值被抬到语音之上、
    # 整条音频判成静音。这里先判断「分位数是否已经在语音里」，是就改用 1 分位。
    if noise > peak * 0.25:
        noise = max(float(np.percentile(rms, 1)), peak * 0.02)
    thr = min(max(noise * 2.5, peak * 0.06, 1e-4), max(peak * 0.35, 1e-4))
    mask = rms > thr

    raw = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        raw.append([i * hop, j * hop + win])
        i = j + 1
    if not raw:
        return []

    # 合并短停顿
    merged = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] < 0.18:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    # 丢孤立尖峰 + 两侧留白 + 夹到音频长度
    spans = []
    for s, e in merged:
        if e - s < 0.12:
            continue
        spans.append((max(0.0, s - 0.05), min(dur, e + 0.05)))
    return spans


def _speech_map(spans):
    """语音时间 → 墙面时间 的单调映射函数，同时返回有效语音总长。"""
    table = []
    acc = 0.0
    for s, e in spans:
        d = max(0.0, e - s)
        table.append((acc, s, e))
        acc += d
    total = acc

    def f(ts):
        if not table:
            return 0.0
        ts = max(0.0, min(float(ts), total))
        for c0, s, e in table:
            d = e - s
            if ts <= c0 + d + 1e-9:
                return s + (ts - c0)
        return table[-1][2]

    return f, total


def align_lines(lines, spans, duration, min_cue=None):
    """把句子按语音时间轴排成 (start, end, text) 列表（绝对时间）。"""
    lines = [l for l in (lines or []) if str(l).strip()]
    if not lines:
        return []
    if not spans:
        # 没有发声信息：退化成均分（至少不会全段糊死）
        d = float(duration or 0.0) / len(lines)
        return [
            (round(i * d, 3), round((i + 1) * d, 3), lines[i]) for i in range(len(lines))
        ]
    min_cue = _min_cue() if min_cue is None else float(min_cue)
    f, total = _speech_map(spans)
    if total <= 0.05:
        d = float(duration or 0.0) / len(lines)
        return [
            (round(i * d, 3), round((i + 1) * d, 3), lines[i]) for i in range(len(lines))
        ]
    weights = [char_weight(l) for l in lines]
    wsum = sum(weights) or 1.0
    cues = []
    acc = 0.0
    for i, line in enumerate(lines):
        d = total * weights[i] / wsum
        a = f(acc)
        b = f(acc + d)
        acc += d
        cues.append([a, b, line])
    # 收尾：保证最短显示时长、不越过下一条、不越过片尾
    end_cap = float(duration or (cues[-1][1] + 1.0))
    for i, c in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else end_cap
        c[1] = min(max(c[1], c[0] + min_cue), max(c[0] + 0.2, nxt - 0.02), end_cap)
        c[0] = max(0.0, min(c[0], end_cap - 0.2))
        if c[1] <= c[0]:
            c[1] = min(end_cap, c[0] + 0.2)
    return [(round(a, 3), round(b, 3), t) for a, b, t in cues]


# ── 段落时间窗 ──────────────────────────────────────────────────────────

def windows_from_segments(segments, sr):
    """按 lip 段口径还原每段在整条音频里的 [start, dur)。

    v14.252/v2.162 口径：段波形 = 头部重叠 + 本段净时长，推进量 = 净时长。
    """
    wins = []
    acc = 0.0
    for seg in list(segments or []):
        if not isinstance(seg, dict) or seg.get("waveform") is None:
            continue
        n = int(seg["waveform"].shape[-1])
        ov = int(seg.get("overlap_samples", 0) or 0)
        nom = max(1.0 / float(sr or 1), (n - ov) / float(sr or 1))
        wins.append((acc, nom))
        acc += nom
    return wins, acc


def _mono(seg):
    w = seg.get("waveform")
    if w is None:
        return None
    try:
        a = w.detach().cpu().numpy() if hasattr(w, "detach") else np.asarray(w)
    except Exception:
        return None
    a = np.asarray(a, dtype=np.float32)
    while a.ndim > 1:
        a = a.mean(axis=0)
    return a


# ── 主入口 ──────────────────────────────────────────────────────────────

def plan(clips, lip_audio, segments, global_prompt=None, fps=24.0):
    """构建字幕 cue 计划。

    返回 dict 或 None：
      {"mode", "lines", "cues": [[(s,e,text)]...], "film_cues": [(idx,s,e,text)]}
    """
    if not sync_enabled() or np is None:
        return None
    if not segments:
        return None
    try:
        sr = int(segments[0].get("sample_rate") or lip_audio.get("sample_rate") or 24000)
    except Exception:
        sr = 24000
    wav = _mono(lip_audio) if isinstance(lip_audio, dict) else None
    if wav is None:
        return None
    spans = speech_spans(wav, sr)
    if not spans:
        print("[H3 Subtitle] v2.163 口播字幕轴: 没检测到发声区间, 跳过同步(保留静态字幕)")
        return None
    wins, film_dur = windows_from_segments(segments, sr)
    if not wins:
        return None

    # ── 文案来源 ──
    per_clip = []
    for c in list(clips or []):
        text = str((c or {}).get("subtitle") or "") if isinstance(c, dict) else ""
        per_clip.append(split_sentences(text) if text.strip() else [])
    has_text = [i for i, l in enumerate(per_clip) if l]
    lines = []
    mode = ""
    source = ""
    if has_text and len(clips or []) > 1 and len(has_text) == 1 and len(per_clip[has_text[0]]) >= 2:
        # 只有一张卡片写了多行 → 用户意图是"全片文案"
        lines = list(per_clip[has_text[0]])
        mode = "global"
        source = f"clip{has_text[0] + 1} 卡片多行"
    elif has_text:
        mode = "per_clip"
        source = "各段卡片"
        lines = [l for i in has_text for l in per_clip[i]]
    else:
        lines = script_from_prompt(global_prompt)
        if lines:
            mode = "global"
            source = "全局提示词字幕块"
    if not lines:
        print("[H3 Subtitle] v2.163 口播字幕轴: 没有可用文案(卡片/提示词都空), 保留静态字幕")
        return None

    cues = [[] for _ in range(len(wins))]
    film_cues = []

    if mode == "global":
        g = align_lines(lines, spans, film_dur)
        for (a, b, t) in g:
            for i, (w0, wd) in enumerate(wins):
                s = max(a, w0)
                e = min(b, w0 + wd)
                if e - s < 0.06:
                    continue
                cues[i].append((round(s - w0, 3), round(e - w0, 3), t))
                film_cues.append((i, round(s, 3), round(e, 3), t))
    else:
        for i, c in enumerate(list(clips or [])):
            my = per_clip[i] if i < len(per_clip) else []
            if not my or i >= len(wins):
                continue
            w0, wd = wins[i]
            local_spans = [
                (max(0.0, s - w0), min(wd, e - w0)) for (s, e) in spans
                if e > w0 + 0.02 and s < w0 + wd - 0.02
            ]
            local_spans = [(s, e) for (s, e) in local_spans if e - s > 0.05]
            if not local_spans:
                continue
            for (a, b, t) in align_lines(my, local_spans, wd):
                cues[i].append((a, b, t))
                film_cues.append((i, round(a + w0, 3), round(b + w0, 3), t))

    total_cues = sum(len(c) for c in cues)
    if not total_cues:
        return None
    print(
        f"[H3 Subtitle] v2.163 口播字幕轴同步: 文案 {len(lines)} 句 (来源: {source}, "
        f"模式: {mode}), 语音段 {len(spans)}, 有效语音 "
        f"{sum(e - s for s, e in spans):.2f}s / 全长 {film_dur:.2f}s → "
        f"{total_cues} 条 cue 分发到 {sum(1 for c in cues if c)}/{len(cues)} 段"
    )
    return {"mode": mode, "source": source, "lines": len(lines),
            "cues": cues, "film_cues": film_cues, "spans": len(spans)}