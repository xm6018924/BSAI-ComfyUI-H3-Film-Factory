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
节点开关 subtitle_auto_sync（v14.445，快捷条「SUB ON/OFF」按钮，默认关）。
  开 = 逐句烧字幕轴；关 = 完全不加，成片不带任何字幕轨。
BSAI_H3_SUBTITLE_SYNC 环境变量保底：设了就以它为准（1/0），不设则听节点开关。
BSAI_H3_SUBTITLE_MIN_CUE 单条字幕最短显示秒数（默认 0.45）。
BSAI_H3_SUBTITLE_SNAP=0 关掉句界吸附（回到 v2.163 纯比例口径）。
BSAI_H3_SUBTITLE_SNAP_TOL 句界离停顿多远以内才允许吸附。不设时按句长自适应
  = max(1.5, 0.5 × 句均发声时长)（v2.169；8 句 / 55s → 约 3.0s，固定 1.5s
  在长素材上只吸得上 1/7）。

口播 vs 歌曲（v2.169）
--------------------
不再只看"发声覆盖率"（连续口播能到 0.88，会被误判成歌）。现在数"句子级
停顿里到底有没有能量"：停顿区间包络均值 ÷ 有声段 75 分位能量 ≤0.02 才算
真静音。真静音停顿够每个句界用 → 口播停顿路径；不够 → 歌曲呼吸点路径。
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
    """v14.445 起默认关：没设环境变量就按"不烧"处理，由节点开关决定。"""
    v = str(os.environ.get(_SYNC_ENV, "0")).strip().lower()
    return v not in ("0", "false", "off", "no", "")


def resolve_enable(widget_value: bool = False) -> bool:
    """节点开关 + 环境变量的最终裁决。

    环境变量设了（非空）就以它为准，方便在 bat 里批量固化；
    没设就听工作流里那个布尔开关（默认 False = 不加字幕）。
    """
    raw = str(os.environ.get(_SYNC_ENV, "")).strip().lower()
    if raw == "":
        return bool(widget_value)
    return raw not in ("0", "false", "off", "no")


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


def _silence_gaps(spans):
    """相邻发声段之间的静音区间 [(end_prev, start_next), ...]。"""
    out = []
    for k in range(len(spans) - 1):
        ge = float(spans[k][1])
        gs = float(spans[k + 1][0])
        if gs - ge > 0.05:
            out.append((ge, gs))
    return out



def _quiet_gap_count(spans, env, hop, thresh=0.02, min_gap=0.30):
    """句子级停顿里"真静音"的个数（v2.169）。返回 -1 = 没有包络可用。

    只看停顿长度区分不了口播和带伴奏歌曲：歌里的间奏/换气也有 0.3s 以上的
    空隙，但空隙里全是伴奏能量。所以拿包络在停顿区间的均值 ÷ 全片有声段的
    75 分位能量，低于 thresh 才算真静音。

    阈值 0.02 是实测标定的（2026-12-11）：纯口播 55s 样本 7 个句子级停顿
    ratio 全部 ≤0.017（真人停顿接近数字静音），带伴奏歌曲 60s 样本 10 个
    停顿 ratio 0.021~0.134（伴奏底噪始终在）。0.02 正好把两类分开。
    """
    if np is None or env is None or not hop:
        return -1
    n = len(env)
    if n <= 1:
        return -1
    voiced = []
    for s, e in spans:
        a = max(0, int(s / hop))
        b = min(n, int(e / hop) + 1)
        if b > a:
            voiced.append(float(np.mean(env[a:b])))
    if not voiced:
        return -1
    ref = float(np.percentile(voiced, 75))
    if ref <= 1e-6:
        return -1
    cnt = 0
    for gs, ge in _silence_gaps(spans):
        if ge - gs < min_gap:
            continue
        a = max(0, int(gs / hop))
        b = min(n, int(ge / hop) + 1)
        if b <= a:
            continue
        if float(np.mean(env[a:b])) <= thresh * ref:
            cnt += 1
    return cnt


def _rms_env(wav, sr, hop=0.02, win=0.04):
    """整条音频的短时 RMS 包络（v2.168，给歌曲"呼吸点"吸附用）。"""
    if np is None or wav is None or not sr:
        return None, hop
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return None, hop
    fl = max(16, int(sr * win))
    hl = max(8, int(sr * hop))
    if x.size <= fl:
        return np.abs(x).astype(np.float64), hop
    n = 1 + (x.size - fl) // hl
    csum = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(n) * hl
    env = np.sqrt(np.maximum(csum[starts + fl] - csum[starts], 0.0) / float(fl) + 1e-12)
    return env, (hl / float(sr))


def _dp_match(n, base, cands, tol, no_cost, cost_of):
    """单调 DP：N-1 个句界与 G 个候选点递增匹配，每个候选最多用一次。

    base[i] = 第 i 个句界的先验位置（比例法算出来的）；cands 是候选点的
    自定义元组；cost_of(base, g, cand) 返回吸附代价（None/INF 表示禁止）。
    返回 [(句界序号, 候选序号)]，按句界升序。口播停顿时与歌曲呼吸点共用。
    """
    N = n - 1
    G = len(cands)
    if N <= 0 or G <= 0:
        return []
    NO = G
    INF = 1e18
    cost = [[INF] * (G + 1) for _ in range(N)]
    for i in range(N):
        for g in range(G):
            c = cost_of(base[i], g, cands[g])
            if c is not None and c < INF:
                cost[i][g] = c
        cost[i][NO] = no_cost

    dp = [[INF] * (G + 1) for _ in range(N)]
    bk = [[-1] * (G + 1) for _ in range(N)]
    for g in range(G + 1):
        dp[0][g] = cost[0][g]

    for i in range(1, N):
        run_min, run_at = INF, -1
        for g in range(G):
            best, at = dp[i - 1][NO], NO
            if run_min < best:
                best, at = run_min, run_at
            if best < INF and cost[i][g] < INF:
                dp[i][g] = best + cost[i][g]
                bk[i][g] = at
            if dp[i - 1][g] < run_min:
                run_min, run_at = dp[i - 1][g], g
        best_all = min(dp[i - 1])
        if best_all < INF:
            dp[i][NO] = best_all + cost[i][NO]
            bk[i][NO] = dp[i - 1].index(best_all)

    best_g = min(range(G + 1), key=lambda g: dp[N - 1][g])
    if dp[N - 1][best_g] >= INF:
        return []
    picked = []
    g = best_g
    for i in range(N - 1, -1, -1):
        if g < 0:
            break
        if g != NO:
            picked.append((i, g))
        g = bk[i][g]
    picked.reverse()
    return picked


def _breath_candidates(env, hop, tol):
    """v2.168: 从包络里找"呼吸点"候选（乐句之间的局部谷）。

    歌曲带伴奏时 VAD 找不到静音，但人声每收一句，包络必掉一截。候选 =
    局部最小 且 明显低于邻近 80 分位。返回 [(time, ratio, deep)]，ratio 越小
    谷越深；按时间升序。
    """
    if np is None or env is None or getattr(env, "size", 0) < 8 or not hop:
        return []
    e = np.asarray(env, dtype=np.float64).reshape(-1)
    e = e / (float(np.percentile(e, 95)) + 1e-9)
    k = 5                                   # ~100ms 平滑，压掉音符抖动
    sm = np.convolve(e, np.ones(k) / k, mode="same")
    w = max(6, int(0.15 / float(hop)))      # 局部最小窗口 ±150ms
    near = max(w, int(1.5 / float(hop)))
    out = []
    i = w
    while i < len(sm) - w:
        seg = sm[i - w:i + w + 1]
        if sm[i] > seg.min() + 1e-12:
            i += 1
            continue
        lo = max(0, i - near)
        hi = min(len(sm), i + near + 1)
        loud = float(np.percentile(sm[lo:hi], 80)) + 1e-9
        ratio = float(sm[i]) / loud
        if ratio <= 0.80:                   # 谷够深才算换气
            out.append((i * float(hop), ratio))
        i += max(1, w // 2)
    # 0.2s 内只留最深的那个
    out.sort(key=lambda c: c[0])
    keep = []
    for c in out:
        if keep and c[0] - keep[-1][0] < 0.2:
            if c[1] < keep[-1][1]:
                keep[-1] = c
            continue
        keep.append(c)
    return keep


def _dip_boundaries(cues, env, hop, tol, min_cue):
    """v2.168: 歌曲线把句界落到包络的局部谷（换气/乐句间隙）。

    为什么不用静音：带伴奏的歌曲从头到尾都有能量，_silence_gaps 一个都
    找不到 —— 这时比例法算出的句界会落在某个正在唱的字中间。

    做法：不是"围着比例法的先验找最近低点"（歌里每句时长和字数本来就不成
    正比，先验常偏 2s 以上，窗口再大也会踩空），而是把全曲所有呼吸点当
    候选，做一次有序子集 DP：从候选里挑 N-1 个当句界，使
      (a) 每句实际时长 / 全曲时长 ≈ 该句字数 / 总字数     （字多唱得久）
      (b) 每段间隔 ≈ 候选谷的中位节距                     （乐句节奏大致齐）
      (c) 谷越深越像换气
    三项加权。漂移只取决于字数比例，不会逐句累积。
    """
    n = len(cues)
    if n < 2:
        return 0
    cands = _breath_candidates(env, hop, tol)
    if not cands:
        return 0
    # 只认片子内部的谷：片头静音段、片尾余音也会被判成"谷"，会把中位节距带偏
    _lo = float(cues[0][0]) + 0.15
    _hi = float(cues[-1][1]) - 0.25
    _in = [c for c in cands if _lo <= c[0] <= _hi]
    if len(_in) >= max(2, n - 1):
        cands = _in
    if len(cands) > 600:                   # 长片保护：只留最深的 600 个谷
        cands = sorted(sorted(cands, key=lambda c: c[1])[:600], key=lambda c: c[0])
    N = min(n - 1, len(cands))
    if N <= 0:
        return 0
    G = len(cands)
    ts = [float(c[0]) for c in cands]
    qs = [float(c[1]) for c in cands]
    a0 = float(cues[0][0])
    D = max(1e-6, float(cues[-1][1]) - a0)
    ch = [max(0.5, char_weight(c[2])) for c in cues]
    tot = sum(ch)
    share = [c / tot for c in ch]
    W = 3.0                                # 字数比例权重
    L = 1.0                                # 节距先验权重
    INF = 1e18
    if G >= 2:
        _sp = sorted(ts[k + 1] - ts[k] for k in range(G - 1))
        med = _sp[len(_sp) // 2] or (D / N)
    else:
        med = D / N
    _avg = D / max(1.0, float(N))
    # v2.169: 节距先验改用"按字数分配的期望句长"(_avg)，不再用候选谷间距中位数。
    # 谷是每 ~0.7s 一个的密度（60s 歌里 84 个），中位间距被压到 6.5s，比真实
    # 句长短一半 → 节距项反过来把 5 个句界全挤到前 33s、末句吞掉 27s。
    med = _avg
    med = min(max(float(med), 0.5 * _avg), 3.0 * _avg)

    def _at(x):
        lo, hi = 0, len(ts)
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1

    dp = [[INF] * G for _ in range(N)]
    bk = [[-1] * G for _ in range(N)]
    for g in range(G):
        _iv = ts[g] - a0
        dp[0][g] = (1.2 * qs[g] + W * abs(_iv / D - share[0])
                    + L * abs(_iv / med - 1.0))

    for i in range(1, N):
        pre = dp[i - 1]
        s = share[i]
        for g in range(1, G):
            tg = ts[g]
            # 只在本句合理区间里找前一个句界：太近会挤成一条，太远会吞掉整段
            p_lo = _at(tg - 8.0 * med)
            p_hi = _at(tg - max(0.35 * med, 0.6 * float(min_cue)))
            if p_hi > g - 1:
                p_hi = g - 1
            best, at = INF, -1
            for p in range(p_lo + 1, p_hi + 1):
                if pre[p] >= INF:
                    continue
                iv = tg - ts[p]
                c = (pre[p] + W * abs(iv / D - s)
                     + L * abs(iv / med - 1.0) + 1.2 * qs[g])
                if c < best:
                    best, at = c, p
            if at >= 0:
                dp[i][g] = best
                bk[i][g] = at

    # v2.169: 终止代价要连"最后一段"一起算。原实现只给 N-1 个句界计代价，
    # 末句从最后一个边界一路吃到片尾都不受罚 → 6 句 60s 歌里 5 个边界全挤在
    # 前 33s，末句挂了 27s。这里把末段占比偏离字数占比的偏差计入终止代价。
    _last_share = share[-1]
    _end = float(cues[-1][1])
    g, _best = -1, INF
    for k in range(G):
        if dp[N - 1][k] >= INF:
            continue
        _tail = (_end - ts[k]) / D
        _c = dp[N - 1][k] + W * abs(_tail - _last_share)
        if _c < _best:
            _best, g = _c, k
    if g < 0:
        return 0
    picked = []
    for i in range(N - 1, -1, -1):
        picked.append((i, g))
        g = bk[i][g]
        if g < 0:
            break
    picked.reverse()

    snapped = 0
    for i, g in picked:
        t = ts[g]
        if t < cues[i][0] + min_cue:
            continue
        if i + 2 < n and t > cues[i + 2][0] - min_cue:
            continue
        cues[i][1] = t
        cues[i + 1][0] = t + 0.05          # 换句时留一帧缝，避免两句叠一起
        snapped += 1
    return snapped
def _snap_boundaries(cues, spans, tol, min_cue):
    """v2.164: 句界 → 停顿的单调 DP 匹配（每个停顿最多用一次）。

    为什么需要：v2.163 的句界完全由「有效字符比例」在**发声时间**上推算，
    而发声时间已经剔除了停顿。说话人每停顿一次，后面所有句界就整体前移一点，
    30~60s 口播累积下来就是"越往后抢拍越多"。
    口播里一句话讲完几乎必有停顿（逗号短、句号长），VAD 的静音区间就是这些
    停顿的实测位置。把句界吸到停顿上，误差就从"累积漂移"变成"落在静音里"。

    做法：N-1 个句界与 G 个停顿做**单调匹配**（停顿索引严格递增），
    代价 = |停顿中点 - 比例法句界| - 0.25×停顿长度（长度封顶 0.8s，句号比
    逗号更像句界）；"不吸附"记固定代价 0.32 —— 附近没有像样停顿（连读）时
    自然不吸，绝不硬凑。DP 复杂度 O(N×G)，几百句 × 上千停顿仍是毫秒级。
    """
    gaps = _silence_gaps(spans)
    n = len(cues)
    if not gaps or n < 2:
        return 0
    # 只认"句子级"长停顿：短于 55%×最长停顿(地板 0.30s)的多半是逗号停顿，
    # 拿它当句界会把一句话劈成两半，比不吸附更糟。
    lens = sorted(ge - gs for gs, ge in gaps)
    p90 = lens[min(len(lens) - 1, int(0.9 * len(lens)))]
    floor = max(0.30, 0.55 * p90)
    gaps = [g for g in gaps if (g[1] - g[0]) >= floor]
    if not gaps:
        return 0
    N = n - 1
    NO_COST = max(0.5, 0.8 * tol)

    def _cost(prior, g, cand):
        gs, ge = cand
        d = abs(0.5 * (gs + ge) - prior)
        if d > tol:
            return None
        return d - 0.25 * min(ge - gs, 0.8)

    picked = _dp_match(n, [float(cues[i + 1][0]) for i in range(N)],
                       gaps, tol, NO_COST, _cost)

    snapped = 0
    for i, g in picked:
        gs, ge = gaps[g]
        if gs < cues[i][0] + min_cue:
            continue
        if i + 2 < n and ge > cues[i + 2][0] - min_cue:
            continue
        cues[i][1] = gs          # 上一句在语音停下时就收
        cues[i + 1][0] = ge      # 下一句等重新开口再上
        snapped += 1
    return snapped

def _boundary_candidates(spans, env, hop, duration):
    """v2.171: 句界候选统一池（真静音 / VAD 间隙 / 包络谷 混在一起）。

    病根：v2.169 把"口播停顿"和"歌曲呼吸点"做成二选一 —— 真静音停顿数不够
    句界数（TTS 连读时常常只够一半）就整条切到包络谷，于是句界落到字与字之间
    的谷上。实测 32s IndexTTS 素材：7 个句界只有 4 个真静音停顿，切到包络谷后
    第 1 个句界从 3.0s 被拉到 4.4s，开头两句就错 1.5s，观感是"完全没对上"。
    改成混合候选：三类一起进 DP，按可信度给不同基础代价。
      0 真静音停顿（句子级、停顿区间几乎没能量）
      1 VAD 间隙（换气也算，越长越像句界）
      2 包络谷（带伴奏歌曲的兜底）
    """
    cands = []
    ref = -1.0
    if np is not None and env is not None and hop and len(env) > 1:
        voiced = []
        for s, e in spans:
            a = max(0, int(s / hop))
            b = min(len(env), int(e / hop) + 1)
            if b > a:
                voiced.append(float(np.mean(env[a:b])))
        if voiced:
            ref = float(np.percentile(voiced, 75))
    for gs, ge in _silence_gaps(spans):
        gl = ge - gs
        if gl < 0.08:
            continue
        kind = 1
        if ref > 0 and gl >= 0.18:
            a = max(0, int(gs / hop))
            b = min(len(env), int(ge / hop) + 1)
            if b > a and float(np.mean(env[a:b])) <= 0.02 * ref:
                kind = 0
        cands.append((round(0.5 * (gs + ge), 3), kind, round(gl, 3), gs, ge))
    for t, _ratio in _breath_candidates(env, hop, 0.0):
        if t is None or t < 0:
            continue
        if duration and t > float(duration):
            continue
        if all(abs(float(t) - c[0]) > 0.12 for c in cands):
            cands.append((round(float(t), 3), 2, 0.0, float(t), float(t)))
    cands.sort(key=lambda c: c[0])
    return cands


def _align_by_candidates(cues, cands, tol, min_cue, stats=None):
    """v2.171: 用混合候选做一次单调 DP，替换"停顿 / 呼吸点"二选一。"""
    n = len(cues)
    if n < 2 or not cands:
        return 0
    no_cost = max(0.45, 0.55 * float(tol))
    # 候选可信度权重：真静音停顿几乎不用怀疑；VAD 间隙次之；包络谷最弱
    # （连读时字与字之间随口都是谷，光凭"离比例界近"就选它会整体跑偏）。
    # 距离项按 tol 归一化并压到 0.6，让"是不是真停顿"压过"离先验多近"。
    base_cost = {0: 0.00, 1: 0.25, 2: 0.90}

    def _cost(prior, _g, cand):
        pos, kind, glen = cand[0], cand[1], cand[2]
        d = abs(float(pos) - float(prior))
        if d > tol:
            return None
        c = base_cost.get(kind, 0.90) + 0.6 * (d / max(0.15, float(tol)))
        if kind != 2:
            # 太短的间隙多半是句中换气，别拿它当句界（0.09s 换气 vs 0.33s 句停）
            c += max(0.0, 0.30 - float(glen)) * 0.9
        return c

    priors = [float(cues[i + 1][0]) for i in range(n - 1)]
    picked = _dp_match(n, priors, cands, tol, no_cost, _cost)
    snapped = 0
    kinds = {}
    for i, g in picked:
        pos, kind, _glen, gs, ge = cands[g]
        if pos < cues[i][0] + min_cue:
            continue
        if i + 2 < n and pos > cues[i + 2][0] - min_cue:
            continue
        if kind == 2:
            cues[i][1] = max(cues[i][0] + min_cue, float(pos))
            cues[i + 1][0] = cues[i][1] + 0.02
        else:
            cues[i][1] = float(gs)
            cues[i + 1][0] = float(ge)
        snapped += 1
        kinds[kind] = kinds.get(kind, 0) + 1
    if stats is not None:
        stats["kinds"] = kinds
        stats["dips"] = kinds.get(2, 0)
        stats["snapped"] = stats.get("snapped", 0) + snapped
        stats["bounds"] = stats.get("bounds", 0) + (n - 1)
        stats["route"] = "混合候选 真静音 %d / 间隙 %d / 包络谷 %d" % (
            kinds.get(0, 0), kinds.get(1, 0), kinds.get(2, 0))
    return snapped


def align_lines(lines, spans, duration, min_cue=None, stats=None, env=None, env_hop=0.02):
    """把句子按语音时间轴排成 (start, end, text) 列表（绝对时间）。

    env/env_hop：整条音频的 RMS 包络（v2.168 起）。带伴奏的歌曲里 VAD 几乎
    判不出静音（音乐铺满），这时改用包络"呼吸点"吸句界。
    """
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
    # v2.164：比例法先给出句界，再用单调 DP 把它们吸到实测停顿上
    # （开关 BSAI_H3_SUBTITLE_SNAP=0 关掉，回到 v2.163 的纯比例口径）
    _snap_on = str(os.environ.get("BSAI_H3_SUBTITLE_SNAP", "1")).strip().lower() \
        not in ("0", "false", "off", "no", "")
    if _snap_on:
        _tol_raw = str(os.environ.get("BSAI_H3_SUBTITLE_SNAP_TOL", "")).strip()
        if _tol_raw:
            try:
                _tol = float(_tol_raw)
            except Exception:
                _tol = 1.5
        else:
            # v2.169: 吸附半径按句长自适应。固定 1.5s 在长素材上不够用 ——
            # 55s/8 句实测真停顿与比例句界差到 4.7s，7 个停顿只吸上 1 个，
            # 等于没吸。取句均发声时长的一半做半径（8 句 ≈3.0s），既够追上
            # 漂移，又不会跨到邻句的停顿上（单调 DP 本身已防乱序）。
            _tol = max(1.5, 0.5 * (float(total) / max(1, len(cues))))
        _tol = max(0.15, _tol)
        _cov = (sum(e - s for s, e in spans) / float(duration)) if duration else 1.0
        # v2.171: 不再二选一。真静音停顿、VAD 间隙、包络谷放同一个候选池里做
        # 单调 DP，按可信度给不同基础代价 —— 连读 TTS 只有一半句界是真静音时，
        # 剩下的句界仍然落回"较长的换气间隙"，而不是被丢到字间的包络谷上。
        _legacy = str(os.environ.get("BSAI_H3_SUBTITLE_ROUTE", "")).strip().lower() == "legacy"
        if _legacy:
            _need = max(0, len(cues) - 1)
            _quiet = _quiet_gap_count(spans, env, env_hop) if env is not None else -1
            if _quiet < 0:
                _dip_ok = env is not None and _cov >= 0.80
                _why = "cov=%.2f" % _cov
            else:
                _dip_ok = env is not None and _quiet < _need
                _why = "真静音停顿 %d/%d cov=%.2f" % (_quiet, _need, _cov)
            _n = _dip_boundaries(cues, env, env_hop, _tol, min_cue) if _dip_ok else 0
            if not _dip_ok or _n == 0:
                _n += _snap_boundaries(cues, spans, _tol, min_cue)
            if stats is not None:
                stats["snapped"] = stats.get("snapped", 0) + int(_n)
                stats["bounds"] = stats.get("bounds", 0) + max(0, len(cues) - 1)
                stats["dips"] = int(_n) if _dip_ok else 0
                stats["route"] = ("歌曲呼吸点" if _dip_ok else "口播停顿") + f" ({_why}) [legacy]"
        else:
            _cands = _boundary_candidates(spans, env, env_hop, duration)
            _align_by_candidates(cues, _cands, _tol, min_cue, stats=stats)
            if stats is not None:
                stats["cov"] = round(float(_cov), 2)
                stats["n_cands"] = len(_cands)
    # 收尾：保证最短显示时长、不越过下一条、不越过片尾
    end_cap = float(duration or (cues[-1][1] + 1.0))
    for i, c in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else end_cap
        c[1] = min(max(c[1], c[0] + min_cue), max(c[0] + 0.2, nxt - 0.02), end_cap)
        c[0] = max(0.0, min(c[0], end_cap - 0.2))
        if c[1] <= c[0]:
            c[1] = min(end_cap, c[0] + 0.2)
    # v2.169: 片尾只剩静音时，把最后一句收在"全片最后一次发声"+0.25s 余韵上。
    # 否则比例法会让末句一路挂到片尾（歌曲尾奏/口播收尾都是十几秒无声画面）。
    # 只处理"cue 结束已越过最后一次发声"的情形，句中停顿一律不动 ——
    # 句中长停顿处收字幕会让后半句没有字幕，比多挂一会儿更糟。
    _last_v = 0.0
    for _s, _e in spans:
        if _e > _last_v:
            _last_v = _e
    if _last_v > 0.0:
        for c in cues:
            if c[1] >= _last_v - 0.05 and c[1] > _last_v + 0.30:
                c[1] = round(_last_v + 0.25, 3)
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

def plan(clips, lip_audio, segments, global_prompt=None, fps=24.0, enable=None,
         asr_key=None, asr_enable=True):
    """构建字幕 cue 计划。

    enable=None 时按环境变量裁决（旧调用）；extender 现在显式传开关值。
    asr_key: 本次渲染的稳定标识(extender 传 owner), 用于定位
             output/bsai_subtitles/<asr_key>.srt —— 没文案时的自动提词草稿。
    asr_enable: v2.176 SUB AUTO 开关（默认 True）。False = 没文案时也不自动提词，
             直接保留静态字幕；env BSAI_H3_SUBTITLE_ASR=0 仍是更高优先级的总闸。
    返回 dict 或 None：
      {"mode", "lines", "cues": [[(s,e,text)]...], "film_cues": [(idx,s,e,text)]}
    """
    _on = sync_enabled() if enable is None else bool(enable)
    if not _on or np is None:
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
    # v2.168: 歌曲模式要有包络才能找"呼吸点"（VAD 在伴奏里几乎找不到静音）
    _env, _env_hop = _rms_env(wav, sr)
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
        # v2.166: 提示词块也要按句切 —— 一行里写两句（句号相连）时若整行当一条 cue，
        # 会出现"两句话挤在同一屏、下一句又等太久"，和卡片路径的粒度不一致。
        lines = [s for _l in script_from_prompt(global_prompt) for s in split_sentences(_l)]
        if lines:
            mode = "global"
            source = "全局提示词字幕块"
    _asr_cues = []
    if not lines and asr_key and not asr_enable:
        # v2.176: SUB AUTO 关 —— 没文案时不去跑 ASR，保持原有静态/无字幕行为
        print("[H3 Subtitle ASR] SUB AUTO 关闭 → 没文案时不自动提词")
    if not lines and asr_key and asr_enable:
        # v2.175: 卡片和提示词都没写字幕时, 从人声里自动提词(用户诉求:
        # "分镜脚本没提供字幕, 能不能通过歌曲人声自动提取上屏").
        # 先看 output/bsai_subtitles/<key>.srt, 有就按这份(用户手改过的)上屏,
        # 没有才跑 demucs + whisper 出草稿并落 SRT。
        try:
            from . import bsai_h3_subtitle_asr as subtitle_asr
        except Exception:
            try:
                import bsai_h3_subtitle_asr as subtitle_asr
            except Exception:
                subtitle_asr = None
        if subtitle_asr is not None:
            try:
                _asr_cues, _asr_src = subtitle_asr.cues_for(
                    asr_key, wav, sr, film_dur=film_dur)
            except Exception as _asr_e:
                _asr_cues, _asr_src = [], "异常: %s" % _asr_e
                print("[H3 Subtitle ASR] 自动提词失败(不影响出片): "
                      "%s: %s" % (type(_asr_e).__name__, _asr_e))
            if _asr_cues:
                mode = "asr"
                source = _asr_src
                lines = [t for (_a, _b, t) in _asr_cues]
        else:
            print("[H3 Subtitle ASR] 模块未加载(bsai_h3_subtitle_asr), 跳过自动提词")
    if not lines:
        print("[H3 Subtitle] v2.163 口播字幕轴: 没有可用文案(卡片/提示词都空), 保留静态字幕")
        return None

    cues = [[] for _ in range(len(wins))]
    film_cues = []
    _stats = {}

    if mode in ("global", "asr"):
        g = (align_lines(lines, spans, film_dur, stats=_stats, env=_env,
                         env_hop=_env_hop)
             if mode == "global" else list(_asr_cues))
        # v2.171: 每条 cue 只归属一段（按句中点），不再"跨段两段都烧"。
        # 旧逻辑把跨段句在上一段尾部烧一次、下一段开头再烧一次 —— 连续播放时
        # 就是同一句字幕连着出现两遍、和口型完全对不上，这是"全部错位"的主因之一。
        for (a, b, t) in g:
            mid = 0.5 * (a + b)
            i = None
            for k, (w0, wd) in enumerate(wins):
                if w0 <= mid < w0 + wd:
                    i = k
                    break
            if i is None:
                i = len(wins) - 1 if mid >= wins[-1][0] + wins[-1][1] else 0
            w0, wd = wins[i]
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
            # 逐段模式：包络也要按本段窗口切片，否则"呼吸点"时间基准对不上
            _env_local = None
            if _env is not None and _env_hop > 0:
                _a0 = int(max(0.0, w0) / _env_hop)
                _a1 = int(min(film_dur, w0 + wd) / _env_hop) + 2
                if _a1 > _a0:
                    _env_local = _env[_a0:_a1]
            for (a, b, t) in align_lines(my, local_spans, wd, stats=_stats,
                                         env=_env_local, env_hop=_env_hop):
                cues[i].append((a, b, t))
                film_cues.append((i, round(a + w0, 3), round(b + w0, 3), t))

    total_cues = sum(len(c) for c in cues)
    if not total_cues:
        return None
    print(
        f"[H3 Subtitle] v2.171 口播字幕轴同步: 文案 {len(lines)} 句 (来源: {source}, "
        f"模式: {mode}), 语音段 {len(spans)}, 有效语音 "
        f"{sum(e - s for s, e in spans):.2f}s / 全长 {film_dur:.2f}s → "
        f"{total_cues} 条 cue 分发到 {sum(1 for c in cues if c)}/{len(cues)} 段"
        f" | 句界吸附 {_stats.get('snapped', 0)}/{_stats.get('bounds', 0)}"
        + (f" | 候选 {_stats.get('route')}" if _stats.get("route") else "")
        + (f" | cov={_stats.get('cov')}" if _stats.get("cov") is not None else "")
    )
    # v2.171: 把每条 cue 的时间表打进日志 —— 错位排查全靠这张表，
    # 只有"吸附 7/7"这种汇总数字是没法判断到底偏在哪一句的。
    _shown = 0
    for i, seg in enumerate(cues):
        for (a, b, t) in seg:
            if _shown >= 40:
                break
            print(f"[H3 Subtitle]   seg{i + 1} {a:6.2f}-{b:6.2f} ({b - a:4.2f}s) {t[:20]}")
            _shown += 1
    # v2.171: 文案和音频对不上时（句数差太多）先喊一声 —— 这种情况任何对齐算法
    # 都救不回来，只能提示用户换文案，否则用户看到的就是"字幕全部错位"。
    _avg = float(film_dur) / max(1, len(lines))
    if _avg > 12.0 or _avg < 0.6:
        print(
            f"[H3 Subtitle] 警告 文案 {len(lines)} 句 / 音频 {film_dur:.1f}s, 平均每句 "
            f"{_avg:.1f}s —— 文案很可能不是这段音频念的内容, 字幕会整体错位, "
            f"请确认字幕块与配音文本一致"
        )
    # v2.178: mode=asr 时把每段的提词按分镜拆开落一份 .clips.json,
    # 前端「导入提词到卡片」按钮读它一键回填到对应卡片的 Subtitle 框。
    # 只落草稿、不改工作流; 写失败不影响出片。
    if mode == "asr" and asr_key:
        try:
            from . import bsai_h3_subtitle_asr as _asr_mod
        except Exception:
            try:
                import bsai_h3_subtitle_asr as _asr_mod
            except Exception:
                _asr_mod = None
        if _asr_mod is not None:
            _segs = []
            for i, seg in enumerate(cues):
                if not seg:
                    continue
                _segs.append({
                    "index": i,
                    "start": min(a for (a, _b, _t) in seg),
                    "end": max(b for (_a, b, _t) in seg),
                    "lines": [t for (_a, _b, t) in seg],
                })
            _asr_mod.write_clip_draft(asr_key, _segs, source=source,
                                      srt=_asr_mod.srt_path(asr_key))
    return {"mode": mode, "source": source, "lines": len(lines),
            "cues": cues, "film_cues": film_cues, "spans": len(spans),
            "snapped": _stats.get("snapped", 0), "bounds": _stats.get("bounds", 0),
            "dips": _stats.get("dips", 0), "coverage": _stats.get("cov")}
