# -*- coding: utf-8 -*-
"""Read one clip duration from an outer promptN block."""
import re

FPS = 24
MAX_CLIPS = 512
MAX_CLIP_DURATION_SECONDS = 15.0
DEFAULT_SEGMENT_MARKER = "===== promptN ====="

DURATION_RE = re.compile(
    r"(?<![\w.:])(\d+(?:\.\d+)?)\s*-?\s*"
    r"(hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s|小时|分钟|秒)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
DURATION_UNIT_SECONDS = {
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "秒": 1.0, "分钟": 60.0, "小时": 3600.0,
}
SECTION_BODY_RE = re.compile(r"(?ims)^([a-z_]+):[ \t]*(.*?)(?=^[a-z_]+:[ \t]*|\Z)")
OUTPUT_CONTEXT_RE = re.compile(
    r"\b(?:clip|video|segment|generation|output|duration|length|runtime|dance|performance)\b"
    r"|(?:视频|片段|时长|长度|舞蹈|表演)", re.IGNORECASE,
)
AUDIO_BEFORE_RE = re.compile(
    r"(?:<Audio\s+\d+>|\b(?:audio|song|track|soundtrack|music)\b)[^.!?\n]{0,24}$",
    re.IGNORECASE,
)
AUDIO_AFTER_RE = re.compile(
    r"^[ \t,;:-]*(?:(?:of|for|from)[ \t]+)?(?:audio|song|track|soundtrack|music)\b",
    re.IGNORECASE,
)
# 已经是 ===== prompt_N ===== 分段格式（含 ===== prompt 1 ===== / ===== clip_3 =====）
_PROMPT_MARKER_LINE_RE = re.compile(
    r"(?m)^[ \t]*=+[ \t]*(?:prompt|clip)[ \t_\-]*0*\d+[ \t]*=+[ \t]*$",
    re.IGNORECASE,
)


def _flexible_marker_literal(value):
    pieces = re.split(r"([ \t]+)", value)
    return "".join(r"[ \t]*" if piece and piece.isspace() else re.escape(piece) for piece in pieces)


def _marker_pattern(marker_template):
    template = str(marker_template or DEFAULT_SEGMENT_MARKER).strip() or DEFAULT_SEGMENT_MARKER
    placeholder = re.search(r"\{N\}|(prompt|clip)N|\bN\b", template, re.IGNORECASE)
    if placeholder:
        pattern = (
            _flexible_marker_literal(template[:placeholder.start()])
            + _flexible_marker_literal(placeholder.group(1) or "")
            + r"[ \t_\-]*"
            + r"(\d+)"
            + _flexible_marker_literal(template[placeholder.end():])
        )
        return re.compile(pattern, re.IGNORECASE), True
    return re.compile(_flexible_marker_literal(template), re.IGNORECASE), False


def _convert_legacy_storyboard_format(text):
    """Convert legacy [分镜N] format to ===== prompt_N ===== markers."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    # 已经是 ===== prompt_N ===== 分段格式时原样返回：否则二次转换会把每段的
    # 全局前缀再拼一层，段数翻倍、时长读到总纲里的总时长（v2.197 修）。
    if _PROMPT_MARKER_LINE_RE.search(raw):
        return raw
    # v2.197: [段N] 一镜到底对口型MV 格式优先（每段自带时长）
    segmented = _convert_segment_block_format(raw)
    if segmented is not None:
        return segmented
    # v2.253: 「### 分镜 N：场景名【12秒】」标题式分镜，不是该格式返回 None
    heading = _convert_heading_segment_format(raw)
    if heading is not None:
        return heading
    if not re.search(r"\[分镜\s*\d+\]", raw, re.IGNORECASE):
        return raw

    sb_match = re.search(r"\[分镜\s*\d+\]", raw, re.IGNORECASE)
    opening = raw[:sb_match.start()]
    storyboard = raw[sb_match.start():]

    blocks = list(re.finditer(r"\[分镜\s*\d+\]", storyboard, re.IGNORECASE))
    segments = []
    for i, match in enumerate(blocks):
        start = match.start()
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(storyboard)
        block = storyboard[start:end].strip()
        seg = f"[Recommended duration]: 12 seconds\n{opening}\n\n{block}"
        segments.append(f"===== prompt_{i + 1} =====\n{seg}")

    return "\n\n".join(segments)


# v2.197 「[段N]」一镜到底对口型MV：第一个段标记之前 = 全局提示词，
# 一段 = 一条 clip，时长取段内最后一个 "A-B秒" 区间的末值。
# 行首锚定 + 段号必须是数字：[段间 Motion Context] / [段首承接] 不算段标记。
_SEGMENT_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?[\[【][ \t]*(?:分镜|段|Segment|Seg)[ \t]*(\d+)[ \t]*[\]】]"
)
_SEGMENT_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*(?:秒|s|sec)",
    re.IGNORECASE,
)
# v2.199 一镜到底枪战/动作脚本的段头是时间码区间：[段3] 00:24–00:36 S3 ...
# 之前只认 "0-12秒"，时间码一律读不到 → 段段回落 12s 默认值。
_SEGMENT_TIMECODE_RE = re.compile(
    r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?[ \t]*[-–—~至到][ \t]*"
    r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])"
)
# 段首显式声明的单段时长：[Recommended duration]: 12 seconds
_RECOMMENDED_DURATION_RE = re.compile(
    r"(?im)^[ \t]*\[[ \t]*Recommended[ \t]+duration[ \t]*\][ \t]*[:：][ \t]*"
    r"(\d+(?:\.\d+)?)[ \t]*(?:seconds?|secs?|s|秒)?"
)

# v2.253 「标题式分镜」：### 分镜 1：门口空手打倒双打手【12秒】
# 段标记是标题里**不带括号**的「分镜 N」，单段时长取标题末尾的【12秒】
# （正文里的「共 6 个分镜，每镜 12 秒」是总纲，读正文会拿到 72）。
# 口径: 带括号的 [分镜1] / 【段1】 不进这条分支（走 _SEGMENT_BLOCK_RE，行为不变）。
_HEADING_SEGMENT_LINE_RE = re.compile(
    r"(?m)^[ \t]*(#{1,6}[ \t]*)?分镜[ \t]*(\d+)[ \t]*([：:]?)[ \t]*([^\n]*)$"
)
_HEADING_DURATION_TAG_RE = re.compile(
    r"[\[【（(][ \t]*(\d+(?:\.\d+)?)[ \t]*(?:秒|s\b|sec)?[ \t]*[\]】）)]",
    re.IGNORECASE,
)
_HEADING_LOOSE_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)[ \t]*(?:秒|s\b|sec)",
    re.IGNORECASE,
)


def _timecode_to_seconds(hh_or_mm, mm_or_ss, ss):
    """'00:12' 视为 MM:SS，'00:00:12' 视为 HH:MM:SS。"""
    if ss is None:
        return float(int(hh_or_mm) * 60 + int(mm_or_ss))
    return float(int(hh_or_mm) * 3600 + int(mm_or_ss) * 60 + int(ss))


def _segment_block_seconds(text):
    """单段时长。优先级：段头时间码 > 段头 A-B秒 > 段内最后一个 A-B秒（旧版兼容）。

    只看段头那一行很关键：一镜到底脚本的段内还有节拍时刻表（如 9-12秒、00:09–00:12），
    扫整段会把节拍区间的 3s 当成单段时长。
    """
    raw = str(text or "")
    first_line = raw.split("\n", 1)[0]

    # v2.253: 段头显式时长标签（【12秒】）优先，标题式分镜的唯一权威
    tag = _HEADING_DURATION_TAG_RE.search(first_line)
    if tag:
        return float(tag.group(1))

    tc = list(_SEGMENT_TIMECODE_RE.finditer(first_line))
    if tc:
        m0 = tc[0]
        start_sec = _timecode_to_seconds(m0.group(1), m0.group(2), m0.group(3))
        end_sec = _timecode_to_seconds(m0.group(4), m0.group(5), m0.group(6))
        span = end_sec - start_sec
        return span if span > 0 else end_sec

    rng = list(_SEGMENT_RANGE_RE.finditer(first_line))
    if rng:
        m0 = rng[0]
        start_v, end_v = float(m0.group(1)), float(m0.group(2))
        return end_v - start_v if start_v > 0 else end_v

    last = None
    for match in _SEGMENT_RANGE_RE.finditer(raw):
        last = match
    return float(last.group(2)) if last else None


def _heading_segment_marks(raw):
    """v2.253 标题式分镜的段标记：[(num, start, end, tail)]，end = 标题行末。"""
    marks = []
    for match in _HEADING_SEGMENT_LINE_RE.finditer(str(raw or "")):
        tail = (match.group(4) or "").strip()
        tagged = bool(tail) and tail[0] in "【[（("
        if not (match.group(1) or (match.group(3) or "") or tagged):
            continue
        marks.append((int(match.group(2)), match.start(), match.end(), tail))
    return marks


def _heading_duration_seconds(tail):
    """标题末尾的【12秒】/（12 秒）；读不到返回 None。"""
    raw = str(tail or "")
    match = _HEADING_DURATION_TAG_RE.search(raw)
    if match:
        return float(match.group(1))
    match = _HEADING_LOOSE_DURATION_RE.search(raw)
    return float(match.group(1)) if match else None


def _strip_trailing_rules(text):
    """去掉尾部 --- / *** / ___ 分隔线（标题式脚本常拿它收尾）。"""
    lines = str(text or "").split("\n")
    while lines and re.fullmatch(r"[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*", lines[-1]):
        lines.pop()
    return "\n".join(lines).strip()


def _convert_heading_segment_format(text):
    """v2.232: 把「### 分镜 N：场景名【12秒】」转成 ===== prompt_N ===== 分段。

    不是标题式格式时返回 None，调用方继续走 [分镜N] 旧路径（行为不变）。
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    marks = _heading_segment_marks(raw)
    if not marks:
        return None
    opening = _strip_trailing_rules(_strip_aux_sections(raw[:marks[0][1]]))
    segments = []
    for i, (num, start, end, tail) in enumerate(marks):
        next_pos = marks[i + 1][1] if i + 1 < len(marks) else len(raw)
        block = raw[start:next_pos].strip()
        duration_sec = _heading_duration_seconds(tail)
        if duration_sec is None:
            duration_sec = _segment_block_seconds(block)
        if duration_sec is None:
            duration_sec = 12.0
        seg = f"[Recommended duration]: {_format_seconds(duration_sec)} seconds\n{opening}\n\n{block}"
        segments.append(f"===== prompt_{i + 1} =====\n{seg}")
    return "\n\n".join(segments)


def _format_seconds(value):
    return ("%.3f" % float(value)).rstrip("0").rstrip(".")


# 制作表整块剔除：运镜与接缝总表 / 行走路线总表(真一镜版) / H3 管线参数 / 人声分布总表
# 只服务排产，里面写着"视频 148.25 秒与音频 149.16 秒"这类总时长，带进每段会被当成
# 单段时长读到（>15s 直接报错）。[整体风格] / [一镜到底总纲] / 角色档案 /
# 道具档案 保留。关键词表与 web/extender.js 的 H3_AUX_SECTION_KEYS 同口径。
_AUX_SECTION_RE = re.compile(
    r"(?ms)^[ \t]*[\[【](?=[^\]】\n]*(?:总表|管线参数|人声分布|行走路线))[^\]】\n]*[\]】].*?"
    r"(?=^[ \t]*[\[【][^\]】\n]*[\]】]|\Z)"
)


def _strip_aux_sections(text):
    raw = str(text or "")
    stripped = _AUX_SECTION_RE.sub("", raw)
    return stripped if stripped.strip() else raw


def _convert_segment_block_format(text):
    """把「[段N]」脚本转成 ===== prompt_N ===== 分段，时长按段内区间末值写。

    不是「[段N]」格式时返回 None，调用方继续走 [分镜N] 旧路径（行为不变）。
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    marks = list(_SEGMENT_BLOCK_RE.finditer(raw))
    if not marks:
        return None
    opening = _strip_aux_sections(raw[:marks[0].start()])
    segments = []
    for i, match in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        block = raw[match.start():end].strip()
        duration_sec = _segment_block_seconds(block) or 12.0
        seg = f"[Recommended duration]: {_format_seconds(duration_sec)} seconds\n{opening}\n\n{block}"
        segments.append(f"===== prompt_{i + 1} =====\n{seg}")
    return "\n\n".join(segments)


def _split_prompt_segments(text, segment_marker=DEFAULT_SEGMENT_MARKER):
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    raw = _convert_legacy_storyboard_format(raw)
    marker_re, has_number = _marker_pattern(segment_marker)
    headers = list(marker_re.finditer(raw))
    if not headers:
        prompt = raw.strip()
        if not prompt:
            raise ValueError("the official reference prompt is empty.")
        return [{"label": 1, "marker": "", "prompt": prompt}]
    if len(headers) > MAX_CLIPS:
        raise ValueError(f"the prompt exceeds the {MAX_CLIPS}-segment limit.")
    segments = []
    for position, header in enumerate(headers):
        end = headers[position + 1].start() if position + 1 < len(headers) else len(raw)
        prompt = raw[header.end():end].strip()
        label = int(header.group(1)) if has_number else position + 1
        if label < 1:
            raise ValueError("segment marker numbers must start at 1.")
        if not prompt:
            raise ValueError(f"segment marker {header.group(0)!r} has no prompt text after it.")
        segments.append({"label": label, "marker": header.group(0), "prompt": prompt})
    return segments


def _duration_matches(text):
    raw = str(text or "")
    values = []
    for match in DURATION_RE.finditer(raw):
        start, end = match.span()
        before = raw[max(0, start - 40):start]
        after = raw[end:end + 32]
        output_before = bool(OUTPUT_CONTEXT_RE.search(before[-32:]))
        output_after = bool(re.match(
            r"^[ \t-]*(?:clip|video|segment|dance|performance)\b|^[ \t-]*(?:视频|片段|舞蹈|表演)",
            after,
            re.IGNORECASE,
        ))
        audio_context = bool(AUDIO_BEFORE_RE.search(before) or AUDIO_AFTER_RE.match(after))
        if (audio_context and not output_after) or not (output_before or output_after):
            continue
        value, unit = match.groups()
        values.append(float(value) * DURATION_UNIT_SECONDS[unit.casefold()])
    return values


def _max_duration_seconds(text):
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    # v2.199 段首的 [Recommended duration] 是权威单段时长，先认它。
    # 否则整段文本一起扫最大值时，全局头里的「总时长 132s」会盖掉 12s，
    # 每段都读成 132s 并直接报 >15s 错误（一镜到底枪战脚本必踩）。
    declared = _RECOMMENDED_DURATION_RE.search(raw)
    if declared:
        return float(declared.group(1))
    summary = next(
        (match.group(2) for match in SECTION_BODY_RE.finditer(raw) if match.group(1).casefold() == "summary"),
        "",
    )
    durations = _duration_matches(summary)
    if not durations:
        durations = _duration_matches(raw)
    return max(durations) if durations else None


class A_MiniMaxH3StoryboardDuration:
    CATEGORY = "A-BSAI/H3"
    FUNCTION = "parse_duration"
    OUTPUT_NODE = False
    RETURN_TYPES = ("FLOAT", "FLOAT")
    RETURN_NAMES = ("clip_duration_sec", "start_time_sec")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_source": (
                    "STRING",
                    {
                        "forceInput": True,
                        "multiline": True,
                        "tooltip": "Split by the segment-marker template; default is ===== promptN =====.",
                    },
                ),
                "length": (
                    "INT",
                    {
                        "default": 124,
                        "min": 5,
                        "max": 3600,
                        "step": 17,
                        "tooltip": "Fallback frame count used when the selected segment has no explicit duration.",
                    },
                ),
                "clip_index": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": MAX_CLIPS,
                        "step": 1,
                        "tooltip": "Select by segment-marker order; duplicate marker numbers are still counted in appearance order.",
                    },
                ),
                "video_duration_sec": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 86400.0,
                        "step": 0.1,
                        "tooltip": "Fallback only when there is a single prompt segment and no explicit duration inside it.",
                    },
                ),
            },
            "optional": {
                "segment_marker": (
                    "STRING",
                    {
                        "forceInput": True,
                        "default": DEFAULT_SEGMENT_MARKER,
                        "tooltip": "Optional string input to override the segment marker; N in the template is the index, and without N segments are numbered in appearance order.",
                    },
                ),
            },
        }

    def parse_duration(self, prompt_source, length, clip_index, video_duration_sec=0.0, segment_marker=DEFAULT_SEGMENT_MARKER):
        segments = _split_prompt_segments(prompt_source, segment_marker)
        index = int(clip_index)
        if index < 1 or index > len(segments):
            raise ValueError(
                f"clip_index={index} is out of range: the prompt has {len(segments)} segments, use 1-{len(segments)}."
            )

        # 先解析每一段的时长，用于计算前面所有段的累计起始时间
        all_durations = []
        for seg in segments:
            d = _max_duration_seconds(seg["prompt"])
            if d is None:
                if len(segments) == 1 and float(video_duration_sec or 0.0) > 0:
                    d = float(video_duration_sec)
                else:
                    d = max(5.0 / FPS, int(length) / FPS)
            if d > MAX_CLIP_DURATION_SECONDS:
                raise ValueError(
                    f"detected CLIP duration {d:.3f}s exceeds the 15s per-segment MiniMax H3 limit; split the prompt or shorten the duration."
                )
            all_durations.append(float(d))

        duration_sec = all_durations[index - 1]
        start_time_sec = float(sum(all_durations[:index - 1]))
        return (duration_sec, start_time_sec)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


class A_MiniMaxH3SegmentCount:
    """统计提示词里实际有几个 prompt 段，供片段序号做 1~N 自动回绕。

    与 A_MiniMaxH3StoryboardDuration / A_MiniMaxH3StoryboardRefVideo 使用同一套分段规则，
    保证回绕上界 = 真实段数，换 13 段、20 段提示词都不用改工作流。
    """

    CATEGORY = "A-BSAI/H3"
    FUNCTION = "count_segments"
    OUTPUT_NODE = False
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("segment_count",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_source": (
                    "STRING",
                    {
                        "forceInput": True,
                        "multiline": True,
                        "tooltip": "The full official prompt; the segment count equals the number of segment markers.",
                    },
                ),
            },
            "optional": {
                "segment_marker": (
                    "STRING",
                    {
                        "forceInput": True,
                        "default": DEFAULT_SEGMENT_MARKER,
                        "tooltip": "Keep consistent with the duration parser node; uses the default marker when unconnected.",
                    },
                ),
            },
        }

    def count_segments(self, prompt_source, segment_marker=DEFAULT_SEGMENT_MARKER):
        segments = _split_prompt_segments(prompt_source, segment_marker or DEFAULT_SEGMENT_MARKER)
        return (len(segments),)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


class _AnyType(str):
    """通配类型：optional 输入可以接 IMAGE / LATENT / 任意东西。"""

    def __ne__(self, other):
        return False


ANY_TYPE = _AnyType("*")


class A_MiniMaxH3AutoChainAll:
    """一次运行、运行次数填 1，也能把全部分镜跑完。

    做法：本段执行完（或 at least 走到末端节点）后，把这个 prompt 原样复制一份，
    只把 SeedNode 的 seed 改成「上一段 + 1」，再通过 PromptServer 的队列塞回去。
    因为 seed 同时驱动片段序号，所以下一段就是下一镜；走到最后一段就停，不会无限循环。
    """

    CATEGORY = "A-BSAI/H3"
    FUNCTION = "chain_next"
    OUTPUT_NODE = True
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("next_seed",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed": (
                    "INT",
                    {
                        "forceInput": True,
                        "min": -9223372036854775807,
                        "max": 9223372036854775807,
                        "tooltip": "Seed from the SeedNode; it also drives the clip index.",
                    },
                ),
                "segment_count": (
                    "INT",
                    {
                        "forceInput": True,
                        "min": 0,
                        "max": MAX_CLIPS,
                        "tooltip": "Connect the segment-count node; it decides how far the chain runs.",
                    },
                ),
                "enable": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "Auto-chain: On",
                        "label_off": "Auto-chain: Off",
                        "tooltip": "When off this is a normal single-segment render; the next segment is not chained automatically.",
                    },
                ),
            },
            "optional": {
                "after": (
                    ANY_TYPE,
                    {
                        "forceInput": True,
                        "tooltip": "Connect a downstream output (e.g. a 4K index switch) so this segment fully finishes before the next one; when unconnected the next segment chains immediately after submit.",
                    },
                ),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    def chain_next(self, seed, segment_count, enable=True, after=None, prompt=None, unique_id=None):
        total = int(segment_count or 0)
        current = int(seed)
        if not enable or total <= 0:
            return (current,)

        index = (current - 1) % total + 1
        if index >= total:
            print(f"[A-AutoChain] segment {index}/{total} is the last one; this run ends here.")
            return (current,)

        entry = (prompt or {}).get(str(unique_id)) or {}
        link = (entry.get("inputs") or {}).get("seed")
        if not (isinstance(link, (list, tuple)) and link):
            print("[A-AutoChain] seed is not connected; automatic chaining is unavailable.")
            return (current,)

        next_seed = current + 1
        src_id = str(link[0])
        try:
            import asyncio, copy, time, uuid
            from server import PromptServer
            import execution as execution_mod

            server = PromptServer.instance
            new_prompt = copy.deepcopy(dict(prompt))
            new_prompt[src_id]["inputs"]["seed"] = next_seed
            prompt_id = str(uuid.uuid4())

            async def _enqueue():
                valid = await execution_mod.validate_prompt(prompt_id, new_prompt, None)
                if not valid[0]:
                    raise RuntimeError(f"chain validation failed: {valid[1]} | {valid[3]}")
                number = server.number
                server.number = number + 1
                extra_data = {"create_time": int(time.time() * 1000)}
                client_id = getattr(server, "client_id", None)
                if client_id:
                    extra_data["client_id"] = client_id
                server.prompt_queue.put(
                    (number, prompt_id, new_prompt, extra_data, valid[2], {})
                )
                return prompt_id

            future = asyncio.run_coroutine_threadsafe(_enqueue(), server.loop)
            queued_id = future.result(timeout=60.0)
            print(
                f"[A-AutoChain] segment {index}/{total} done; segment {index + 1} queued automatically"
                f"（seed={next_seed}, prompt_id={queued_id}）"
            )
        except Exception as exc:  # 续排失败只打日志，不打断本段结果
            print(f"[A-AutoChain] auto-chain failed: {exc!r}")
        return (next_seed,)


NODE_CLASS_MAPPINGS = {
    "A_MiniMaxH3StoryboardDuration": A_MiniMaxH3StoryboardDuration,
    "A_MiniMaxH3SegmentCount": A_MiniMaxH3SegmentCount,
    "A_MiniMaxH3AutoChainAll": A_MiniMaxH3AutoChainAll,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "A_MiniMaxH3StoryboardDuration": "[A] MiniMax H3 Official Prompt Duration Parser",
    "A_MiniMaxH3SegmentCount": "[A] MiniMax H3 Storyboard Segment Count",
    "A_MiniMaxH3AutoChainAll": "[A] Auto-Chain All Segments (run the full storyboard in one pass)",
}
