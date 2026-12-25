# -*- coding: utf-8 -*-
"""Parsing helpers for MiniMax H3 full-reference prompts."""
import re


SECTION_ORDER = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_SECTION_RE = re.compile(r"^([a-z_]+):[ \t]*(.*)$")
_SHOT_RE = re.compile(
    r"^\[Shot\s+(\d+)\](?:\s+At\s+(\d+):(\d{2})\.(\d{3}),)?\s*(.*)$"
)
_TIME_PREFIX_RE = re.compile(r"^At\s+\d+:\d{2}\.\d{3}")
_LEGACY_MARKER_RE = re.compile(r"\[分镜\s*\d+\]|@(?:图|视频|音频|img|vid|aud)\s*\d+", re.IGNORECASE)
_BROKEN_LABEL_RE = re.compile(r"<(?:Subject|Picture|Video|Audio)\d+>")
_SHOT_REF_RE = re.compile(r"\[Shot\s+(\d+)\]")
_LABEL_RE = re.compile(r"<(Subject|Picture|Video|Audio)\s+(\d+)>")
_SUMMARY_PREFIX_RE = re.compile(
    r"^\[((?:keyframe completion|reference generation|video editing|video continuation|"
    r"audio reuse|audio reference)(?:\s*\+\s*(?:keyframe completion|reference generation|"
    r"video editing|video continuation|audio reuse|audio reference))*)\]",
    re.IGNORECASE,
)
DEFAULT_SEGMENT_MARKER = "===== prompt_N ====="
MAX_CLIP_DURATION_SECONDS = 15.0
_DURATION_RE = re.compile(
    r"(?<![\w.:])(\d+(?:\.\d+)?)\s*-?\s*"
    r"(hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s|小时|分钟|秒)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
_DURATION_OUTPUT_CONTEXT_RE = re.compile(
    r"\b(?:clip|video|segment|generation|output|duration|length|runtime|dance|performance)\b"
    r"|(?:视频|片段|时长|长度|舞蹈|表演)",
    re.IGNORECASE,
)
_DURATION_AUDIO_BEFORE_RE = re.compile(
    r"(?:<Audio\s+\d+>|\b(?:audio|song|track|soundtrack|music)\b)[^.!?\n]{0,24}$",
    re.IGNORECASE,
)
_DURATION_AUDIO_AFTER_RE = re.compile(
    r"^[ \t,;:-]*(?:(?:of|for|from)[ \t]+)?(?:audio|song|track|soundtrack|music)\b",
    re.IGNORECASE,
)
_SECTION_BODY_RE = re.compile(
    r"(?ims)^([a-z_]+):[ \t]*(.*?)(?=^[a-z_]+:[ \t]*|\Z)"
)
_DURATION_UNIT_SECONDS = {
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "秒": 1.0, "分钟": 60.0, "小时": 3600.0,
}
_SOURCE_IMAGE_RE = re.compile(r"@(?:图|img)\s*(\d+)", re.IGNORECASE)
_NAMED_SOURCE_IMAGE_RE = re.compile(
    r"[\w\u3400-\u9fff·.-]+@(?:图|img)\s*(\d+)", re.IGNORECASE
)
_RECOMMENDED_DURATION_RE = re.compile(
    r"^\[Recommended duration\]:[ \t]*(\d+(?:\.\d+)?)[ \t]+seconds?[ \t]*$",
    re.IGNORECASE,
)

# v2.197 「[段N]」一镜到底对口型MV 格式：行首锚定 + 段号必须是数字，
# 所以 [段间 Motion Context] / [段首承接] 这类承接行不算段标记。
_SEGMENT_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?[\[【][ \t]*(?:分镜|段|Segment|Seg)[ \t]*(\d+)[ \t]*[\]】]"
)
_SEGMENT_BLOCK_STRIP_RE = re.compile(
    r"^[ \t]*[\[【][ \t]*(?:分镜|段|Segment|Seg)[ \t]*\d+[ \t]*[\]】][ \t]*[：:]?[ \t]*"
)
# 段内最后一个 "A-B秒" 区间的末值就是本段时长（0-3/3-6/6-9/9-12秒 → 12；尾段 4-5.1秒 → 5.1）
_SEGMENT_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*(?:秒|s|sec)",
    re.IGNORECASE,
)

# v2.253 「标题式分镜」：### 分镜 1：门口空手打倒双打手【12秒】
# 段标记是标题里**不带括号**的「分镜 N」，卡片名取「：」后的场景名，
# 单段时长取标题末尾的【12秒】（这是该格式唯一的时长权威 —— 正文常写
# 「共 6 个分镜，每镜 12 秒，总时长 72 秒」这类总纲，读正文会拿到总时长）。
# 口径: 带括号的 [分镜1] / 【段1】 不进这条分支（走各自的路径，行为不变）。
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


class OfficialPromptError(ValueError):
    pass


def _duration_matches(text):
    raw = str(text or "")
    values = []
    for match in _DURATION_RE.finditer(raw):
        start, end = match.span()
        before = raw[max(0, start - 40):start]
        after = raw[end:end + 32]
        output_before = bool(_DURATION_OUTPUT_CONTEXT_RE.search(before[-32:]))
        output_after = bool(re.match(
            r"^[ \t-]*(?:clip|video|segment|dance|performance)\b|^[ \t-]*(?:视频|片段|舞蹈|表演)",
            after,
            re.IGNORECASE,
        ))
        audio_context = bool(_DURATION_AUDIO_BEFORE_RE.search(before) or _DURATION_AUDIO_AFTER_RE.match(after))
        if (audio_context and not output_after) or not (output_before or output_after):
            continue
        value, unit = match.groups()
        values.append(float(value) * _DURATION_UNIT_SECONDS[unit.casefold()])
    return values


def extract_max_duration_seconds(text):
    """Return the largest clip/output duration, ignoring timecodes and source-audio lengths."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    summary = next(
        (match.group(2) for match in _SECTION_BODY_RE.finditer(raw) if match.group(1).casefold() == "summary"),
        "",
    )
    durations = _duration_matches(summary)
    if not durations:
        durations = _duration_matches(raw)
    return max(durations) if durations else None


def _flexible_marker_literal(value):
    pieces = re.split(r"([ \t]+)", value)
    return "".join(r"[ \t]*" if piece and piece.isspace() else re.escape(piece) for piece in pieces)


def _prompt_marker_pattern(marker_template):
    template = str(marker_template or DEFAULT_SEGMENT_MARKER).strip() or DEFAULT_SEGMENT_MARKER
    placeholder = re.search(
        r"\{N\}|(?P<word>prompt|clip)(?P<underscore>_?)N|\bN\b",
        template,
        re.IGNORECASE,
    )
    if placeholder:
        word = placeholder.group("word")
        fixed = word or ("" if placeholder.group(0) == "{N}" else placeholder.group(0)[:-1])
        separator = r"_?" if word and placeholder.group("underscore") else ""
        pattern = (
            _flexible_marker_literal(template[:placeholder.start()])
            + _flexible_marker_literal(fixed)
            + separator
            + r"(\d+)"
            + _flexible_marker_literal(template[placeholder.end():])
        )
        return re.compile(pattern, re.IGNORECASE), True
    return re.compile(_flexible_marker_literal(template), re.IGNORECASE), False


_LEGACY_STORYBOARD_SPLIT_RE = re.compile(
    r"\[(?:分镜|Shot|shot|SHOT)\s*\d+\]"
)

# 旧格式分段块的权威标记：只有 [分镜N] 才算旧格式，[Shot N] 属于官方六段格式内部标记。
_LEGACY_STORYBOARD_BLOCK_RE = re.compile(r"\[分镜\s*\d+\]")

# 已经是官方分段格式的行标记（===== prompt_1 ===== / ===== clip 02 ===== 等）。
_PROMPT_MARKER_LINE_RE = re.compile(
    r"^[ \t]*=+\s*(?:prompt|clip)[_\s]*0*\d+\s*=+[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)


def _parse_legacy_subject_definitions(opening):
    """Extract @图N -> definition line mapping from legacy opening section."""
    defs = {}
    for section_match in re.finditer(
        r"\[(?:角色档案|道具档案)\]：\s*\n(.*?)(?=\n\n|\[|S\d)",
        opening, re.DOTALL,
    ):
        for line in section_match.group(1).split("\n"):
            line = line.strip()
            if not line:
                continue
            m = re.match(r"(.+?)@(?:图|img)\s*(\d+)\s*[，,]\s*(.+)", line, re.IGNORECASE)
            if m:
                defs[m.group(2)] = f"@img{m.group(2)} identifies {m.group(1).strip()}: {m.group(3).strip()}"
    for m in re.finditer(
        r"S\d+\s+(.+?)@(?:图|img)\s*(\d+)\s*\([^)]*\)\s*[，,]\s*(.+)",
        opening, re.IGNORECASE,
    ):
        desc = m.group(3).strip()
        if len(desc) > 150:
            desc = desc[:150] + "..."
        defs[m.group(2)] = f"@img{m.group(2)} identifies {m.group(1).strip()}: {desc}"
    return defs


def _segment_block_seconds(text):
    """段头显式时长标签（【12秒】/（12 秒））→ 否则段内最后一个 "A-B秒" 区间的末值；读不到返回 None。"""
    raw = str(text or "")
    head = raw.split("\n", 1)[0]
    tag = _HEADING_DURATION_TAG_RE.search(head)
    if tag:
        return float(tag.group(1))
    last = None
    for match in _SEGMENT_RANGE_RE.finditer(raw):
        last = match
    return float(last.group(2)) if last else None


def _format_seconds(value):
    """12.0 -> '12'，5.1 -> '5.1'（写进 [Recommended duration] 行）。"""
    return ("%.3f" % float(value)).rstrip("0").rstrip(".")


def _segment_style_text(opening):
    """取 [整体风格] 一段话（没有就退 [一镜到底总纲] / [统一运镜]），只到本节结束，不把后面的施工表拖进来。"""
    for key in ("整体风格", "一镜到底总纲", "统一运镜"):
        match = re.search(
            r"[\[【][ \t]*" + key + r"[ \t]*[\]】][：:][ \t]*"
            r"(.+?)(?:\n[ \t]*\n|\n[ \t]*[\[【]|\Z)",
            opening, re.DOTALL,
        )
        if match:
            text = " ".join(match.group(1).split())
            return text[:150] + "..." if len(text) > 150 else text
    # v2.253: 标题式脚本的常见写法是散文前缀（「统一风格：电影级动作片，16:9，夜店霓虹光影…」）
    match = re.search(
        r"(?:统一风格|整体风格)[ \t]*[:：][ \t]*"
        r"(.+?)(?:\n[ \t]*\n|\n[ \t]*[#\-*]|\Z)",
        opening, re.DOTALL,
    )
    if match:
        text = " ".join(match.group(1).split())
        return text[:150] + "..." if len(text) > 150 else text
    return ""


def _convert_segment_block_format(text):
    """v2.197: 把「[段N]」一镜到底对口型MV 脚本转成官方六段提示词。

    与 [分镜N] 旧格式的区别只有两处，其余逐字沿用：
      * 段标记是 [段N]/【段N】/Segment N（行首锚定，段号必须是数字）；
      * 每段时长取自该段自己的 "A-B秒" 区间末值（12 段 12 秒、尾段 5.1 秒那种），
        不再统一写死 12 秒 —— 尾段短一截是这个格式的正常形态。
    不是「[段N]」格式时返回 None，调用方继续走 [分镜N] 旧路径（行为不变）。
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    marks = list(_SEGMENT_BLOCK_RE.finditer(raw))
    if not marks:
        return None

    opening = raw[:marks[0].start()]
    subject_defs = _parse_legacy_subject_definitions(opening)
    style_text = _segment_style_text(opening)

    segments = []
    for i, match in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        block = raw[match.start():end].strip()
        body = _SEGMENT_BLOCK_STRIP_RE.sub("", block, count=1).strip()

        used_ids = sorted(set(m.group(1) for m in _SOURCE_IMAGE_RE.finditer(body)), key=int)
        seg_defs = [subject_defs[nid] for nid in used_ids if nid in subject_defs]
        duration_sec = _segment_block_seconds(body) or 12.0

        lines = []
        lines.append("subject_definitions:")
        lines.extend(seg_defs or ["N/A"])
        lines.append("")
        lines.append("summary:")
        lines.append(f"[reference generation + audio reference] {style_text}".rstrip())
        lines.append("")
        lines.append("retention_analysis:")
        lines.append("N/A")
        lines.append("")
        lines.append("detailed_description:")
        lines.append(f"[Recommended duration]: {_format_seconds(duration_sec)} seconds")
        lines.append(style_text)
        lines.append("")
        lines.append(f"[Shot 1] {body}")
        lines.append("")
        lines.append("overall_soundscape:")
        lines.append("N/A")
        lines.append("")
        lines.append("non_diegetic_music:")
        lines.append("N/A")
        segments.append("\n".join(lines))

    return "\n\n".join(
        f"===== prompt_{idx + 1} =====\n{seg}" for idx, seg in enumerate(segments)
    )


def _heading_segment_marks(raw):
    """v2.253 标题式分镜的段标记：[(num, start, end, tail)]，end = 标题行末（正文从下一行起）。"""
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


_HEADING_PROSE_SUBJECT_RE = re.compile(
    r"\*\*([^\n*]*?)@(?:图|img)\s*(\d+)[^\n*]*\*\*", re.IGNORECASE
)


def _heading_prose_subject_defs(opening):
    """v2.253: 标题式脚本常把角色写在散文里（「已按 **柳香如@图1** 为唯一锁定角色」），
    没有 [角色档案] 段。这里只取名字、不编造外貌描述，让 @图N 能绑成本段的 <Subject N>。"""
    defs = {}
    for match in _HEADING_PROSE_SUBJECT_RE.finditer(str(opening or "")):
        name = match.group(1).strip(" 　:：，,、-—")
        if name:
            defs.setdefault(match.group(2), f"@img{match.group(2)} identifies {name}")
    return defs


def _convert_heading_segment_format(text):
    """v2.253: 把「### 分镜 1：场景名【12秒】」标题式脚本转成官方六段提示词。

    与 [段N] 格式的区别只有三处，其余逐字沿用：
      * 段标记是标题里**不带括号**的「分镜 N」（行首锚定，带括号的仍走老路径）；
      * 单段时长取标题末尾的【12秒】—— 正文里的「共 6 个分镜，每镜 12 秒」
        是总纲，读正文会拿到 72；标题读不到才回落正文区间；
      * 正文从标题行的下一行起（标题壳「：场景名【12秒】」不会写进 [Shot 1]）。
    不是标题式格式时返回 None，调用方继续走 [分镜N] 旧路径（行为不变）。
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    marks = _heading_segment_marks(raw)
    if not marks:
        return None

    opening = raw[:marks[0][1]]
    subject_defs = _parse_legacy_subject_definitions(opening)
    for nid, line in _heading_prose_subject_defs(opening).items():
        subject_defs.setdefault(nid, line)
    style_text = _segment_style_text(opening)

    segments = []
    for i, (num, _start, end, tail) in enumerate(marks):
        next_pos = marks[i + 1][1] if i + 1 < len(marks) else len(raw)
        body = raw[end:next_pos].strip()

        used_ids = sorted(set(m.group(1) for m in _SOURCE_IMAGE_RE.finditer(body)), key=int)
        seg_defs = [subject_defs[nid] for nid in used_ids if nid in subject_defs]
        duration_sec = _heading_duration_seconds(tail)
        if duration_sec is None:
            duration_sec = _segment_block_seconds(body)
        if duration_sec is None:
            duration_sec = 12.0

        lines = []
        lines.append("subject_definitions:")
        lines.extend(seg_defs or ["N/A"])
        lines.append("")
        lines.append("summary:")
        lines.append(f"[reference generation + audio reference] {style_text}".rstrip())
        lines.append("")
        lines.append("retention_analysis:")
        lines.append("N/A")
        lines.append("")
        lines.append("detailed_description:")
        lines.append(f"[Recommended duration]: {_format_seconds(duration_sec)} seconds")
        lines.append(style_text)
        lines.append("")
        lines.append(f"[Shot 1] {body}")
        lines.append("")
        lines.append("overall_soundscape:")
        lines.append("N/A")
        lines.append("")
        lines.append("non_diegetic_music:")
        lines.append("N/A")
        segments.append("\n".join(lines))

    return "\n\n".join(
        f"===== prompt_{idx + 1} =====\n{seg}" for idx, seg in enumerate(segments)
    )


def _convert_legacy_storyboard_format(text):
    """Convert legacy [分镜N] BSAI H3 Film Factory format to official six-section prompt."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    # 已经是官方分段格式（含 ===== prompt_N ===== 行）时原样返回，绝不走旧格式转换。
    if _PROMPT_MARKER_LINE_RE.search(raw):
        return raw
    # v2.197: [段N] 一镜到底格式优先（每段自带时长），不是该格式时返回 None
    segment_converted = _convert_segment_block_format(raw)
    if segment_converted is not None:
        return segment_converted
    # v2.253: 「### 分镜 N：场景名【12秒】」标题式分镜（不含括号段标记），不是该格式返回 None
    heading_converted = _convert_heading_segment_format(raw)
    if heading_converted is not None:
        return heading_converted
    # 旧格式只由 [分镜N] 触发；[Shot N] 是官方六段格式内部的镜头标记，
    # 不能当作旧格式分隔符，否则按 [分镜N] 切块会切出 0 段、返回空串
    # （上游表现为 OfficialPromptError: 官方参考生提示词为空）。
    if not _LEGACY_STORYBOARD_BLOCK_RE.search(raw):
        return raw

    sb_match = _LEGACY_STORYBOARD_BLOCK_RE.search(raw)
    opening = raw[:sb_match.start()]
    storyboard = raw[sb_match.start():]

    subject_defs = _parse_legacy_subject_definitions(opening)

    blocks = list(re.finditer(r"\[分镜\s*\d+\]", storyboard, re.IGNORECASE))
    style_match = re.search(r"\[整体风格\]：\s*(.+)", opening, re.DOTALL)
    style_text = style_match.group(1).strip() if style_match else ""
    if len(style_text) > 150:
        style_text = style_text[:150] + "..."

    segments = []
    for i, match in enumerate(blocks):
        start = match.start()
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(storyboard)
        block = storyboard[start:end].strip()
        body = re.sub(r"^\s*\[分镜\s*\d+\]\s*[：:]\s*", "", block, count=1)

        used_ids = sorted(set(
            m.group(1) for m in _SOURCE_IMAGE_RE.finditer(body)
        ), key=int)
        seg_defs = [subject_defs[nid] for nid in used_ids if nid in subject_defs]

        lines = []
        lines.append("subject_definitions:")
        lines.extend(seg_defs)
        lines.append("")
        lines.append("summary:")
        lines.append(f"[reference generation + audio reference] {style_text}")
        lines.append("")
        lines.append("retention_analysis:")
        lines.append("N/A")
        lines.append("")
        lines.append("detailed_description:")
        lines.append("[Recommended duration]: 12 seconds")
        lines.append(style_text)
        lines.append("")
        lines.append(f"[Shot 1] {body}")
        lines.append("")
        lines.append("overall_soundscape:")
        lines.append("N/A")
        lines.append("")
        lines.append("non_diegetic_music:")
        lines.append("N/A")
        segments.append("\n".join(lines))

    return "\n\n".join(
        f"===== prompt_{idx + 1} =====\n{seg}" for idx, seg in enumerate(segments)
    )


def convert_source_image_refs(text):
    """Convert BSAI @图 source ids into stable H3 Subject and Picture labels."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    source_ids = list(dict.fromkeys(int(value) for value in _SOURCE_IMAGE_RE.findall(raw)))
    if not source_ids:
        return raw, {}
    if re.search(r"<Picture\s+\d+>", raw, re.IGNORECASE):
        raise OfficialPromptError("a single prompt cannot mix @imgN source ids with <Picture N> internal numbering.")

    sections = {
        match.group(1).casefold(): match.group(2)
        for match in _SECTION_BODY_RE.finditer(raw)
    }
    subject_text = sections.get("subject_definitions", "")
    subject_ids = list(dict.fromkeys(
        int(value) for value in _SOURCE_IMAGE_RE.findall(subject_text)
    ))
    subject_labels = {source_id: index for index, source_id in enumerate(subject_ids, 1)}
    picture_labels = {source_id: index for index, source_id in enumerate(source_ids, 1)}

    # BSAI source ids identify the library entries. Picture labels are local to
    # this prompt, while Subject labels follow subject_definitions order.
    lines = raw.split("\n")
    in_subject_definitions = False
    definition_re = re.compile(
        r"^\s*[^\n]*?@(?:图|img)\s*(\d+)\s+identifies\s+(.+?)\s*$",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        heading = re.match(r"^([a-z_]+):", line)
        if heading:
            in_subject_definitions = heading.group(1).casefold() == "subject_definitions"
            continue
        if not in_subject_definitions:
            continue
        match = definition_re.match(line)
        if not match:
            continue
        source_id = int(match.group(1))
        subject_id = subject_labels.get(source_id)
        picture_id = picture_labels.get(source_id)
        if subject_id is None or picture_id is None:
            continue
        description = match.group(2).strip()
        lines[index] = (
            f"<Subject {subject_id}> is {description} "
            f"Its visual reference is <Picture {picture_id}>."
        )

    prepared = "\n".join(lines)

    def replace_reference(match):
        source_id = int(match.group(1))
        subject_id = subject_labels.get(source_id)
        if subject_id is not None:
            return f"<Subject {subject_id}>"
        return f"<Picture {picture_labels[source_id]}>"

    converted = _NAMED_SOURCE_IMAGE_RE.sub(replace_reference, prepared)
    converted = _SOURCE_IMAGE_RE.sub(
        lambda match: (
            f"<Subject {subject_labels[int(match.group(1))]}>"
            if int(match.group(1)) in subject_labels
            else f"<Picture {picture_labels[int(match.group(1))]}>"
        ),
        converted,
    )
    return converted, picture_labels


def extract_recommended_duration_seconds(detailed_description):
    """Read the unique duration metadata line at the start of detailed_description."""
    lines = [line.strip() for line in str(detailed_description or "").splitlines()]
    matches = [
        (index, match)
        for index, line in enumerate(lines)
        if (match := _RECOMMENDED_DURATION_RE.fullmatch(line))
    ]
    metadata_lines = [
        line for line in lines if "[recommended duration]" in line.casefold()
    ]
    if len(metadata_lines) > 1:
        raise OfficialPromptError("detailed_description: [Recommended duration] must appear exactly once.")
    if not matches:
        if metadata_lines:
            raise OfficialPromptError(
                "[Recommended duration] must be written as [Recommended duration]: N seconds."
            )
        return None
    if len(matches) != 1:
        raise OfficialPromptError("detailed_description: [Recommended duration] must appear exactly once.")
    first_content = next((index for index, line in enumerate(lines) if line), None)
    if matches[0][0] != first_content:
        raise OfficialPromptError(
            "[Recommended duration] must be the first line after detailed_description:."
        )
    return float(matches[0][1].group(1))


def parse_official_prompt_segments(text, segment_marker=DEFAULT_SEGMENT_MARKER):
    """Split and validate full prompts using a configurable outer marker template."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    raw = _convert_legacy_storyboard_format(raw)
    marker_re, has_number = _prompt_marker_pattern(segment_marker)
    matches = list(marker_re.finditer(raw))
    if not matches:
        prompt = raw.strip()
        converted, picture_labels = convert_source_image_refs(prompt)
        parsed = parse_official_prompt(converted)
        duration_sec = extract_recommended_duration_seconds(
            parsed["sections"]["detailed_description"]
        )
        return [{
            "label": 1,
            "marker": "",
            "prompt": prompt,
            "converted_prompt": converted,
            "source_image_refs": picture_labels,
            "parsed": parsed,
            "duration_sec": duration_sec if duration_sec is not None else extract_max_duration_seconds(converted),
        }]
    if len(matches) > 512:
        raise OfficialPromptError("the prompt exceeds the 512-segment limit.")
    segments = []
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(raw)
        prompt = raw[match.end():end].strip()
        label = int(match.group(1)) if has_number else position + 1
        if label < 1:
            raise OfficialPromptError("segment marker numbers must start at 1.")
        if not prompt:
            raise OfficialPromptError(f"segment marker {match.group(0)!r} has no prompt text after it.")
        converted, picture_labels = convert_source_image_refs(prompt)
        parsed = parse_official_prompt(converted)
        duration_sec = extract_recommended_duration_seconds(
            parsed["sections"]["detailed_description"]
        )
        segments.append({
            "label": label,
            "marker": match.group(0),
            "prompt": prompt,
            "converted_prompt": converted,
            "source_image_refs": picture_labels,
            "parsed": parsed,
            "duration_sec": duration_sec if duration_sec is not None else extract_max_duration_seconds(converted),
        })
    return segments


def resolve_prompt_segment_duration(segment, segment_count, fallback_frames=124, video_duration_sec=0.0):
    """Use the largest clip duration in this prompt block, then safe fallbacks."""
    duration_sec = segment.get("duration_sec")
    if duration_sec is not None:
        duration_sec = float(duration_sec)
        source = "detailed_description" if "[Recommended duration]" in segment.get("prompt", "") else "prompt summary"
    # A whole-video duration is meaningful only when there is a single prompt block.
    elif int(segment_count) == 1 and float(video_duration_sec or 0.0) > 0:
        duration_sec = float(video_duration_sec)
        source = "video_duration_sec"
    else:
        duration_sec = max(5.0 / 24.0, int(fallback_frames) / 24.0)
        source = "fallback_length_frames"
    if duration_sec > MAX_CLIP_DURATION_SECONDS:
        raise OfficialPromptError(
            f"detected CLIP duration {duration_sec:.3f}s exceeds the 15s per-segment MiniMax H3 limit; split the prompt or shorten the duration."
        )
    return duration_sec, source


def parse_official_prompt(text):
    """Parse the six official full-reference sections and their Shot blocks."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        raise OfficialPromptError("the official reference prompt is empty.")
    if _LEGACY_MARKER_RE.search(raw):
        raise OfficialPromptError("legacy storyboard or @asset markers detected; use [Shot N] with <Picture N>/<Video N>/<Audio N> instead.")
    if _BROKEN_LABEL_RE.search(raw):
        raise OfficialPromptError("a space is required between the reference kind and its number, e.g. <Picture 1>.")

    sections = {}
    current = None
    for line in raw.split("\n"):
        match = _SECTION_RE.match(line)
        name = match.group(1) if match else None
        if name in SECTION_ORDER:
            if name in sections:
                raise OfficialPromptError(f"section {name}: appears more than once.")
            current = name
            sections[name] = [match.group(2)] if match.group(2) else []
        elif name and current is not None:
            raise OfficialPromptError(
                f"non-official section {name}: found; only the six official sections are accepted, in the documented order."
            )
        elif current is not None:
            sections[current].append(line)
        elif line.strip():
            raise OfficialPromptError(
                "the prompt must start at subject_definitions: and follow the six official sections in order."
            )

    missing = [name for name in SECTION_ORDER if name not in sections]
    if missing:
        raise OfficialPromptError("missing official section(s): " + ", ".join(missing))
    header_order = [
        match.group(1)
        for line in raw.split("\n")
        if (match := _SECTION_RE.match(line)) and match.group(1) in SECTION_ORDER
    ]
    if tuple(header_order) != SECTION_ORDER:
        raise OfficialPromptError(
            "the official section order must be: " + " -> ".join(SECTION_ORDER)
        )

    values = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    empty = [name for name, value in values.items() if not value]
    if empty:
        raise OfficialPromptError("these official sections are empty: " + ", ".join(empty))
    summary_prefix = _SUMMARY_PREFIX_RE.match(values["summary"])
    if not summary_prefix:
        raise OfficialPromptError(
            "summary: must start with an official task type, e.g. [reference generation + audio reference]."
        )
    tasks = [task.strip().casefold() for task in summary_prefix.group(1).split("+")]
    if len(tasks) != len(set(tasks)):
        raise OfficialPromptError("summary: the task type must not repeat.")

    detail_lines = values["detailed_description"].split("\n")
    markers = []
    for line_index, line in enumerate(detail_lines):
        match = _SHOT_RE.match(line)
        if match:
            minute, second, millis = match.group(2), match.group(3), match.group(4)
            start = None
            if minute is not None:
                if int(second) > 59:
                    raise OfficialPromptError(f"[Shot {match.group(1)}] timestamp seconds must be 00-59.")
                start = int(minute) * 60 + int(second) + int(millis) / 1000.0
            markers.append({
                "num": int(match.group(1)),
                "line_index": line_index,
                "timestamp": start,
                "first_line": match.group(5),
            })

    if not markers:
        raise OfficialPromptError("detailed_description: has no [Shot N] on its own line.")
    if [item["num"] for item in markers] != list(range(1, len(markers) + 1)):
        raise OfficialPromptError("shot numbers must start at [Shot 1] and increase by one.")
    if markers[0]["timestamp"] is not None or _TIME_PREFIX_RE.match(markers[0]["first_line"]):
        raise OfficialPromptError("the official format requires [Shot 1] without a timestamp.")
    for marker in markers[1:]:
        if marker["timestamp"] is None:
            raise OfficialPromptError(
                f"[Shot {marker['num']}] is missing an At MM:SS.mmm timestamp."
            )
    starts = [0.0] + [item["timestamp"] for item in markers[1:]]
    if any(current <= previous for previous, current in zip(starts, starts[1:])):
        raise OfficialPromptError("shot timestamps must strictly increase.")

    shots = []
    for index, marker in enumerate(markers):
        end_line = markers[index + 1]["line_index"] if index + 1 < len(markers) else len(detail_lines)
        body_lines = [marker["first_line"]] + detail_lines[marker["line_index"] + 1:end_line]
        body = "\n".join(body_lines).strip()
        if not body:
            raise OfficialPromptError(f"[Shot {marker['num']}] has no shot description.")
        shots.append({"num": marker["num"], "start_sec": starts[index], "body": body})

    opening = "\n".join(detail_lines[:markers[0]["line_index"]]).strip()
    if not opening:
        raise OfficialPromptError(
            "detailed_description: write one or two sentences of overall style before [Shot 1]."
        )
    return {"sections": values, "opening": opening, "shots": shots}


def _labels(text):
    return {(kind, int(number)) for kind, number in _LABEL_RE.findall(text or "")}


def _segment_retention_analysis(text, shot_index, active_labels):
    kept = []
    for line in (text or "").split("\n"):
        labels = _labels(line)
        if not labels:
            if line.strip() and line.strip().casefold() != "n/a":
                kept.append(line)
            continue
        if not labels.intersection(active_labels):
            continue
        shot_refs = [int(number) for number in _SHOT_REF_RE.findall(line)]
        if shot_refs and shot_index not in shot_refs:
            continue
        kept.append(_SHOT_REF_RE.sub("[Shot 1]", line))
    return "\n".join(kept).strip() or "N/A"


def extract_official_shot(parsed, shot_index, video_duration_sec=0.0, fallback_frames=124):
    shots = parsed["shots"]
    index = int(shot_index)
    if index < 1 or index > len(shots):
        raise OfficialPromptError(
            f"clip_index={index} is out of range; the prompt has {len(shots)} segments, use 1-{len(shots)}."
        )

    shot = shots[index - 1]
    start_sec = shot["start_sec"]
    if index < len(shots):
        end_sec = shots[index]["start_sec"]
        duration_sec = end_sec - start_sec
    elif float(video_duration_sec or 0.0) > start_sec:
        end_sec = float(video_duration_sec)
        duration_sec = end_sec - start_sec
    else:
        duration_sec = max(5.0 / 24.0, int(fallback_frames) / 24.0)

    sections = dict(parsed["sections"])
    active_labels = _labels(shot["body"])
    active_labels.update(_labels(sections["overall_soundscape"]))
    active_labels.update(_labels(sections["non_diegetic_music"]))
    definitions = sections["subject_definitions"].split("\n")
    changed = True
    while changed:
        changed = False
        for line in definitions:
            labels = _labels(line)
            if labels.intersection(active_labels) and not labels.issubset(active_labels):
                active_labels.update(labels)
                changed = True

    sections["retention_analysis"] = _segment_retention_analysis(
        sections["retention_analysis"], index, active_labels
    )
    sections["detailed_description"] = (
        parsed["opening"] + "\n\n[Shot 1] " + shot["body"]
    )
    selected_prompt = "\n\n".join(
        f"{name}:\n{sections[name]}" for name in SECTION_ORDER
    )
    return selected_prompt, start_sec, duration_sec
