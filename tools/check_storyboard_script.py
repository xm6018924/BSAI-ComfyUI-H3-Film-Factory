#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拿一份真实分镜脚本文件，把四层解析器全跑一遍（纯静态，不加载 torch、不渲染）。

为什么需要这个脚本
------------------
新版本分镜脚本（比如 2027 赛博跨年 真一镜版）到手时，"卡片自动分配支持不支持"
没法靠肉眼判断：解析失败不会报错，整篇会安静地落进全局提示词，卡片一张都不建。
`check_storyboard_formats.py` 守的是**内置样例**（改代码时的回归）；
本脚本守的是**手头这份文件**（用脚本时的确认），四层口径一次对齐：

  1) web/extender.js             主节点：切点 / 段数 / 卡片名 / 时长
  2) web/js/storyboard_ref.js    预览看板：段数 / 时长 / 超限判定 / 全局卡
  3) official_prompt.py          官方六段层：===== prompt_N ===== 段数 / Recommended duration
  4) .../StoryboardDuration/node.py  Duration + SegmentCount 节点：逐段时长 / 起点

用法
----
    python tools\\check_storyboard_script.py "C:\\path\\H3一镜到底对口型MV分镜_xxx.txt"
    python tools\\check_storyboard_script.py xxx.txt --frames 294   # 指定对齐基准帧数

退出码：0 = 四层口径一致；1 = 有对不上的地方（会逐条列出）。
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "extender.js")
VIEWER_JS = os.path.join(ROOT, "web", "js", "storyboard_ref.js")
OFFICIAL_PY = os.path.join(ROOT, "storyboard_nodes", "A_MiniMaxH3StoryboardRefVideo", "official_prompt.py")
DURATION_PY = os.path.join(ROOT, "storyboard_nodes", "A_MiniMaxH3StoryboardDuration", "node.py")

MAIN_ANCHOR = ("const H3_AUX_SECTION_KEYS", "function currentResolutionFromWidgets")
VIEWER_ANCHOR = ("const DEFAULT_SEGMENT_MARKER", "function el(tag")

MAIN_HARNESS = r"""
const {h3SplitSource, parseStoryboard} = api;
const SRC = __SRC__;
const s = h3SplitSource(SRC);
const segs = (s.storyboardText || "").trim() ? parseStoryboard(s.storyboardText) : [];
console.log(JSON.stringify({
  version: s.version,
  cut: s.cut,
  globalLen: (s.globalText || "").length,
  globalHead: (s.globalText || "").slice(0, 60),
  segments: segs.map((x) => ({ num: x.num, name: x.name || "", duration: x.duration, len: x.prompt.length })),
}));
"""

VIEWER_HARNESS = r"""
const {parseStoryboard} = api;
const SRC = __SRC__;
const b = parseStoryboard(SRC, 0, 174);
const clips = (b && b.clips) || [];
console.log(JSON.stringify({
  error: (b && b.error) || "",
  globalLen: ((b && b.globalText) || "").length,
  clips: clips.map((c) => ({ label: c.label, sec: c.sec, over: c.overLimit === true })),
}));
"""


def run_js(path, anchor, ret, src_text, harness):
    src = open(path, "r", encoding="utf-8").read()
    a, b = src.find(anchor[0]), src.find(anchor[1])
    if a < 0 or b <= a:
        raise SystemExit("[FAIL] %s 找不到解析层锚点 %r，解析层结构变了要同步本脚本" % (os.path.basename(path), anchor))
    body = src[a:b]
    for fn in ret:
        if fn not in body:
            raise SystemExit("[FAIL] %s 切出的解析层缺 %s（锚点漂移）" % (os.path.basename(path), fn))
    code = (
        "const api = new Function(\n"
        + json.dumps(body + "\nreturn {" + ", ".join(ret) + "};", ensure_ascii=False)
        + "\n)();\n"
        + harness.replace("__SRC__", json.dumps(src_text, ensure_ascii=False))
    )
    fd, tmp = tempfile.mkstemp(suffix=".mjs", prefix="sb_script_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(code)
        res = subprocess.run(["node", tmp], capture_output=True, text=True, encoding="utf-8", errors="replace")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    out = (res.stdout or "").strip().splitlines()
    if res.returncode != 0 or not out:
        raise SystemExit("[FAIL] node 执行失败：\n" + (res.stdout or "") + (res.stderr or ""))
    return json.loads(out[-1])


def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frames_for(seconds):
    n = max(1, int(round(float(seconds) * 24)))
    while n % 17 != 5:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description="四层分镜解析器跑一份脚本文件")
    ap.add_argument("script", help="分镜脚本 .txt / .md 路径")
    ap.add_argument("--frames", type=int, default=294, help="时长解析基准帧数（默认 294 = 12s）")
    args = ap.parse_args()

    path = os.path.abspath(args.script)
    text = open(path, "r", encoding="utf-8-sig").read()
    print("[文件] %s  (%d 字)\n" % (path, len(text)))

    problems = []

    # 1) 主节点
    main_info = run_js(JS, MAIN_ANCHOR, ["h3SplitSource", "parseStoryboard"], text, MAIN_HARNESS)
    segs = main_info["segments"]
    print("[主节点 extender.js] version=%s  切点=%s  全局=%d 字  段数=%d"
          % (main_info["version"], main_info["cut"], main_info["globalLen"], len(segs)))
    for i, s in enumerate(segs):
        print("   #%-2d %-28s %6.2fs  prompt %d 字" % (i + 1, s["name"] or "(无卡片名)", s["duration"], s["len"]))
    if main_info["version"] == 0:
        problems.append("主节点：没有识别到任何段标记（version=0），整篇会当全局提示词、卡片只有一张")
    if any(not s["name"] for s in segs):
        problems.append("主节点：有 %d 张卡没拿到自动卡片名" % sum(1 for s in segs if not s["name"]))
    if len(set(s["name"] for s in segs)) != len(segs):
        problems.append("主节点：卡片名有重复，卡片列表里会分不清")
    if any(s["duration"] > 15 for s in segs):
        problems.append("主节点：有段时长 > 15s（会把总时长读成单段时长）")

    # 2) 看板
    viewer = run_js(VIEWER_JS, VIEWER_ANCHOR, ["parseStoryboard"], text, VIEWER_HARNESS)
    clips = viewer["clips"]
    print("\n[看板 storyboard_ref.js] 卡片=%d  全局=%d 字%s"
          % (len(clips), viewer["globalLen"], ("  错误：" + viewer["error"]) if viewer["error"] else ""))
    for i, c in enumerate(clips):
        print("   #%-2d %-34s %6.2fs%s" % (i + 1, c["label"], c["sec"], "  [超限]" if c["over"] else ""))
    if len(clips) != len(segs):
        problems.append("看板与主节点段数不一致：%d vs %d（看板会把整篇当一个 shot）" % (len(clips), len(segs)))
    if any(c["over"] for c in clips):
        problems.append("看板：有卡片被判超限（>15s）")
    if abs(viewer["globalLen"] - main_info["globalLen"]) > 40:
        problems.append("看板与主节点全局提示词长度差太多：%d vs %d（制作表剔除口径不同）"
                        % (viewer["globalLen"], main_info["globalLen"]))

    # 3) 官方六段层
    op = load_py("h3_official_script_probe", OFFICIAL_PY)
    conv = op._convert_legacy_storyboard_format(text)
    osegs = op.parse_official_prompt_segments(conv)
    durs = [round(op.resolve_prompt_segment_duration(s, len(osegs), args.frames, 0.0)[0], 3) for s in osegs]
    print("\n[官方六段层 official_prompt.py] prompt 段=%d  时长=%s"
          % (len(osegs), ", ".join("%g" % d for d in durs[:6]) + (" ..." if len(durs) > 6 else "")))
    six = ("subject_definitions:", "summary:", "retention_analysis:",
           "detailed_description:", "overall_soundscape:", "non_diegetic_music:")
    bad_six = [i + 1 for i, s in enumerate(osegs) if not all(k in (s.get("converted_prompt") or "") for k in six)]
    leftover = [i + 1 for i, s in enumerate(osegs) if "@图" in (s.get("converted_prompt") or "")]
    if len(osegs) != len(segs):
        problems.append("官方六段层段数与主节点不一致：%d vs %d" % (len(osegs), len(segs)))
    if bad_six:
        problems.append("官方六段层第 %s 段缺六段结构" % bad_six[:5])
    if leftover:
        problems.append("官方六段层第 %s 段还有 @图N 没转成 <Picture N>" % leftover[:5])
    if len(durs) == len(segs):
        off = [(i + 1, d, s["duration"]) for i, (d, s) in enumerate(zip(durs, segs)) if abs(d - float(s["duration"])) > 0.001]
        if off:
            problems.append("时长不一致（官方层 vs 主节点）：%s" % off[:5])
    if op._convert_legacy_storyboard_format(conv) != conv:
        problems.append("官方六段层转换不幂等（全局前缀会被二次拼接）")

    # 4) Duration / SegmentCount 节点
    nd = load_py("h3_duration_script_probe", DURATION_PY)
    count = int(nd.A_MiniMaxH3SegmentCount().count_segments(text)[0])
    node = nd.A_MiniMaxH3StoryboardDuration()
    rows = []
    for i in range(1, count + 1):
        d, start = node.parse_duration(text, args.frames, i)
        rows.append((i, round(d, 3), round(start, 3), frames_for(d)))
    print("\n[Duration 节点 node.py] 段数=%d" % count)
    for i, d, start, fr in rows:
        print("   clip%-2d %6.2fs @%-7.2f → %d 帧" % (i, d, start, fr))
    if count != len(segs):
        problems.append("Duration 节点段数与主节点不一致：%d vs %d" % (count, len(segs)))

    print("\n" + ("=" * 62))
    if problems:
        print("=== 有 %d 处对不上 ===" % len(problems))
        for p in problems:
            print("  ✗ " + p)
        return 1
    total = sum(float(s["duration"]) for s in segs)
    print("=== 四层一致，卡片自动分配可用 ===")
    print("    段数 %d，合计 %.2f 秒（%d 帧），卡片名全部到位"
          % (len(segs), total, sum(frames_for(s["duration"]) for s in segs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
