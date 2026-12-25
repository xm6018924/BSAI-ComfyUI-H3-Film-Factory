#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分镜输入格式契约自检（纯静态，不加载 torch、不渲染）。

为什么需要这个脚本
------------------
分镜脚本一旦解析失败，**不报错** —— 整篇文本落进全局提示词，卡片一张都不建，
用户看到的是"CLIP 卡片/提示词没出现"，和 2026-08 前端那次结构性失效一样难查。
而解析层现在有四套格式并存：

  version 3  [段1]：场景-动作（【演唱中】·人声0:00.1起）   一镜到底对口型MV（v14.596）
  version 2  ===== prompt_01 =====                       卡点舞蹈MV v1.5.3（v14.409）
  version 1  [分镜1] / [Shot 1]                          旧格式
  version 0  无标记                                      纯全局提示词

本脚本把 `web/extender.js` 里那四个函数原样切出来，在 node 里跑断言：
切点位置、段数、每段时长、卡片名、制作表剔除、旧格式逐字回归。

而**三份解析器各自独立**（同一份脚本，主节点认、看板不认的历史事故见备忘）：
  `web/extender.js`（主节点） / `web/js/storyboard_ref.js`（预览看板） /
  `official_prompt.py` + `storyboard_nodes/A_MiniMaxH3StoryboardDuration/node.py`（官方六段层、时长节点）

⚠ 加/改分镜格式前先读 `docs/备忘-分镜格式升级必改两处-两个节点同步-20261216.md`：
只改主节点不改预览看板，看板会把整篇当一个 shot 且不报错。

覆盖范围（2026-12-18 起 102 条断言）：
  1) `web/extender.js`          主节点切点 + 分镜解析（version 3/3b/2/1/0）
  2) `web/js/storyboard_ref.js` 预览看板解析（`[段N]` 13 段真一镜版 / `[分镜N]`）
  3) `official_prompt.py` + `node.py`  官方六段层与时长节点

守的是**内置样例**（改代码时的回归）。手里的真实脚本要确认支持不支持，
用 `tools/check_storyboard_script.py <脚本文件>`（守的是那一份文件，四层各跑一遍）。

用法
----
    python tools\\check_storyboard_formats.py        # 通过 EXIT=0，失败 EXIT=1

退出码：0 = 通过；1 = 有失败项；2 = 找不到 node 或解析层锚点（结构性改动需同步本脚本）。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "extender.js")
VIEWER_JS = os.path.join(ROOT, "web", "js", "storyboard_ref.js")
OFFICIAL_PY = os.path.join(ROOT, "storyboard_nodes", "A_MiniMaxH3StoryboardRefVideo", "official_prompt.py")
DURATION_PY = os.path.join(ROOT, "storyboard_nodes", "A_MiniMaxH3StoryboardDuration", "node.py")

ANCHOR_START = "const H3_AUX_SECTION_KEYS"
ANCHOR_END = "function currentResolutionFromWidgets"

# 看板前端（A_MiniMaxH3StoryboardViewer）的解析层是干净的一段：
# 从 DEFAULT_SEGMENT_MARKER 到 el() 之前，不含 import { app }。
VIEWER_ANCHOR_START = "const DEFAULT_SEGMENT_MARKER"
VIEWER_ANCHOR_END = "function el(tag"

VIEWER_HARNESS = r"""
const {parseStoryboard} = api;
const SEG = __SEG__, V3B = __V3B__, V1 = __V1__, V4 = __V4__;
let fails = 0;
function ok(name, cond, extra) {
  if (cond) { console.log("  PASS " + name); return; }
  fails++;
  console.log("  FAIL " + name + (extra === undefined ? "" : "  -> " + JSON.stringify(extra)));
}

console.log("[看板] [段N] 一镜到底分段");
const board = parseStoryboard(SEG, 0, 124);
const clips = (board && board.clips) || [];
ok("13 段样例切出 3 张卡", clips.length === 3, clips.length ? clips.length : (board && board.error));
ok("标 segmentBlock", clips.every((c) => c.segmentBlock === true));
ok("时长 12/12/5.1", JSON.stringify(clips.map((c) => c.sec)) === JSON.stringify([12, 12, 5.1]),
   clips.map((c) => c.sec));
ok("label 带 [段N] 与场景名", /^\[段1\][ \t]*雪夜赛博街区-起步$/.test(clips[0].label || ""), clips[0].label);
ok("末段不判超限", clips[2].overLimit === false, clips[2].overLimit);
ok("首段带 @图1 资产", (clips[0].assets || []).some((a) => a.kind === "images" && a.number === 1), clips[0].assets);
ok("全局前缀从第一段标记前切出", /整体风格/.test((board && board.globalText) || ""), (board || {}).globalText);
ok("全局卡剔掉三张制作表", ["运镜与接缝总表", "H3 管线参数", "人声分布总表"]
   .every((k) => ((board && board.globalText) || "").indexOf(k) < 0), (board || {}).globalText);
ok("全局卡保留角色/道具档案", ["[角色档案]", "[道具档案]"]
   .every((k) => ((board && board.globalText) || "").indexOf(k) >= 0));

console.log("[看板] [分镜N] 旧格式回归");
const oldBoard = parseStoryboard(V1, 0, 124);
const legacy = (oldBoard && oldBoard.clips) || [];
ok("旧格式仍是 2 张卡", legacy.length === 2, legacy.length ? legacy.length : (oldBoard && oldBoard.error));
ok("[分镜N] 走段族分支 (v2.201: 分镜=段别名)", legacy.every((c) => c.segmentBlock === true && !c.legacy));

console.log("[看板] v2.253 标题式分镜 ### 分镜 N：场景名【12秒】");
const b4 = parseStoryboard(V4, 0, 294);
const c4 = (b4 && b4.clips) || [];
ok("3 张卡", c4.length === 3, c4.length ? c4.length : (b4 && b4.error));
ok("时长 12/12/12", JSON.stringify(c4.map((c) => c.sec)) === JSON.stringify([12, 12, 12]), c4.map((c) => c.sec));
ok("label 走段族口径 [段N] + 场景名", /^\[段1\][ \t]*门口空手打倒双打手$/.test(c4[0].label || ""), c4[0] && c4[0].label);
ok("都不判超限", c4.every((c) => c.overLimit === false), c4.map((c) => c.overLimit));
ok("全局卡是标题前的前缀", /唯一锁定角色/.test((b4 && b4.globalText) || "") && ((b4 || {}).globalText || "").indexOf("### 分镜") < 0, (b4 || {}).globalText);
ok("全局卡不带尾部 ---", !/[ \t]*---[ \t]*$/.test(((b4 || {}).globalText || "").trim()));
ok("首段带 @图1 资产", (c4[0].assets || []).some((a) => a.kind === "images" && a.number === 1), c4[0].assets);

console.log("[看板] 真一镜版 13 段（与主节点同口径）");const b13 = parseStoryboard(V3B, 0, 294);
const clips13 = (b13 && b13.clips) || [];
ok("13 张卡", clips13.length === 13, clips13.length ? clips13.length : (b13 && b13.error));
ok("时长 12×12 + 5.1",
   JSON.stringify(clips13.map((c) => c.sec)) === JSON.stringify([12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 5.1]),
   clips13.map((c) => c.sec));
ok("label 带 [段13] 与场景名", /^\[段13\][ \t]*赛博贺岁工坊中庭-街口玻璃幕墙前$/.test(clips13[12].label || ""), clips13[12] && clips13[12].label);
ok("13 段都不判超限", clips13.every((c) => c.overLimit === false));
ok("资产 @图1/@图6 都识别", (clips13[0].assets || []).some((a) => a.kind === "images" && a.number === 1) &&
   (clips13[0].assets || []).some((a) => a.kind === "images" && a.number === 6), clips13[0] && clips13[0].assets);
ok("全局卡剔掉 行走路线总表/管线参数/人声分布",
   ["行走路线总表", "H3 管线参数", "人声分布总表"].every((k) => ((b13 && b13.globalText) || "").indexOf(k) < 0), (b13 || {}).globalText);
ok("全局卡保留 整体风格/总纲/角色/道具档案",
   ["[整体风格]", "[一镜到底总纲]", "[角色档案]", "[道具档案]"].every((k) => ((b13 && b13.globalText) || "").indexOf(k) >= 0));

console.log(fails === 0 ? "=== VIEWER OK ===" : ("=== VIEWER FAILED " + fails + " 项 ==="));
process.exit(fails === 0 ? 0 : 1);
"""

# ---- 样例（自包含，不依赖用户 OneDrive 脚本） ---------------------------------
SEG_SAMPLE = """[整体风格]：电影级写实。

[一镜到底总纲]：
全片一个连续镜头，全程约 29 秒。

[运镜与接缝总表]：
| 段 | 时间 | 机位 | 段末遮挡物 |
| --- | --- | --- | --- |
| 1 | 0:00-0:12 | 低机位 | 纸箱 |

[H3 管线参数]：
- 13 段 × 294 帧 = 3558 帧
- 段间 Motion Context：context_length 22 帧

[角色档案]：
柳香如@图1，黑色高马尾。

[道具档案]：
环形能量核心@图5，暗灰金属环形体。

[人声分布总表]：
| 段 | 人声 |
| --- | --- |
| 1 | 0:00.1 起 |

[段1]：雪夜赛博街区-起步（【演唱中】·人声0:00.1起）
0-3秒：机位低位起于积水地面。柳香如@图1正走。
3-6秒：继续推进。
6-9秒：继续推进。
9-12秒：金色灯串擦镜。

[段2]：贺岁工业工坊-窗边（【演唱中】·人声0:12.0起）
0-3秒：窗内暖光。
3-6秒：玻璃反光。
6-9秒：手掌贴玻璃。
9-12秒：窗框擦镜。

[段3]：雪夜赛博街区-尾帧（【转场】·人声0:24.8起至0:25.8，尾奏不开口）
0-2秒：回到积水地面。
2-4秒：全景收束。
4-5.1秒：定格。
"""

# ---- 真一镜版（2027 赛博跨年 MV，2026-12-18）：13 段 + [行走路线总表] + 5.1s 尾段 ----
# 与 `H3一镜到底对口型MV分镜_真一镜版_ace_music_flash_00004.txt` 同结构：表名换成
# [行走路线总表]，13 段每段 12 秒、尾段 5.1 秒，总数 149.1 秒 ≈ 歌曲 149.16 秒。
V3B_SAMPLE = """[整体风格]：电影级写实风格，冷蓝工业底光与贺岁暖金补光恒定交织。

[一镜到底总纲]：
全片只有一处连续空间：赛博贺岁工坊中庭。全片只有一条摄影机轨迹。

[行走路线总表]：
| 段 | 时间窗 | 步道位置 |
| --- | --- | --- |
| 1 | 0:00-0:12 | 0-4.8 米 |
| 13 | 2:24-2:29.2 | 57.6-59.6 米 |

[H3 管线参数]：
- 13 段，每段 12 秒窗口，每段 294 帧；段间 Motion Context 重叠 22 帧。

[角色档案]：
柳香如@图1，26岁女性主播，黑色高马尾，白色百褶短裙。
柳香影@图2，28岁女性主播，黑色披肩长卷发，白色高腰九分直筒长裤。

[道具档案]：
环形能量核心@图5，暗灰金属环形体，内嵌冷蓝白脉冲光路。
全息蓝图@图6，青蓝色半透明全息投影图纸，悬浮于空中缓慢旋转。

[人声分布总表]：
| 段 | 时间码 | 人声情况 |
| --- | --- | --- |
| 1 | 0:00-0:12 | 0:00.1-0:01.9 |

[段1]：赛博贺岁工坊中庭-街口玻璃幕墙内侧（【演唱中】·人声0:00.1起）
0-3秒：机位在步道 0 米处，柳香如@图1 在画面左侧。
3-6秒：门厅的红窗花开始进入右侧画幅。
6-9秒：门厅第一根立柱掠过画幅边缘。
9-12秒：全息蓝图@图6 在画面右侧缓慢旋转。

[段2]：赛博贺岁工坊中庭-门厅工作台（【起唱段】·人声0:14.3起）
0-3秒：画面主体转为门厅内部，柳香影@图2 在右侧同步前行。
3-6秒：柳香如@图1 掌心抬到全息蓝图@图6 投影边缘。
6-9秒：工作台从画面左侧完整流过。
9-12秒：画面右前方出现垂挂的暖金灯串。

[段3]：赛博贺岁工坊中庭-灯串长廊（【演唱中】·人声0:24.0起）
0-3秒：灯串长廊的暖金光带从画面上方垂到齐肩高度。
3-6秒：灯串串列从右向左流过。
6-9秒：装配台区域整体进入画面中景。
9-12秒：温室种植槽的轮廓进入画幅边缘。

[段4]：赛博贺岁工坊中庭-温室种植区（【演唱中】·人声0:36.0起）
0-3秒：种植槽沿画面左侧排开，全息花枝泛出青蓝细光。
3-6秒：种植槽第一排从左侧流过。
6-9秒：LAMB-07@图4 停在种植槽尽头。
9-12秒：装配台的支脚与台体进入画幅中景。

[段5]：赛博贺岁工坊中庭-核心装配台（【演唱中】·人声0:48.0起）
0-3秒：装配台立在画面右侧中景，环形能量核心@图5 悬在台体上方。
3-6秒：UNIT-A7@图3 的机身细节由中景缓慢变近。
6-9秒：歌声在 0:55.8 收止处嘴唇缓缓闭合。
9-12秒：环体嵌入 UNIT-A7@图3 胸口凹槽。

[段6]：赛博贺岁工坊中庭-全息代码墙（【演唱中】·人声1:00.0起）
0-3秒：代码墙在画面右侧展开，青蓝字符自下向上滚动。
3-6秒：代码墙从画面右侧流过。
6-9秒：全息蓝图@图6 从墙面脱出悬浮在画面中央偏右。
9-12秒：代码墙左端从画面右侧滑过。

[段7]：赛博贺岁工坊中庭-连桥灯带与拱门（【演唱中】·人声1:12.0起）
0-3秒：连桥的灯带环从画面上方依次向后排列。
3-6秒：灯带环一个接一个从画面上方流过。
6-9秒：拱门在画面中景逐渐放大。
9-12秒：机位继续向前穿过门洞。

[段8]：赛博贺岁工坊中庭-零点广场光柱区（【演唱中】·人声1:24.0起）
0-3秒：光柱区的金色灯柱沿画面右侧排成一列。
3-6秒：灯柱一根接一根从画面右侧流过。
6-9秒：浅雪地面在脚下被踩出连续脚印。
9-12秒：光柱区最后一根灯柱从画面右侧滑过。

[段9]：赛博贺岁工坊中庭-雪原装置区（【演唱中】·人声1:36.0起）
0-3秒：金属栈道被积雪半掩，LAMB-07@图4 踏雪走在画面右侧中景。
3-6秒：栈道格栅从脚下流过。
6-9秒：UNIT-A7@图3 的身影在雪坡上显影。
9-12秒：栈道尽头与侧翼舞台的地面接续。

[段10]：赛博贺岁工坊中庭-侧翼舞台（【演唱中】·人声1:48.0起）
0-3秒：舞台侧翼的金属桁架在画面右侧立起。
3-6秒：桁架从画面右侧流过。
6-9秒：台口最后一根立柱从画面右侧滑过。
9-12秒：主屏的屏体边缘在画面右前方显影。

[段11]：赛博贺岁工坊中庭-主屏前（【演唱中】·人声2:00.0起）
0-3秒：主屏屏体在画面右侧展开。
3-6秒：屏体从画面右侧流过。
6-9秒：画面左前方拱门的轮廓灯重新显影。
9-12秒：屏体边缘的暖金光带完整流过画面右侧。

[段12]：赛博贺岁工坊中庭-拱门前（【断续段】·人声2:12.0起）
0-3秒：拱门立在画面右前方中景。
3-6秒：拱门柱脚从画面右侧流过。
6-9秒：机位继续向前穿过拱门。
9-12秒：街口玻璃幕墙的竖框重新进入画幅。

[段13]：赛博贺岁工坊中庭-街口玻璃幕墙前（【收声段】·人声2:24.8起至2:25.8）
0-2秒：玻璃幕墙重新占满画面右侧。
2-4秒：机位推进速度平缓减到 0.1 米/秒。
4-5.1秒：机位完全停住，画面定格。
"""

V2_SAMPLE = (
    "[卡点总表]\n| a | b |\n\n[全局资产档案] 柳香如@图1\n\n"
    "===== prompt_01 =====\nThis clip is 13.589 seconds\nsummary: x\n"
    "===== prompt_02 =====\n本段时长：14.999 秒\n[Shot 1] y\n"
)

V1_SAMPLE = "[整体风格]：test\n\n[分镜1]：走廊\n0-3秒：a\n3-6秒：b\n\n[分镜2]：门口\n0-6秒：c\n6-9秒：d\n"

V0_SAMPLE = "[整体风格]：只有全局内容，没有分镜。\n"

# ---- v2.253 标题式分镜（2026-12-25）：### 分镜 N：场景名【12秒】 ----
# 用户这套脚本形态：散文全局前缀（唯一锁定角色 + 统一风格）+ 6 个 markdown 三段式标题，
# 每段一个长正文，段内**不写**时间码/区间 —— 单段时长只在标题的【12秒】里。
V4_SAMPLE = """已按 **柳香如@图1** 为唯一锁定角色，其余打手、枪手、道具、场景全部交给 H3 自由发挥。共 **3 个分镜，每镜 12 秒，总时长 36 秒**，保持服装、发型不变。

统一风格：电影级动作片，16:9，夜店霓虹光影，粉紫蓝金混光，手持跟拍 + 快速推拉。

---

### 分镜 1：门口空手打倒双打手【12秒】

柳香如@图1，26岁女性，黑色高马尾，赤手空拳走进夜店会所门口。两个黑衣打手堵门出拳，她侧身闪避，一记掌击、一记肘击，两个打手先后倒地。

### 分镜 2：破门而入迎面群殴【12秒】

柳香如@图1破门而入会所大厅，五光十色，迎面冲来四五个黑衣打手。她赤手空拳迎战，掌击、膝撞、扫踢、过肩摔，桌椅被撞翻。

### 分镜 3：旋转楼梯躲子弹夺枪【12秒】

柳香如@图1在中央旋转楼梯下躲避子弹，曳光子弹打出火花。她蛇形闪避，扣住枪手手腕夺下手枪，冲上半层。
"""

HARNESS = r"""
const {h3SplitSource, parseStoryboard, h3ApplySegmentName} = api;
const SEG = __SEG__, V3B = __V3B__, V2 = __V2__, V1 = __V1__, V0 = __V0__, V4 = __V4__;
let fails = 0;
function ok(name, cond, extra) {
  if (cond) { console.log("  PASS " + name); return; }
  fails++;
  console.log("  FAIL " + name + (extra === undefined ? "" : "  -> " + JSON.stringify(extra)));
}
function durs(segs) { return segs.map((s) => s.duration); }

console.log("[v3] [段N] 一镜到底对口型MV");
const s3 = h3SplitSource(SEG);
ok("version=3", s3.version === 3, s3.version);
ok("cut 落在第一个 [段1]", s3.cut === SEG.indexOf("[段1]"), [s3.cut, SEG.indexOf("[段1]")]);
ok("globalText 是切点前的文本（剔除制作表后更短）", s3.globalText.length > 0 && s3.globalText.length < s3.cut,
   [s3.globalText.length, s3.cut]);
ok("global 剔掉 运镜与接缝总表", s3.globalText.indexOf("运镜与接缝总表") < 0);
ok("global 剔掉 H3 管线参数", s3.globalText.indexOf("H3 管线参数") < 0);
ok("global 剔掉 人声分布总表", s3.globalText.indexOf("人声分布总表") < 0);
ok("global 流住 整体风格/总纲/角色档案/道具档案",
   ["[整体风格]", "[一镜到底总纲]", "[角色档案]", "[道具档案]"].every((k) => s3.globalText.indexOf(k) >= 0),
   s3.globalText);
const g3 = parseStoryboard(s3.storyboardText);
ok("段数=3", g3.length === 3, g3.length);
ok("格式 segment_block", g3.every((s) => s.format === "segment_block"));
ok("时长 12/12/5.1", JSON.stringify(durs(g3)) === JSON.stringify([12, 12, 5.1]), durs(g3));
ok("卡片名去括号", JSON.stringify(g3.map((s) => s.name)) ===
   JSON.stringify(["雪夜赛博街区-起步", "贺岁工业工坊-窗边", "雪夜赛博街区-尾帧"]), g3.map((s) => s.name));
ok("段 prompt 不含段标记", g3.every((s) => !/^[\[【]\s*段\s*\d+/.test(s.prompt)));
ok("段 prompt 保留 @图N", g3[0].prompt.indexOf("@图1") >= 0);
ok("末段 prompt 起点就是场景名", g3[2].prompt.replace(/^[：:]\s*/, "").startsWith("雪夜赛博街区-尾帧"), g3[2].prompt.slice(0, 20));

console.log("[段间...] 规格行不参与分段");
const s3b = h3SplitSource("[H3 管线参数]：\n- 段间 Motion Context 22 帧\n\n[段1]：a\n0-3秒：x\n");
ok("只有一段", parseStoryboard(s3b.storyboardText).length === 1);

console.log("[v3] markdown 标题容忍");
const s3c = h3SplitSource("### [段1]：a\n0-3秒：x\n\n### [段2]：b\n0-3秒：y\n");
ok("### 也能分两段", parseStoryboard(s3c.storyboardText).length === 2);

console.log("[v3b] 真一镜版 13 段 + [行走路线总表] + 5.1 尾段");
const s3d = h3SplitSource(V3B);
ok("version=3", s3d.version === 3, s3d.version);
ok("切在第一段标记", s3d.cut === V3B.indexOf("[段1]：赛博"), [s3d.cut, V3B.indexOf("[段1]：赛博")]);
ok("全局剔掉 行走路线总表", s3d.globalText.indexOf("行走路线总表") < 0, s3d.globalText);
ok("全局剔掉 管线参数 / 人声分布", s3d.globalText.indexOf("H3 管线参数") < 0 && s3d.globalText.indexOf("人声分布总表") < 0);
ok("全局保留 整体风格/总纲/角色档案/道具档案",
   ["[整体风格]", "[一镜到底总纲]", "[角色档案]", "[道具档案]"].every((k) => s3d.globalText.indexOf(k) >= 0));
const g3d = parseStoryboard(s3d.storyboardText);
ok("13 段", g3d.length === 13, g3d.length);
ok("时长 12×12 + 5.1", JSON.stringify(durs(g3d)) === JSON.stringify([12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 5.1]), durs(g3d));
ok("首段卡片名", g3d[0].name === "赛博贺岁工坊中庭-街口玻璃幕墙内侧", g3d[0] && g3d[0].name);
ok("尾段卡片名", g3d[12].name === "赛博贺岁工坊中庭-街口玻璃幕墙前", g3d[12] && g3d[12].name);
ok("卡片名互不重复", new Set(g3d.map((s) => s.name)).size === 13);
ok("段 prompt 保留 @图1/@图6", g3d[0].prompt.indexOf("@图1") >= 0 && g3d[0].prompt.indexOf("@图6") >= 0);
ok("段 prompt 不含制作表", g3d.every((s) => !/总表|管线参数|人声分布/.test(s.prompt)));

console.log("[v3b] 表名简写成 [行走路线] 也要剔");
const s3e = h3SplitSource("[行走路线]：\n| 1 | 0:00-0:12 |\n\n[段1]：a\n0-3秒：x\n");
ok("行走路线 不进全局提示词", s3e.globalText.indexOf("行走路线") < 0, s3e.globalText);
ok("仍然只有 1 段", parseStoryboard(s3e.storyboardText).length === 1);

console.log("[v2] prompt_NN 回归");
const s2 = h3SplitSource(V2);
ok("version=2", s2.version === 2, s2.version);
ok("卡点总表仍被剔除", s2.globalText.indexOf("卡点总表") < 0, s2.globalText);
ok("全局资产档案保留", s2.globalText.indexOf("[全局资产档案]") >= 0, s2.globalText);
ok("时长 13.589/14.999", JSON.stringify(durs(parseStoryboard(s2.storyboardText))) === JSON.stringify([13.589, 14.999]));

console.log("[v1b] [分镜N] 归入段族(version=3, v2.201: 分镜=段别名)");
const s1 = h3SplitSource(V1);
ok("version=3", s1.version === 3, s1.version);
ok("global 逐字", s1.globalText === "[整体风格]：test", s1.globalText);
ok("段数=2", parseStoryboard(s1.storyboardText).length === 2);

console.log("[v1] [Shot N] 旧分支");
const _v1s = "[整体风格]：test\n\n[Shot 1]：a\n0-6秒：x\n\n[Shot 2]：b\n0-6秒：y\n";
const s1b = h3SplitSource(_v1s);
ok("version=1", s1b.version === 1, s1b.version);
ok("切在 [Shot 1]", s1b.cut === _v1s.indexOf("[Shot 1]"), s1b.cut);

console.log("[v0] 无标记");
const s0 = h3SplitSource(V0);
ok("version=0", s0.version === 0, s0.version);
ok("cut=-1", s0.cut === -1, s0.cut);

console.log("[v4] 标题式分镜 ### 分镜 N：场景名【12秒】");
const s4 = h3SplitSource(V4);
ok("version=4", s4.version === 4, s4.version);
ok("cut 落在第一个标题", s4.cut === V4.indexOf("### 分镜 1"), [s4.cut, V4.indexOf("### 分镜 1")]);
ok("global 是标题前的散文前缀", /唯一锁定角色/.test(s4.globalText) && s4.globalText.indexOf("### 分镜") < 0, s4.globalText);
ok("global 保留统一风格", s4.globalText.indexOf("统一风格：电影级动作片") >= 0, s4.globalText);
ok("global 末尾的分隔线 --- 已去掉", !/[ \t]*---[ \t]*$/m.test(s4.globalText), s4.globalText.slice(-12));
const g4 = parseStoryboard(s4.storyboardText);
ok("3 段就是 3 张卡", g4.length === 3, g4.length);
ok("格式 heading_block", g4.every((s) => s.format === "heading_block"), g4.map((s) => s.format));
ok("时长全取标题【12秒】", JSON.stringify(durs(g4)) === JSON.stringify([12, 12, 12]), durs(g4));
ok("时长不等于总纲里的 36 秒", durs(g4).every((d) => d === 12), durs(g4));
ok("卡片名取 : 后面的场景名", JSON.stringify(g4.map((s) => s.name)) ===
   JSON.stringify(["门口空手打倒双打手", "破门而入迎面群殴", "旋转楼梯躲子弹夺枪"]), g4.map((s) => s.name));
ok("卡片名不含【12秒】", g4.every((s) => !/秒/.test(s.name)), g4.map((s) => s.name));
ok("段 prompt 不含标题壳", g4.every((s) => !/分镜\s*\d+/.test(s.prompt) && s.prompt.indexOf("【12秒】") < 0));
ok("段 prompt 从正文起（以角色开头）", g4[0].prompt.startsWith("柳香如@图1"), g4[0].prompt.slice(0, 16));
ok("段 prompt 保留 @图1", g4.every((s) => s.prompt.indexOf("@图1") >= 0));

console.log("[v4] 标题式分镜的边界情况与不误判");
const s4b = h3SplitSource("统一风格：x\n\n### 分镜 1【12秒】\n没有冒号场景名的正文\n\n### 分镜 2【8秒】\n第二段\n");
ok("标题无 : 场景名也能切（3 个标记形态之一）", parseStoryboard(s4b.storyboardText).length === 2);
ok("无场景名时卡片名留空", parseStoryboard(s4b.storyboardText)[0].name === "", parseStoryboard(s4b.storyboardText)[0].name);
ok("标题时长 12/8", JSON.stringify(durs(parseStoryboard(s4b.storyboardText))) === JSON.stringify([12, 8]));
const s4c = h3SplitSource("### 分镜 1：a【12秒】\n正文一点 6-9秒 区间\n");
ok("标题有时长则不看正文区间", JSON.stringify(durs(parseStoryboard(s4c.storyboardText))) === JSON.stringify([12]));
const s4d = h3SplitSource("### 分镜 1：a\n本段时长 9 秒\n正文\n");
ok("标题没时长才回落正文「本段时长」", JSON.stringify(durs(parseStoryboard(s4d.storyboardText))) === JSON.stringify([9]));
const s4e = h3SplitSource("前言里随口提一句 分镜 1 要这样写，但没有标题也不是段首\n正文\n");
ok("正文里随口提「分镜 1」不切段", s4e.version === 0, s4e.version);

console.log("卡片名: 自动名可刷新, 手改名永不覆盖");
// v2.200 契约: 记住 _autoName。名字等于上次自动名(或空) → 按新脚本刷新;
// 与 _autoName 不同 → 视为用户手改, 保持。
const c1 = {name: "我自己起的", _autoName: "雪夜赛博街区-起步"};
ok("不覆盖用户命名", h3ApplySegmentName(c1, {name: "雪夜赛博街区-换新版"}) === false && c1.name === "我自己起的");
const c1b = {name: "雪夜赛博街区-起步", _autoName: "雪夜赛博街区-起步"};
ok("自动名跟脚本刷新", h3ApplySegmentName(c1b, {name: "雪夜赛博街区-换新版"}) === true && c1b.name === "雪夜赛博街区-换新版" && c1b._autoName === "雪夜赛博街区-换新版");
const c2 = {name: ""};
ok("空名填入", h3ApplySegmentName(c2, {name: "雪夜赛博街区-起步"}) === true && c2.name === "雪夜赛博街区-起步" && c2._autoName === "雪夜赛博街区-起步");
const c3 = {name: "老脚本场景名"};
ok("老工作流无 _autoName 时跟新脚本", h3ApplySegmentName(c3, {name: "新脚本场景名"}) === true && c3.name === "新脚本场景名");

console.log("段时长: 段头时间码优先(子弹时间不再把卡片压成 1.5s)");
// 2026-12-21: 一镜到底脚本的段头写成「[段4]：00:36–00:48 舞池卡座（子弹时间 1）」，
// 段内还会写 "0.9–1.5s" / "2.1–2.6s"。旧口径只取"最后一个 A-B 区间"→ 卡片被压成
// 1.5 / 2.6 秒。现口径: 段头时间码 > 显式「本段时长 N 秒」> 最后一个区间。
const gBullet = parseStoryboard(h3SplitSource(
  "[段1]：00:36–00:48 舞池卡座（子弹时间 1）\n0-3s 玻璃还在落…0.9–1.5s 时间降速\n\n" +
  "[段2]：01:48–02:00 回廊栏杆\n3-6s …2.1–2.6s 只在这一拍\n").storyboardText);
ok("段头时间码 00:36–00:48 -> 12s / 01:48–02:00 -> 12s",
   JSON.stringify(durs(gBullet)) === JSON.stringify([12, 12]), durs(gBullet));
const gBullet2 = parseStoryboard(h3SplitSource(
  "[段1]：本段时长 8 秒\n0-3秒 打…3-5.1秒\n").storyboardText);
ok("无时间码时回到「本段时长 N 秒」", JSON.stringify(durs(gBullet2)) === JSON.stringify([8]), durs(gBullet2));
const gBullet3 = parseStoryboard(h3SplitSource(
  "[段1]：无声场景\n0-3秒…3-5.1秒\n").storyboardText);
ok("两者都无时仍取最后一个区间末值", JSON.stringify(durs(gBullet3)) === JSON.stringify([5.1]), durs(gBullet3));

console.log(fails === 0 ? "=== STORYBOARD FORMATS OK ===" : ("=== FAILED " + fails + " 项 ==="));
process.exit(fails === 0 ? 0 : 1);
"""


def find_node():
    exe = shutil.which("node") or shutil.which("node.exe")
    if exe:
        return exe
    for cand in (
        r"C:\Program Files\nodejs\node.exe",
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(ROOT))), "nodejs", "node.exe"),
    ):
        if cand and os.path.isfile(cand):
            return cand
    return None


def check_backend_markers():
    """后端段标记常量 + 一镜到底「脚本自带分段」守卫的源码检查（不 import torch）。"""
    import re as _re
    py = os.path.join(ROOT, "extender.py")
    src = open(py, "r", encoding="utf-8").read()
    fails = 0

    def ok(name, cond, extra=None):
        nonlocal fails
        if cond:
            print("  PASS " + name)
        else:
            fails += 1
            print("  FAIL " + name + ("" if extra is None else "  -> " + repr(extra)))

    print("[后端] extender.py 段标记 / 一镜到底守卫")
    line = _re.search(r"^_H3_STORYBOARD_MARKER_RE = (r'.*')$", src, _re.M)
    line_num = _re.search(r"^_H3_STORYBOARD_MARKER_NUM_RE = (r'.*')$", src, _re.M)
    ok("两个常量化 regex 存在", bool(line) and bool(line_num))
    if line and line_num:
        any_re = _re.compile(eval(line.group(1)))
        num_re = _re.compile(eval(line_num.group(1)))
        for sample, want in (("[段1]", True), ("【段12】", True), ("[分镜3]", True),
                             ("[Shot 2]", True), ("[Segment 4]", True),
                             ("### 分镜 1：门口空手打倒双打手【12秒】", True),
                             ("### 分镜 6：二楼终局激战收尾【12秒】", True),
                             ("分镜 2【8秒】", True)):
            ok(f"命中 {sample}", bool(num_re.search(sample)) is want, sample)
        for sample in ("[段间 Motion Context]", "[段末交接]", "第3段",
                       "前言里随口提一句 分镜 1 要这样写", "分镜 1 要这样写，但没有标题"):
            ok(f"不误判 {sample}", any_re.search(sample) is None, sample)
        # v2.253: 标题式分镜的段号在 group(1)，带括号的老格式在 group(2)
        _mix = "[段1]\n### 分镜 2：b【12秒】\n[Shot 3]"
        ok("段号可从标记里取到",
           [(m.group(1) or m.group(2)) for m in num_re.finditer(_mix)] == ["1", "2", "3"],
           [m.group(0) for m in num_re.finditer(_mix)])
    ok("一镜到底 indent 守卫 _os_fit 存在", "_os_fit" in src and "and not _os_fit" in src)
    ok("守卫含「非均一」判据（默认全 15s 仍均分）", "len(set(_os_durs)) > 1" in src)
    ok("prompt_source 切点走常量化 regex", "_re.search(_H3_STORYBOARD_MARKER_RE" in src)
    ok("扁平化重置走常量化 regex", "re.search(_H3_STORYBOARD_MARKER_NUM_RE, _between)" in src)
    return fails


def _raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def check_python_parsers():
    """官方六段解析层（official_prompt.py）与 Duration 节点（node.py）的 [段N] 转换。

    两个文件都只依赖 re，可以直接 importlib 加载，不需要 torch / ComfyUI 运行时。
    """
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    fails = 0

    def ok(name, cond, extra=None):
        nonlocal fails
        if cond:
            print("  PASS " + name)
        else:
            fails += 1
            print("  FAIL " + name + ("" if extra is None else "  -> " + repr(extra)))

    print("[后端] official_prompt.py 六段转换")
    op = load("h3_official_prompt_check", OFFICIAL_PY)
    conv = op._convert_legacy_storyboard_format(SEG_SAMPLE)
    ok("[段N] 转出 3 个 prompt 段", conv.count("===== prompt_") == 3, conv.count("===== prompt_"))
    ok("转换幂等（已是 prompt_N 不再二次转换）", op._convert_legacy_storyboard_format(conv) == conv)
    segs = op.parse_official_prompt_segments(conv)
    ok("解析回 3 段", len(segs) == 3, len(segs))
    durs = [op.resolve_prompt_segment_duration(s, len(segs), 124, 0.0)[0] for s in segs]
    ok("时长 12/12/5.1", [round(d, 3) for d in durs] == [12.0, 12.0, 5.1], durs)
    first = segs[0].get("converted_prompt", "")
    ok("六段结构齐全", all(k + ":" in first for k in (
        "subject_definitions", "summary", "retention_analysis",
        "detailed_description", "overall_soundscape", "non_diegetic_music")))
    ok("段内不带 [段N] / @图 残留", "[段1]" not in first and "@图" not in first and "@img" not in first)
    ok("末段 Recommended duration 是小数 5.1",
       "[Recommended duration]: 5.1 seconds" in segs[-1].get("converted_prompt", ""))
    ok("legacy [分镜N] 仍转 2 个 prompt 段",
       op._convert_legacy_storyboard_format(V1_SAMPLE).count("===== prompt_") == 2)

    print("[后端] Duration 节点（node.py）")
    nd = load("h3_duration_check", DURATION_PY)
    ok("段数 = 3", int(nd.A_MiniMaxH3SegmentCount().count_segments(SEG_SAMPLE)[0]) == 3)
    node = nd.A_MiniMaxH3StoryboardDuration()
    ok("clip1 = 12s @0", tuple(round(x, 3) for x in node.parse_duration(SEG_SAMPLE, 124, 1)) == (12.0, 0.0))
    ok("clip3 = 5.1s @24", tuple(round(x, 3) for x in node.parse_duration(SEG_SAMPLE, 124, 3)) == (5.1, 24.0))
    conv_dur = nd._convert_legacy_storyboard_format(SEG_SAMPLE)
    ok("Duration 侧也整块剔除管线参数", "H3 管线参数" not in conv_dur.split("[段1]")[0])
    ok("Duration 侧剔除人声分布总表", "人声分布总表" not in conv_dur.split("[段1]")[0])
    ok("Duration 侧保留整体风格/总纲/档案",
       all(k in conv_dur.split("[段1]")[0] for k in ("[整体风格]", "[一镜到底总纲]", "[角色档案]", "[道具档案]")))
    ok("Duration 侧转换幂等", nd._convert_legacy_storyboard_format(conv_dur) == conv_dur)
    ok("legacy [分镜N] 仍是 2 段", int(nd.A_MiniMaxH3SegmentCount().count_segments(V1_SAMPLE)[0]) == 2)

    print("[后端] 真一镜版 13 段（official_prompt.py + node.py）")
    conv_b = op._convert_legacy_storyboard_format(V3B_SAMPLE)
    ok("转出 13 个 prompt 段", conv_b.count("===== prompt_") == 13, conv_b.count("===== prompt_"))
    segs_b = op.parse_official_prompt_segments(conv_b)
    ok("解析回 13 段", len(segs_b) == 13, len(segs_b))
    head_b = conv_b.split("[段1]")[0]
    ok("制作表（行走路线/管线参数/人声分布）不进六段层",
       all(k not in head_b for k in ("行走路线总表", "H3 管线参数", "人声分布总表")), head_b[:200])
    ok("末段 Recommended duration 5.1",
       "[Recommended duration]: 5.1 seconds" in segs_b[-1].get("converted_prompt", ""))
    ok("首段 Recommended duration 12",
       "[Recommended duration]: 12 seconds" in segs_b[0].get("converted_prompt", ""))
    first_b = segs_b[0].get("converted_prompt", "")
    # 每段只带本段用到的角色/道具，并按出现顺序重编成 <Subject N> / <Picture N>
    ok("@图N 全部转成 <Picture N>", "@图" not in first_b and "<Picture 1>" in first_b and "<Picture 2>" in first_b)
    ok("<Subject N> 按角色档案映射", "<Subject 1> is 柳香如" in first_b and "<Subject 2> is 全息蓝图" in first_b)
    ok("官方侧转换幂等", op._convert_legacy_storyboard_format(conv_b) == conv_b)

    ok("Duration 段数 = 13", int(nd.A_MiniMaxH3SegmentCount().count_segments(V3B_SAMPLE)[0]) == 13)
    ok("clip7 = 12s @72", tuple(round(x, 3) for x in node.parse_duration(V3B_SAMPLE, 294, 7)) == (12.0, 72.0))
    ok("clip13 = 5.1s @144", tuple(round(x, 3) for x in node.parse_duration(V3B_SAMPLE, 294, 13)) == (5.1, 144.0))
    ok("clip14 越界报错（13 段就是 13 段）", _raises(lambda: node.parse_duration(V3B_SAMPLE, 294, 14)))
    conv_b_dur = nd._convert_legacy_storyboard_format(V3B_SAMPLE)
    dur_head = conv_b_dur.split("[段1]")[0]
    ok("Duration 侧剔掉行走路线总表", "行走路线总表" not in dur_head, dur_head[:200])

    print("[后端] v2.253 标题式分镜（### 分镜 N：场景名【12秒】）")
    conv4 = op._convert_legacy_storyboard_format(V4_SAMPLE)
    ok("official_prompt 转出 3 个 prompt 段", conv4.count("===== prompt_") == 3, conv4.count("===== prompt_"))
    segs4 = op.parse_official_prompt_segments(conv4)
    ok("解析回 3 段", len(segs4) == 3, len(segs4))
    ok("每段 Recommended duration 都是 12（不是总时长 36）",
       all("[Recommended duration]: 12 seconds" in s.get("converted_prompt", "") for s in segs4),
       [s.get("converted_prompt", "")[:60] for s in segs4])
    first4 = segs4[0].get("converted_prompt", "")
    ok("散文里的「名称@图N」绑成 <Subject 1>", "<Subject 1> is 柳香如" in first4, first4[:200])
    ok("正文 @图1 全部转走（无 @图 / @img 残留）", "@图" not in first4 and "@img" not in first4)
    ok("六段结构齐全", all(k + ":" in first4 for k in (
        "subject_definitions", "summary", "retention_analysis",
        "detailed_description", "overall_soundscape", "non_diegetic_music")))
    ok("标题壳不进 [Shot 1]", "分镜 1" not in first4.split("[Shot 1]")[-1] and "【12秒】" not in first4,
       first4[-160:])
    ok("统一风格写进 summary", "电影级动作片" in first4.split("retention_analysis")[0], first4[:200])
    ok("official_prompt 侧幂等", op._convert_legacy_storyboard_format(conv4) == conv4)

    conv4_dur = nd._convert_legacy_storyboard_format(V4_SAMPLE)
    ok("Duration 侧转出 3 个 prompt 段", conv4_dur.count("===== prompt_") == 3, conv4_dur.count("===== prompt_"))
    ok("Duration 侧 3 段都是 12s",
       [tuple(round(x, 3) for x in node.parse_duration(V4_SAMPLE, 294, i))[0] for i in (1, 2, 3)] == [12.0, 12.0, 12.0])
    ok("Duration 侧累计起点 0/12/24",
       [tuple(round(x, 3) for x in node.parse_duration(V4_SAMPLE, 294, i))[1] for i in (1, 2, 3)] == [0.0, 12.0, 24.0])
    ok("Duration 段数 = 3", int(nd.A_MiniMaxH3SegmentCount().count_segments(V4_SAMPLE)[0]) == 3)
    ok("Duration 侧 clip4 越界报错", _raises(lambda: node.parse_duration(V4_SAMPLE, 294, 4)))
    ok("Duration 侧幂等", nd._convert_legacy_storyboard_format(conv4_dur) == conv4_dur)
    ok("Duration 侧全局不带分隔线 ---", not conv4_dur.split("[Recommended duration]")[1].strip().startswith("---"))
    return fails



def run_viewer_js(node):
    """看板前端 A_MiniMaxH3StoryboardViewer 的解析层。"""
    with open(VIEWER_JS, "r", encoding="utf-8") as fh:
        src = fh.read()
    a = src.find(VIEWER_ANCHOR_START)
    b = src.find(VIEWER_ANCHOR_END)
    if a < 0 or b < 0 or b <= a:
        print("[FAIL] web/js/storyboard_ref.js 找不到看板解析层锚点：")
        print(f"        start={VIEWER_ANCHOR_START!r} end={VIEWER_ANCHOR_END!r}")
        return 1
    body = src[a:b]
    if "parseStoryboard" not in body or "splitSegmentBlocks" not in body:
        print("[FAIL] 看板切出的解析层缺函数（锚点漂移）")
        return 1
    harness = VIEWER_HARNESS
    for key, val in (("__SEG__", SEG_SAMPLE), ("__V3B__", V3B_SAMPLE), ("__V1__", V1_SAMPLE), ("__V4__", V4_SAMPLE)):
        harness = harness.replace(key, json.dumps(val, ensure_ascii=False))
    code = (
        "const api = new Function(\n"
        + json.dumps(body + "\nreturn {parseStoryboard};", ensure_ascii=False)
        + "\n)();\n"
        + harness
    )
    fd, tmp = tempfile.mkstemp(suffix=".mjs", prefix="sb_viewer_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(code)
        res = subprocess.run([node, tmp], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        print((res.stdout or "") + (res.stderr or ""))
        return 0 if res.returncode == 0 else 1
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def main():
    be_fails = check_backend_markers()
    py_fails = check_python_parsers()
    node = find_node()
    if not node:
        print("[SKIP] 找不到 node，前端解析层检查跳过")
        return 1 if (be_fails or py_fails) else 2
    viewer_fails = run_viewer_js(node)
    with open(JS, "r", encoding="utf-8") as fh:
        src = fh.read()
    a = src.find(ANCHOR_START)
    b = src.find(ANCHOR_END)
    if a < 0 or b < 0 or b <= a:
        print("[FAIL] 在 web/extender.js 里找不到解析层锚点，脚本需同步更新：")
        print(f"        start={ANCHOR_START!r} end={ANCHOR_END!r}")
        return 2
    body = src[a:b]
    if "parseStoryboard" not in body or "h3ApplySegmentName" not in body:
        print("[FAIL] 切出的解析层缺函数（锚点漂移）")
        return 2
    harness = HARNESS
    for key, val in (("__SEG__", SEG_SAMPLE), ("__V3B__", V3B_SAMPLE), ("__V2__", V2_SAMPLE),
                     ("__V1__", V1_SAMPLE), ("__V0__", V0_SAMPLE), ("__V4__", V4_SAMPLE)):
        harness = harness.replace(key, json.dumps(val, ensure_ascii=False))
    code = "const api = new Function(\n" + json.dumps(body + "\nreturn {h3SplitSource, parseStoryboard, h3ApplySegmentName};", ensure_ascii=False) + "\n)();\n" + harness
    fd, tmp = tempfile.mkstemp(suffix=".mjs", prefix="sb_fmt_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(code)
        res = subprocess.run([node, tmp], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        out = (res.stdout or "") + (res.stderr or "")
        print(out.rstrip())
        js_ok = res.returncode == 0
        return 0 if (js_ok and not be_fails and not py_fails and not viewer_fails) else 1
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
