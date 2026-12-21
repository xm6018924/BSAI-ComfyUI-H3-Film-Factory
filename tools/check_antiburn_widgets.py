#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Anti-Burn（长链续接）参数自检 —— v2.216 起随每次改动必跑。

为什么需要这个自检
------------------
v2.204 把 antiburn 四参数插进了 required 的 refine_lipsync_mode 之后，本节点
所有 widget 位置从第 35 位起整体后移 4 格。前端 H3LegacyCompat 与历史工作流
都是**按位置**还原 widgets_values 的，于是实机出现：

    · antiburn_strength 收到 true（点开快捷条又显示 ON）
    · antiburn_from_clip 收到 "Balanced (quality+speed)" 这类字符串
    · antiburn_lora 收到 false（参数区那一行显示 "false"）
    · upscale_per_clip/final/mode/engine 各格被吃掉一格的值

本脚本把三条纪律固化下来，防止再犯：

  1) 后端 widget 顺序：0..69 必须与历史布局逐位一致（upscale_per_clip === 34），
     新增参数只能往**末尾**追加；
  2) antiburn 四参数必须是 widget 序列的最后四项（timeline 是前端 dom，不算）；
  3) antiburn_lora 必须是扫盘枚举（列表型），且默认项在列表里、位于首位。

另外静态检查前端那几处配套改动（numeric / dynamicCycle / keepRow / ABMID 迁移 /
按名写值 / sanitizeAntiburnWidgets），漏任何一处都会退化成 v2.204 的症状。

用法
----
    python tools\\check_antiburn_widgets.py
退出码: 0 = 通过; 1 = 有 FAIL。
"""
import os
import re
import sys
import types
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.abspath(os.path.join(HERE, ".."))
COMFY = os.path.abspath(os.path.join(PLUGIN, "..", ".."))
JS = os.path.join(PLUGIN, "web", "extender.js")
EXT = os.path.join(PLUGIN, "extender.py")
LORA_DIR = os.path.join(COMFY, "models", "loras")

WIDGET_PRIMS = ("INT", "FLOAT", "STRING", "BOOLEAN")
AB_ORDER = ["antiburn_enable", "antiburn_strength", "antiburn_from_clip", "antiburn_lora"]
DEFAULT_LORA = "H3/H3特效/H3长链续接lora/h3_antiburn_universal_v1.safetensors"

fails = []


def fail(msg):
    fails.append(msg)
    print("[FAIL] " + msg)


def ok(msg):
    print("[ OK ] " + msg)


def load_node_class():
    os.chdir(COMFY)
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)

    fake_server = types.ModuleType("server")

    class _Routes:
        def get(self, *a, **k):
            def deco(fn):
                return fn
            return deco
        post = put = delete = get

    class _DummyPS:
        routes = _Routes()

        def send_sync(self, *a, **k):
            pass

        def send(self, *a, **k):
            pass

    class PromptServer:
        instance = _DummyPS()

    fake_server.PromptServer = PromptServer
    sys.modules["server"] = fake_server

    PKG = "bsai_h3_ff_antiburn_probe"
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [PLUGIN]
    sys.modules[PKG] = pkg
    spec = importlib.util.spec_from_file_location(PKG + ".extender", EXT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and hasattr(obj, "INPUT_TYPES"):
            try:
                it = obj.INPUT_TYPES()
            except Exception:
                continue
            if isinstance(it, dict) and "required" in it and any("clips_json" in k for k in it["required"]):
                return obj
    raise RuntimeError("找不到 BSAIH3FilmFactory 节点类")


def widget_order(it):
    """后端真正的 widget 序列：required 全部 + optional 里非 forceInput 的。"""
    out = []
    for section in ("required", "optional"):
        for k, spec in (it.get(section) or {}).items():
            if not isinstance(spec, (list, tuple)) or not spec:
                continue
            head = spec[0]
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if opts.get("forceInput"):
                continue
            if isinstance(head, str) and head in WIDGET_PRIMS:
                out.append(k)
            elif isinstance(head, list) and head and all(isinstance(x, str) for x in head):
                out.append(k)
    return out


def main():
    node_cls = load_node_class()
    it = node_cls.INPUT_TYPES()
    order = widget_order(it)

    # 1) 历史位置锚点
    for name, idx in (("refine_lipsync_mode", 33), ("upscale_per_clip", 34),
                      ("upscale_final", 35), ("upscale_mode", 36), ("upscale_engine", 37)):
        got = order.index(name) if name in order else -1
        if got != idx:
            fail("widget 位置错位: %s 应在 %d, 实际 %d（新增参数必须追加到末尾）" % (name, idx, got))
        else:
            ok("历史位置 %s = %d" % (name, idx))

    # 2) antiburn 必须是最后四项
    tail = order[-4:]
    if tail != AB_ORDER:
        fail("antiburn 四参数必须是 widget 序列的最后四项, 实际尾部 = %s" % (tail,))
    else:
        ok("antiburn 四参数位于末尾 (index %d..%d / 共 %d)" % (len(order) - 4, len(order) - 1, len(order)))

    # 3) antiburn_lora 必须是扫盘枚举
    spec = (it.get("optional") or {}).get("antiburn_lora") or (it.get("required") or {}).get("antiburn_lora")
    choices = spec[0] if spec else None
    if not isinstance(choices, list) or not choices:
        fail("antiburn_lora 不是列表型枚举（改回 STRING 就选不到别的 LoRA 了）")
    else:
        if choices[0] != DEFAULT_LORA:
            fail("antiburn_lora 空串/缺文件时必须保底默认项在首位, 实际首位 = %r" % (choices[0],))
        elif DEFAULT_LORA not in choices:
            fail("antiburn_lora 默认路径不在枚举列表里 → 老工作流校验报 Value not in list")
        else:
            ok("antiburn_lora 枚举 %d 项, 默认项在首位" % len(choices))
        if len(choices) < 2:
            print("[WARN] 只扫到 1 项 —— 确认 models/loras/H3 下确实有 LoRA 文件")

    # 4) 前端配套改动（静态检查）
    js = open(JS, "r", encoding="utf-8", errors="replace").read()
    checks = [
        (r'key:\s*"antiburn_strength"[^}]*numeric:\s*true', "QUICK_DEFS antiburn_strength 缺 numeric:true"),
        (r'key:\s*"antiburn_from_clip"[^}]*numeric:\s*true', "QUICK_DEFS antiburn_from_clip 缺 numeric:true"),
        (r'key:\s*"antiburn_lora"[^}]*dynamicCycle:\s*true', "QUICK_DEFS antiburn_lora 缺 dynamicCycle:true"),
        (r'QUICK_DEFS\.filter\(\(d\)\s*=>\s*!d\.keepRow\)', "HIDDEN_ROW_KEYS 没排除 keepRow（参数区会看不到那几行）"),
        (r'return "ABMID"', "H3LegacyCompat.detect 缺 ABMID 分支（v2.204 老工作流会整体错位）"),
        (r'const byName = \(n\) => node\.widgets\.find', "applyToNode 未改为按键名写值"),
        (r'function sanitizeAntiburnWidgets', "缺 sanitizeAntiburnWidgets 定义"),
        (r'sanitizeAntiburnWidgets\(this\)', "onConfigure 没调用 sanitizeAntiburnWidgets"),
        (r'function _h3qkMakeNumberBox', "缺 _h3qkMakeNumberBox（数值按钮还是布尔翻转）"),
        (r'_h3qkMakeNumberBox\(w, C, btn, commit, def\.key\)', "数值按钮没接到 _h3qkMakeNumberBox"),
        (r'inp\.type = "text"', "数值输入框又退回 type=number（min 偏差坑会复现）"),
        (r'numeric commit 被控件改写', "缺提交后读回复核（控件偷偷改写值就查不出来）"),
        (r'step > 0 && step < 1', "又用 step 量化整数了（INT 的 step=10 会把 12 变成 10）"),
        (r'function _h3qkApplyAbGate', "缺 AntiBurn 总开关门控（OFF 时三项应置灰）"),
        (r'btn\.disabled = !on', "门控没真正 disable 按钮"),
        (r'!_abMasterOn\(\)', "从属按钮点击时没检查总开关"),
    ]
    for pat, msg in checks:
        if re.search(pat, js):
            ok("前端: " + msg.split("（")[0].replace("缺", "").replace("没", "").strip() or pat)
        else:
            fail("前端: " + msg)

    # 5) 默认 LoRA 文件是否真的在盘上（只提示，不算失败）
    p = os.path.join(LORA_DIR, DEFAULT_LORA.replace("/", os.sep))
    if os.path.isfile(p):
        ok("默认 LoRA 文件存在: %s" % DEFAULT_LORA)
    else:
        print("[WARN] 默认 LoRA 文件不在盘上: %s（挂载时会打印失败警告并回退原 model）" % p)

    print("")
    if fails:
        print("=== ANTIBURN CHECK FAILED (%d 项) ===" % len(fails))
        return 1
    print("=== ANTIBURN CHECK OK ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
