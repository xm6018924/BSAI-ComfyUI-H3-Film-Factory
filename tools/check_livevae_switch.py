#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v14.470 自检：BSAI liveVAE-H3 全局开关（前后端 + 权重）接线是否完整。

跑法：
    python tools/check_livevae_switch.py

检查项（任一失败即 exit 1）：
 1. 后端 INPUT_TYPES 里有 livevae_h3_enable，BOOLEAN，default False；
 2. 它位于 optional **最末尾**（不挤占任何既有 widget index）；
 3. extend() 里真的读了它，并且 OFF 分支显式 detach（防"关掉开关还走 LiveVAE"）；
 4. 前端三处登记齐全：TOOLTIPS / QUICK_DEFS / QUICK_CAT；
 5. HyperVAE 2x 拒收护栏在（不许把 2K 档降回 1x）；
 6. 权重可定位（decoder 必需、encoder 可选）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "livevae_h3_enable"
fails: list[str] = []


def ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def bad(msg: str) -> None:
    fails.append(msg)
    print(f"  [FAIL] {msg}")


def read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def main() -> int:
    py_path = os.path.join(HERE, "extender.py")
    js_path = os.path.join(HERE, "web", "extender.js")
    src = read(py_path)
    js = read(js_path)

    print("1) 后端 INPUT_TYPES")
    if f'optional["{KEY}"]' in src:
        ok(f'optional["{KEY}"] 已登记')
    else:
        bad(f'缺少 optional["{KEY}"]')

    # 位置：在 optional 里最后一个 key
    keys = re.findall(r'optional\["([A-Za-z0-9_]+)"\]', src)
    if keys and keys[-1] == KEY:
        ok(f"位于 optional 最末（共 {len(keys)} 项）")
    else:
        bad(f"不在 optional 最末：最后一项是 {keys[-1] if keys else '空'}")

    block = src[src.find(f'optional["{KEY}"]'):]
    block = block[: block.find("\n\n\n") if "\n\n\n" in block else 1200]
    if '"default": False' in block:
        ok("default = False（默认关）")
    else:
        bad("default 不是 False")

    print("2) extend() 接线")
    if 'kwargs.get("livevae_h3_enable", False)' in src:
        ok("extend() 读取该开关")
    else:
        bad("extend() 没读 livevae_h3_enable")
    if re.search(r"_livevae_on[\s\S]{0,600}?\.detach\(vae\)", src):
        ok("OFF 分支显式 detach(vae)")
    else:
        bad("OFF 分支缺少 detach —— 关掉开关仍会走 LiveVAE")

    print("3) 前端登记")
    for label, pattern in (
        ("TOOLTIPS", rf'"{KEY}":\s*"'),
        ("QUICK_DEFS", rf'\{{ key: "{KEY}"'),
        ("QUICK_CAT", rf"\b{KEY}:\s*\""),
    ):
        if re.search(pattern, js):
            ok(f"{label} 已登记")
        else:
            bad(f"{label} 缺少 {KEY}")

    print("4) HyperVAE 2x 护栏")
    if 'hypervae' in src.lower() and '"hypervae" in type(vae).__name__.lower()' in read(
        os.path.join(HERE, "bsai_h3_livevae.py")
    ):
        ok("attach() 拒收 HyperVAE（2x 档不被降成 1x）")
    else:
        bad("缺少 HyperVAE 拒收护栏")

    print("5) 权重定位")
    try:
        pkg = types.ModuleType("bsai_ff_selfcheck")
        pkg.__path__ = [HERE]
        sys.modules["bsai_ff_selfcheck"] = pkg
        spec = importlib.util.spec_from_file_location(
            "bsai_ff_selfcheck.livevae", os.path.join(HERE, "bsai_h3_livevae.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["bsai_ff_selfcheck.livevae"] = mod
        spec.loader.exec_module(mod)
        dec, enc, root = mod._resolve_weights()
        if dec and os.path.isfile(dec) and os.path.getsize(dec) > 1 << 30:
            ok(f"decoder {os.path.getsize(dec) / 2 ** 30:.2f}GB @ {root}")
        else:
            bad(f"decoder 权重不可用（{dec}）")
        if enc and os.path.isfile(enc):
            ok(f"encoder {os.path.getsize(enc) / 2 ** 30:.2f}GB")
        else:
            print("  [WARN] encoder 缺失（仅 recast 需要，decode 不受影响）")
        print(f"  status: {mod.status()}")
    except Exception as exc:  # noqa: BLE001
        bad(f"模块加载失败: {exc}")

    print()
    if fails:
        print(f"=== FAILED ({len(fails)}) ===")
        for f in fails:
            print(" -", f)
        return 1
    print("=== SYNC OK (liveVAE-H3 开关前后端与权重接线完整) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())