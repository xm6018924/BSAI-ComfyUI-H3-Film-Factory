#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v2.208 自检: 电影工厂口径不依赖启动脚本 / 环境变量。

检查四件事:
  A. plugin_env_defaults.json 存在、能解析、关键口径值正确;
  B. extender.py 在模块 import 时就装口径表, 且早于第一处 BSAI env 读取;
  C. 代码里确实没有把口径写死在启动脚本里的残留(可选: 扫启动脚本目录);
  D. 口径表里不允许出现会破坏定稿的旧值(如 LOW_EXTRA=2 / AMP=lms)。

用法:
  python tools/check_plugin_env_defaults.py [启动脚本目录 ...]
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, "extender.py")
CFG = os.path.join(ROOT, "plugin_env_defaults.json")

# 定稿口径: 键 -> 期望值(字符串比较, 大小写敏感)
EXPECT = {
    "BSAI_H3_6P2_LOW_EXTRA": "0",
    # v2.212: 预设① 完全对齐 084 V3 工作流 —— 二采 euler(#610/#506)、放大器 3D fp32(#606)
    "BSAI_H3_6P2_LOW_SAMPLER": "euler",
    "BSAI_H3_6P2_AMP": "3d",
    "BSAI_H3_6P2_DELATTICE": "0",
    "BSAI_H3_6P2_WHOLEFRAME": "1",
    "BSAI_H3_6P2_TST": "0",
    "BSAI_H3_6P2_CLEAN_UPSCALE": "1",
    "BSAI_H3_LONGVIDEO_UPSCALER": "h3_upscaler_lms_v0.1_fp32.safetensors",
    "BSAI_H3_REFINE_WHOLEFRAME": "1",
    "BSAI_H3_REFINE_KF_MAX": "1",
    "BSAI_H3_REFINE_KF_HIRES": "1",
    "BSAI_H3_FIRSTPASS_RESERVE": "4.0",
    "BSAI_H3_REF_MAX_EDGE": "896",
    # v2.239: 一镜到底段间交接整体落在被裁掉的 trim 区内(新默认口径),
    # 交权带 12 行; legacy 才是 v2.236「成片开头解冻」的旧结构。
    "BSAI_H3_ONESHOT_SEAM_MODE": "trim",
    "BSAI_H3_ONESHOT_THAW_ROWS": "12",
    # v2.236 起代码已忽略的两项(保留只为老工作流不报错)
    "BSAI_H3_HEAD_LOCK_EXTRA": "2",
    "BSAI_H3_REFINE_HEAD_LOCK_EXTRA": "2",
}

# 明令禁止出现在口径表里的旧值
FORBID = {
    "BSAI_H3_6P2_LOW_EXTRA": {"2", "4", "8"},
    "BSAI_H3_6P2_AMP": {"lms"},
    "BSAI_H3_6P2_DELATTICE": {"1.0", "1"},
}

fails = []
ok = 0


def check(name, cond, detail=""):
    global ok
    if cond:
        ok += 1
        print(f"[PASS] {name}")
    else:
        fails.append(name)
        print(f"[FAIL] {name}" + (f"  <- {detail}" if detail else ""))


def main(argv):
    # ── A. 口径表 ───────────────────────────────────────────────
    check("A1 plugin_env_defaults.json 存在", os.path.isfile(CFG), CFG)
    defaults = {}
    if os.path.isfile(CFG):
        try:
            with io.open(CFG, encoding="utf-8") as f:
                cfg = json.load(f)
            defaults = cfg.get("defaults") or {}
            check("A2 口径表可解析且有 defaults 字典", isinstance(defaults, dict) and bool(defaults))
        except Exception as e:
            check("A2 口径表可解析且有 defaults 字典", False, f"{type(e).__name__}: {e}")
    for k, v in EXPECT.items():
        got = str(defaults.get(k, "<缺失>"))
        check(f"A3 {k} = {v}", got == v, f"实际 {got}")
    for k, bad in FORBID.items():
        got = str(defaults.get(k, ""))
        check(f"A4 {k} 不是旧值 {sorted(bad)}", got not in bad, f"实际 {got}")

    # ── B. 装载时机 ────────────────────────────────────────────
    src = ""
    if os.path.isfile(EXT):
        src = io.open(EXT, encoding="utf-8").read()
    check("B1 extender.py 定义 _ff_install_env_defaults", "def _ff_install_env_defaults(" in src)
    call = src.find("\n_ff_install_env_defaults()")
    first_env = src.find('os.environ.get("BSAI')
    first_env = first_env if first_env >= 0 else len(src)
    check("B2 模块 import 时立即调用(不靠节点执行)", call >= 0, "未找到模块级调用")
    check("B3 装载早于第一处 BSAI env 读取", 0 <= call < first_env, f"call={call} env={first_env}")
    check("B4 口径读取不到时只告警不抛错",
          "插件口径表读取失败" in src and "退回代码默认值" in src)

    # ── D. 功能验证: 把真实函数体抽出来在干净 env 里跑一遍 ──────────
    # 只做静态断言不够 —— 必须真跑一次装载函数, 证明"零外部 env"时写进去的
    # 就是定稿口径, 而"有外部 env"时外部值不被覆盖。
    if src:
        import ast
        import types

        def _extract(ns):
            tree = ast.parse(src)
            node = next((n for n in tree.body
                         if isinstance(n, ast.FunctionDef)
                         and n.name == "_ff_install_env_defaults"), None)
            if node is None:
                return False
            seg = ast.get_source_segment(src, node)
            exec(compile(seg, "<extracted>", "exec"), ns)
            return True

        class _FakeOS(types.SimpleNamespace):
            pass

        env_clean = _FakeOS(environ={}, path=os.path)
        ns1 = {"os": env_clean, "json": json, "print": lambda *a, **k: None,
               "_FF_ENV_DEFAULTS_PATH": CFG,
               "_FF_ENV_DEFAULTS_APPLIED": {}, "_FF_ENV_DEFAULTS_KEPT": []}
        if _extract(ns1):
            ns1["_ff_install_env_defaults"]()
            e1 = env_clean.environ
            bad = {k: e1.get(k) for k, v in EXPECT.items() if e1.get(k) != v}
            check("D1 零外部 env 时装载出定稿口径", not bad, str(bad))
            check("D2 零外部 env 时不产生 kept", list(ns1["_FF_ENV_DEFAULTS_KEPT"]) == [])
            check("D3 装载项数 = 表内键数",
                  len(ns1["_FF_ENV_DEFAULTS_APPLIED"]) == len(defaults),
                  f'{len(ns1["_FF_ENV_DEFAULTS_APPLIED"])} vs {len(defaults)}')

            env_dirty = _FakeOS(environ={"BSAI_H3_6P2_LOW_EXTRA": "2"}, path=os.path)
            ns2 = {"os": env_dirty, "json": json, "print": lambda *a, **k: None,
                   "_FF_ENV_DEFAULTS_PATH": CFG,
                   "_FF_ENV_DEFAULTS_APPLIED": {}, "_FF_ENV_DEFAULTS_KEPT": []}
            _extract(ns2)
            ns2["_ff_install_env_defaults"]()
            check("D4 外部 env 不被覆盖(仍是外层值)",
                  env_dirty.environ.get("BSAI_H3_6P2_LOW_EXTRA") == "2",
                  str(env_dirty.environ.get("BSAI_H3_6P2_LOW_EXTRA")))
            check("D5 外部覆盖被记录到 kept",
                  any(s.startswith("BSAI_H3_6P2_LOW_EXTRA=")
                      for s in ns2["_FF_ENV_DEFAULTS_KEPT"]),
                  str(ns2["_FF_ENV_DEFAULTS_KEPT"])[:120])
        else:
            check("D0 可抽取装载函数做功能验证", False, "AST 未找到函数定义")

        # D6: 缺表时只告警不抛错
        env_missing = _FakeOS(environ={}, path=os.path)
        ns3 = {"os": env_missing, "json": json, "print": lambda *a, **k: None,
               "_FF_ENV_DEFAULTS_PATH": os.path.join(HERE, "__no_such_file__.json"),
               "_FF_ENV_DEFAULTS_APPLIED": {}, "_FF_ENV_DEFAULTS_KEPT": []}
        try:
            _extract(ns3)
            ns3["_ff_install_env_defaults"]()
            check("D6 口径表缺失时静默降级不抛错", True)
        except Exception as e:
            check("D6 口径表缺失时静默降级不抛错", False, f"{type(e).__name__}: {e}")

    # ── C. 启动脚本不再注入工厂 env ─────────────────────────────
    # 默认扫两处: 主程序根的三个端口启动器 + 调试启动脚本目录。
    dirs = argv[1:] or [os.path.dirname(os.path.dirname(os.path.dirname(ROOT))),
                        r"C:\BSAI\_probe_lv5"]
    scanned = 0
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.lower().endswith((".ps1", ".bat", ".cmd")):
                continue
            p = os.path.join(d, name)
            try:
                raw = open(p, "rb").read()
            except Exception:
                continue
            scanned += 1
            txt = raw.decode("utf-8", "ignore")
            # 只管渲染口径命名空间(BSAI_H3_* / BSAI_FF_* / BSAI_REF_*)；
            # 其它 BSAI_ 前缀是插件自己的开关(如链接修复工具的 BSAI_LINKS_DRYRUN)，不归本自检管。
            hits = re.findall(r"\$env:(BSAI_(?:H3|FF|REF)_[A-Za-z0-9_]+)\s*=", txt)
            hits += re.findall(r"\bsetx?\s+(BSAI_(?:H3|FF|REF)_[A-Za-z0-9_]+)=", txt, re.I)
            if hits:
                check(f"C 启动脚本无工厂 env: {name}", False, ", ".join(sorted(set(hits))[:6]))
            if name.lower().endswith((".bat", ".cmd")) and any(b > 127 for b in raw):
                # 历史教训: 启动器 .bat 里夹非 ASCII 注释会被 cmd 解析成半条命令而报错。
                # 只对 ComfyUI 启动器严格(其它服务脚本不归本自检管)。
                if "ComfyUI\\main.py" in txt or "ComfyUI/main.py" in txt:
                    check(f"C2 启动器纯 ASCII(避免 cmd 解析错乱): {name}", False,
                          f"{sum(1 for b in raw if b > 127)} 个非 ASCII 字节")
    if scanned:
        check(f"C1 已扫 {scanned} 个启动脚本, 无一处注入工厂口径 env",
              not any(f.startswith("C 启动脚本无工厂 env") for f in fails))
    else:
        print("[SKIP] C1 未找到启动脚本目录, 跳过(传目录作为参数可复查)")

    print()
    if not fails:
        print("全部通过：口径表 + 装载时机 + 启动脚本零注入")
        return 0
    print(f"失败 {len(fails)} 项: {fails}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
