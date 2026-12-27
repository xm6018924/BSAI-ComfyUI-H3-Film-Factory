#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v2.216 自检: Tela 运行时每日自动更新机制的契约。

不联网、不下载、不碰真实 tela_runtime，只用临时目录验证:
  A. tela_native/updater.py 可导入，默认配置字段齐全且周期=24h;
  B. 版本比较、CUDA 变体与资产命名规则正确;
  C. 【关键】.staging / .quarantine 里的半成品或坏包不会被
     runtime.candidate_executables() 选中（否则会自动跑挂的版本）;
  D. 配置/状态/日志都落在 tela_runtime 下，不是 C 盘模型目录、不是环境变量;
  E. server.py 已注册三个端点，__init__.py 已挂 start_daemon;
  F. 插件内不出现"建计划任务/改启动器"的痕迹。

用法:
  python tools/check_tela_autoupdate.py
退出码 0 = 全部通过。
"""
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

FAILS = []
NOTES = []


def check(label, ok, detail=""):
    if ok:
        print(f"  [OK]   {label}")
    else:
        print(f"  [FAIL] {label}  {detail}")
        FAILS.append(f"{label}: {detail}")


def main():
    print("=" * 66)
    print("Tela 自动更新机制自检 (v2.216)")
    print("=" * 66)

    # ---------------- A. 导入与默认配置 ----------------
    print("\nA. 模块与默认配置")
    try:
        from tela_native import updater, runtime
    except Exception as error:
        print(f"  [FAIL] 导入失败: {error}")
        return 1

    cfg = updater.DEFAULT_CONFIG
    for key in ("enabled", "interval_hours", "auto_install", "keep_versions",
                "channel", "startup_delay_seconds", "defer_when_busy_seconds", "mirrors"):
        check(f"默认配置含 {key}", key in cfg, "keys=" + ",".join(sorted(cfg)))
    check("默认周期 24 小时", cfg.get("interval_hours") == 24, str(cfg.get("interval_hours")))
    check("默认保留 2 个版本", cfg.get("keep_versions") == 2, str(cfg.get("keep_versions")))
    check("默认只收 stable", cfg.get("channel") == "stable", str(cfg.get("channel")))
    check("镜像首位是 hk.gh-proxy", "hk.gh-proxy.com" in (cfg.get("mirrors") or [""])[0],
          str(cfg.get("mirrors")))

    # ---------------- B. 命名与版本规则 ----------------
    print("\nB. 版本与资产命名")
    check("vkey 0.5.26 > 0.5.24", updater.vkey("v0.5.26") > updater.vkey("v0.5.24"))
    check("vkey 0.5.9 < 0.5.10", updater.vkey("0.5.9") < updater.vkey("0.5.10"))
    check("vkey 对垃圾串返回 0", updater.vkey("nightly") == (0, 0, 0))
    win_name = updater.platform_asset_name("cu134")
    if os.name == "nt":
        check("Windows 资产名", win_name == "tela-windows-x86_64-cu134.zip", win_name)
    else:
        check("Linux 资产名", win_name == "tela-linux-x86_64-cu134.tar.gz", win_name)
    sha = updater.asset_sha256({"sha256": "ab" * 32}, "x.zip")
    check("asset digest 直取", sha == "ab" * 32, sha)
    check("无 digest 时返回空", updater.asset_sha256({}, "x.zip") == "")

    # ---------------- C. 关键: 半成品不被选中 ----------------
    print("\nC. 半成品隔离（关键回归）")
    with tempfile.TemporaryDirectory(prefix="tela_auto_") as tmp:
        home = Path(tmp)
        for rel in ("tela-v0.5.24-cu134/bin/tela.exe",
                    ".staging/unpack/bin/tela.exe",
                    ".staging/tela-v0.9.99-cu134/bin/tela.exe",
                    ".quarantine/tela-v9.9.9-cu134-1/bin/tela.exe"):
            path = home / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

        original = runtime.runtime_homes
        original_home = runtime.runtime_home
        runtime.runtime_homes = lambda: [home]
        runtime.runtime_home = lambda: home
        try:
            found = [str(p) for p in runtime.candidate_executables()]
        finally:
            runtime.runtime_homes = original

        rel_found = [Path(p).relative_to(home).as_posix() for p in found]
        check("正式版本被选中", "tela-v0.5.24-cu134/bin/tela.exe" in rel_found, str(rel_found))
        check("无 .staging 半成品被选中",
              not any(p.startswith(".staging") for p in rel_found), str(rel_found))
        check("无 .quarantine 坏包被选中",
              not any(p.startswith(".quarantine") for p in rel_found), str(rel_found))

        try:
            installed = [name for _, name in updater.installed_versions()]
        finally:
            runtime.runtime_home = original_home
        check("installed_versions 只认 tela-v* 且带 bin", installed == ["tela-v0.5.24-cu134"],
              str(installed))

    # ---------------- D. 路径口径 ----------------
    print("\nD. 配置与状态落点")
    hp = updater.home()
    check("home 目录名为 tela_runtime", hp.name == "tela_runtime", str(hp))
    for name, path in (("配置", updater.config_path()), ("状态", updater.state_path()),
                       ("日志", updater.log_path())):
        check(f"{name} 在 tela_runtime 下", path.parent == hp, str(path))
        check(f"{name} 不在 models 下", "models" not in str(path).lower(), str(path))

    # ---------------- E. 接线 ----------------
    print("\nE. 端点与线程接线")
    server_src = (ROOT / "server.py").read_text(encoding="utf-8", errors="replace")
    for route in ("/bsai/tela/update_status", "/bsai/tela/update_now", "/bsai/tela/update_config"):
        check(f"server.py 注册 {route}", route in server_src, "")
    init_src = (ROOT / "__init__.py").read_text(encoding="utf-8", errors="replace")
    check("__init__.py 调 start_daemon", "start_daemon()" in init_src, "")
    check("__init__.py 用 try/except 包裹",
          re.search(r"try:\s*\n\s*from \.tela_native import updater", init_src) is not None, "")
    updater_src = (ROOT / "tela_native" / "updater.py").read_text(encoding="utf-8", errors="replace")
    check("daemon 线程是 daemon=True", "daemon=True" in updater_src, "")
    check("下载走官方 release 路径", "releases/download/" in updater_src, "")
    check("压缩包路径越界防护", "压缩包路径越界" in updater_src, "")
    check("安装前过 ABI 闸门", "--verify-abi" in updater_src, "")
    check("渲染中推迟", "tela_busy" in updater_src and "deferred_busy" in updater_src, "")

    # ---------------- F. 不越界改外部 ----------------
    print("\nF. 不碰启动器 / 计划任务")
    offenders = []
    for bad in ("schtasks", "Register-ScheduledTask", "New-ScheduledTask"):
        if bad.lower() in updater_src.lower():
            offenders.append(bad)
    check("插件内不创建计划任务", not offenders, str(offenders))
    check("不写 .bat/.cmd/.ps1",
          not re.search(r"open\([^)]*\.(bat|cmd|ps1)", updater_src, re.I), "")

    # ---------------- G. 实跑验证闸门 ----------------
    print("\nG. 实跑通过才删旧版 (v2.274)")
    check("updater 有实跑标记文件与接口",
          "auto_update_verified.json" in updater_src
          and "def mark_verified" in updater_src and "def is_verified" in updater_src, "")
    check("prune 未实跑通过时至少保留 3 个", "max(keep, 3)" in updater_src, "")
    check("status 暴露 verified 快照", '"verified": load_verified()' in updater_src, "")
    engine_src = (ROOT / "tela_native" / "engine.py").read_text(encoding="utf-8", errors="replace")
    check("engine 一采/二采成功后都打实跑标记",
          engine_src.count("_mark_runtime_verified(executable)") >= 2
          and "def _mark_runtime_verified" in engine_src, "")
    check("实跑标记写失败不影响出片(try/except 吞掉)",
          "记账失败不影响出片" in engine_src, "")

    with tempfile.TemporaryDirectory(prefix="tela_verify_") as tmp:
        vhome = Path(tmp)
        for name in ("tela-v0.5.26-cu134", "tela-v0.6.0-cu134",
                     "tela-v0.6.1-cu134", "tela-v0.6.2-cu134"):
            (vhome / name / "bin").mkdir(parents=True, exist_ok=True)
        orig_home = runtime.runtime_home
        runtime.runtime_home = lambda: vhome
        try:
            def _left():
                return sorted(p.name for p in vhome.iterdir()
                              if p.is_dir() and p.name.startswith("tela-v"))

            pruned = updater.prune()
            check("最新版未实跑: 只清最旧的第 4 个, 保留最新+最近2",
                  pruned == ["tela-v0.5.26-cu134"] and len(_left()) == 3, str(pruned) + " " + str(_left()))
            updater.mark_verified(vhome / "tela-v0.6.2-cu134")
            check("实跑标记只落在最新版, 不连带旧版",
                  updater.is_verified("tela-v0.6.2-cu134")
                  and not updater.is_verified("tela-v0.6.1-cu134"), "")
            updater.prune()
            check("最新版实跑通过后按 keep_versions=2 收到 2 个",
                  _left() == ["tela-v0.6.1-cu134", "tela-v0.6.2-cu134"], str(_left()))
        finally:
            runtime.runtime_home = orig_home

    # ---------------- 结果 ----------------
    print("\n" + "=" * 66)
    if FAILS:
        print(f"失败 {len(FAILS)} 项：")
        for item in FAILS:
            print("  - " + item)
        return 1
    print("全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
