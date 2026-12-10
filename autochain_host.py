# -*- coding: utf-8 -*-
"""
BSAI 电影工厂内置 · 自动续排看护托管层（子进程托管）

设计：
- 看护主体 ``bsai_autochain/watchdog.py`` 作为独立后台子进程运行，保留 ComfyUI
  崩溃 / 被杀后的断点兜底与自动拉起 8181 能力；
- 代码全部位于本插件包内，相对路径解析，不依赖任何外挂目录；
- 本托管层负责：单实例守卫、周期拉起、健康检查、指令下发、server 路由、内置节点；
- 运行时数据（state/prompt/cmd/日志）落在 ComfyUI/user/bsai_autochain，插件升级不覆盖。

环境变量（可选覆盖）：
- BSAI_AUTOCHAIN_DATA_DIR  运行时数据目录
- BSAI_COMFY_URL           ComfyUI 地址（默认 http://127.0.0.1:8181）
- BSAI_WATCH_PORT          看护面板端口（默认 8787）
- BSAI_AUTOCHAIN_DISABLE=1 关闭常驻守护（仍可由节点 / 路由手动拉起）
"""

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib import request as _urlreq

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.join(PLUGIN_DIR, "bsai_autochain")
WATCHDOG_SCRIPT = os.path.join(PACKAGE_DIR, "watchdog.py")
RESOURCE_DIR = os.path.join(PACKAGE_DIR, "resources")

# ---- 路径反推：host 在插件根，parents[0]=custom_nodes [1]=ComfyUI [2]=整合包根 ----
try:
    _PLUGIN = Path(PLUGIN_DIR).resolve()
    _COMFY_ROOT = _PLUGIN.parents[1] if len(_PLUGIN.parents) > 1 else None
    _PACKAGE_ROOT = _PLUGIN.parents[2] if len(_PLUGIN.parents) > 2 else None
except Exception:
    _COMFY_ROOT = None
    _PACKAGE_ROOT = None

_DATA_DIR_ENV = os.environ.get("BSAI_AUTOCHAIN_DATA_DIR", "").strip()
if _DATA_DIR_ENV:
    DATA_DIR = _DATA_DIR_ENV
elif _COMFY_ROOT is not None and (_COMFY_ROOT / "main.py").is_file():
    DATA_DIR = str(_COMFY_ROOT / "user" / "bsai_autochain")
else:
    DATA_DIR = os.path.join(PACKAGE_DIR, "runtime_data")
os.makedirs(DATA_DIR, exist_ok=True)

STATE_FILE = os.path.join(DATA_DIR, "state.json")
CMD_FILE = os.path.join(DATA_DIR, "cmd.txt")
HOST_OUT = os.path.join(DATA_DIR, "watchdog_host.out")

BASE = os.environ.get("BSAI_COMFY_URL", "http://127.0.0.1:8181").rstrip("/")
WEB_PORT = int(os.environ.get("BSAI_WATCH_PORT", "8787"))
PANEL_URL = "http://127.0.0.1:%d/" % WEB_PORT

_ACTIONS = {"pause", "resume", "auto_toggle", "auto_on", "auto_off"}

_LOCK = threading.Lock()
_proc = None
_guard_started = False


def _http_get_json(url, timeout=1.5):
    try:
        with _urlreq.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8-sig"))
    except Exception:
        return None


def _psutil_has_watchdog():
    """端口探测失败时的兜底：按命令行找本插件拉起的看护子进程。"""
    try:
        import psutil
        for p in psutil.process_iter(["cmdline"]):
            try:
                cl = " ".join(p.info.get("cmdline") or [])
            except Exception:
                continue
            if "watchdog.py" in cl and PACKAGE_DIR.lower() in cl.lower():
                return True
    except Exception:
        pass
    return False


def watchdog_alive():
    """返回 (是否存活, 状态dict或None)。优先面板 /api，其次 psutil 命令行。"""
    st = _http_get_json("http://127.0.0.1:%d/api" % WEB_PORT)
    if st is not None:
        return True, st
    if _psutil_has_watchdog():
        return True, None
    return False, None


def ensure_watchdog(force=False):
    """单实例守卫：没在跑就拉起一个看护子进程。返回 (ok, 消息)。"""
    global _proc
    with _LOCK:
        alive, _ = watchdog_alive()
        if alive and not force:
            return True, "already running"
        if not alive and _psutil_has_watchdog():
            return True, "running (psutil)"
        if not os.path.isfile(WATCHDOG_SCRIPT):
            return False, "watchdog.py not found: %s" % WATCHDOG_SCRIPT

        env = os.environ.copy()
        env["BSAI_AUTOCHAIN_DATA_DIR"] = DATA_DIR
        env["BSAI_COMFY_URL"] = BASE
        env["BSAI_WATCH_PORT"] = str(WEB_PORT)

        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | \
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            out_fp = open(HOST_OUT, "ab")
            _proc = subprocess.Popen(
                [sys.executable, "-u", WATCHDOG_SCRIPT],
                cwd=PACKAGE_DIR,
                env=env,
                stdout=out_fp,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                close_fds=True,
            )
            return True, "spawned pid=%s" % _proc.pid
        except Exception:
            return False, traceback.format_exc(limit=2)


def send_command(action):
    """下发控制指令：优先走看护面板 HTTP，进程未起时回退写 cmd.txt。"""
    if action not in _ACTIONS:
        return False, "unknown action: %s" % action
    try:
        url = "http://127.0.0.1:%d/cmd?action=%s" % (WEB_PORT, action)
        req = _urlreq.Request(url, method="POST")
        _urlreq.urlopen(req, timeout=2)
        return True, "ok"
    except Exception:
        pass
    try:
        with open(CMD_FILE, "w", encoding="utf-8") as f:
            f.write(action)
        return True, "cmd file written"
    except Exception as e:
        return False, str(e)


def read_state():
    """聚合看护状态 + 托管层信息，供节点 / 前端路由读取。"""
    st = {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8-sig") as f:
            st = json.load(f)
    except Exception:
        st = {}
    alive, api = watchdog_alive()
    if isinstance(api, dict):
        st.update(api)
    st["host_alive"] = alive
    st["panel_url"] = PANEL_URL
    st["data_dir"] = DATA_DIR
    st["watchdog_script"] = WATCHDOG_SCRIPT
    return st


def start_host_guard(interval=20):
    """按需模式占位：不再起周期常驻守护线程。

    看护子进程改为懒拉起——只有提交含续排节点(A_MiniMaxH3AutoChainAll)的工作流
    时才由 _prompt_has_chain 命中后 ensure_watchdog()；空闲 / 跑别的工作流时不拉起，
    也不周期兜底重拉。BSAI_AUTOCHAIN_DISABLE=1 仍可整体关闭。
    """
    if os.environ.get("BSAI_AUTOCHAIN_DISABLE", "").strip().lower() in ("1", "true", "yes"):
        return
    return


# ---- server 路由 ----
try:
    from server import PromptServer
    from aiohttp import web
    _HAS_SERVER = True
except Exception:
    _HAS_SERVER = False

if _HAS_SERVER:
    @PromptServer.instance.routes.get("/bsai/autochain/status")
    async def autochain_status(request):
        return web.json_response(read_state())

    @PromptServer.instance.routes.post("/bsai/autochain/command")
    async def autochain_command(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        action = data.get("action") or request.query.get("action", "")
        ok, msg = send_command(action)
        return web.json_response({"ok": ok, "msg": msg})

    @PromptServer.instance.routes.post("/bsai/autochain/launch")
    async def autochain_launch(request):
        ok, msg = ensure_watchdog(force=True)
        return web.json_response({"ok": ok, "msg": msg})

    # 按需懒拉起：提交 prompt 时判断是否含续排节点，命中才起看护子进程；
    # 普通 / 其它工作流提交时不拉起、不起常驻守护。
    def _autochain_on_prompt(json_data):
        try:
            _try_ensure_for_prompt((json_data or {}).get("prompt"))
        except Exception:
            pass
        return json_data

    try:
        PromptServer.instance.add_on_prompt_handler(_autochain_on_prompt)
    except Exception:
        pass


# ---- 按需懒拉起：只在提交含续排节点的工作流时才起看护子进程 ----
CHAIN_CLASS = "A_MiniMaxH3AutoChainAll"


def _prompt_has_chain(prompt):
    """判断 API 格式 prompt 里是否挂了续排节点（A_MiniMaxH3AutoChainAll）。"""
    if not isinstance(prompt, dict):
        return False
    for node in prompt.values():
        if isinstance(node, dict) and node.get("class_type") == CHAIN_CLASS:
            return True
    return False


def _try_ensure_for_prompt(prompt):
    """提交续排工作流时懒拉起看护；非续排工作流/异常都静默，不影响本次出图。"""
    try:
        if _prompt_has_chain(prompt):
            ensure_watchdog()
    except Exception:
        pass


# ---- 内置控制节点 ----
class BSAI_AutoChainWatchdog:
    """续排看护控制节点：确认看护常驻、下发暂停/继续/自动续渲指令，回显当前段状态。"""

    CATEGORY = "BSAI/H3 Film Factory"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "run"
    DESCRIPTION = "Built-in auto-chain watchdog: a resident child process that keeps segments chained, recovers from crashes, and can pause/resume or toggle auto-resume."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "action": (["none", "pause", "resume", "auto_toggle", "auto_on", "auto_off"],
                           {"default": "none", "tooltip": "none = read status only; others send a control command"}),
            },
            "optional": {},
        }

    def run(self, action="none"):
        ensure_watchdog()
        if action and action != "none":
            send_command(action)
        st = read_state()
        status = st.get("status", "?")
        seed = st.get("seed", "-")
        total = st.get("total", "-")
        msg = st.get("msg", "")
        alive = "Online" if st.get("host_alive") else "Offline"
        text = "[%s] %s | Seg %s/%s | %s" % (alive, status, seed, total, msg)
        return (text,)

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")


NODE_CLASS_MAPPINGS = {
    "BSAI_AutoChainWatchdog": BSAI_AutoChainWatchdog,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_AutoChainWatchdog": "BSAI Auto-Chain Watchdog (Built-in)",
}

# 按需模式：不在插件加载时起常驻守护线程；看护由提交续排工作流的 on_prompt 钩子懒拉起
# （可由 BSAI_AUTOCHAIN_DISABLE 整体关闭）。
start_host_guard()
