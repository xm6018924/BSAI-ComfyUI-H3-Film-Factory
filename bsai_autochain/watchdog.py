# -*- coding: utf-8 -*-
"""BSAI 电影工厂内置 · 自动续排看护器（子进程托管）

本模块随 BSAI-ComfyUI-H3-Film-Factory 插件一起发布，代码位于插件包内
``bsai_autochain/``，相对路径解析，不再依赖任何外挂目录。

职责：
1. 监视 ComfyUI(默认 8181) 的队列与历史；
2. 每当一段跑完，检查续排节点有没有把下一段排进队列，没排就由本进程补排；
3. 某一段报错 → 自动重排同一段（默认重试 2 次，间隔 45s / 150s）；
4. 连续失败 → 暂停并记住断点段号，等你点【继续】从该段接着跑；
5. ComfyUI 崩溃 / 重启 / 任务被吞 → 认不出结果时，从断点那一整段重新排；
6. 运行状态写 state.json，给悬浮状态牌(HUD)显示；同时记录 watch.log。

控制：HUD / 内置节点往 cmd.txt 写 pause / resume，本进程消费后删除。

路径约定（全部相对插件 / ComfyUI 根，不写死版本号或盘符）：
- 代码资源（hud.ps1 / toast.ps1）→ CODE_DIR/resources
- 运行时数据（state/prompt/cmd/日志/标记）→ DATA_DIR（ComfyUI/user/bsai_autochain）
"""
import copy
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import requests

BASE = os.environ.get("BSAI_COMFY_URL", "http://127.0.0.1:8181").rstrip("/")

# ---- 路径解析：代码目录随插件走，运行时数据落 ComfyUI/user 下，升级不被覆盖 ----
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_RESOURCE_DIR = os.path.join(CODE_DIR, "resources")


def _resolve_comfyui_root():
    """反推 ComfyUI 根目录（含 main.py）。

    CODE_DIR 是 ``<包根>/ComfyUI/custom_nodes/<插件>/bsai_autochain`` 目录，
    目录视角 parents: 0=插件 1=custom_nodes 2=ComfyUI 3=整合包根。
    """
    try:
        p = Path(CODE_DIR).resolve().parents[2]
        if (p / "main.py").is_file():
            return p
    except Exception:
        pass
    return None


def _resolve_package_root():
    """整合包根（含 python/python.exe 与 ComfyUI/）。"""
    cr = _resolve_comfyui_root()
    if cr is not None:
        return cr.parent
    try:
        return Path(CODE_DIR).resolve().parents[3]
    except Exception:
        return None


_COMFYUI_ROOT = _resolve_comfyui_root()
_PACKAGE_ROOT = _resolve_package_root()

_DATA_DIR_ENV = os.environ.get("BSAI_AUTOCHAIN_DATA_DIR", "").strip()
if _DATA_DIR_ENV:
    DATA_DIR = _DATA_DIR_ENV
elif _COMFYUI_ROOT is not None:
    DATA_DIR = os.path.join(str(_COMFYUI_ROOT), "user", "bsai_autochain")
else:
    DATA_DIR = os.path.join(CODE_DIR, "runtime_data")
os.makedirs(DATA_DIR, exist_ok=True)

STATE_FILE = os.path.join(DATA_DIR, "state.json")
PROMPT_FILE = os.path.join(DATA_DIR, "prompt.json")
CMD_FILE = os.path.join(DATA_DIR, "cmd.txt")
LOG_FILE = os.path.join(DATA_DIR, "watch.log")
# v2.146: 状态牌「手动退出后不再自动弹出」标记。
# hud.ps1 点【退出】/关窗口时写这个文件；本进程在「检测到新一轮工作流开始」时
# 删掉它并重新拉起状态牌。这样中途手动退出就一直安静，下次跑工作流才再弹一次。
HUD_OFF_FILE = os.path.join(DATA_DIR, "hud.off")
HUD_PS1 = os.path.join(_RESOURCE_DIR, "hud.ps1")
TOAST_PS1 = os.path.join(_RESOURCE_DIR, "toast.ps1")
# ComfyUI 日志路径：不写死整合包版本/盘符。环境变量优先，否则按已定位的整合包
# 根目录拼 user 日志，再扫盘取最近跑过 8181 的包；都没有就给一个不存在路径，
# tail_line / total_from_log 自带 try 容错，不会因此崩。
COMFY_LOG_ENV = os.environ.get("BSAI_COMFY_LOG", "").strip()
_COMFY_LOG_CACHED = ""


def _package_log(root):
    for rel in ("ComfyUI/user/comfyui_8181.log", "ComfyUI/user/comfyui.log"):
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return os.path.join(root, "ComfyUI", "user", "comfyui_8181.log")


def comfy_log_path():
    global _COMFY_LOG_CACHED
    if _COMFY_LOG_CACHED and os.path.isfile(_COMFY_LOG_CACHED):
        return _COMFY_LOG_CACHED
    if COMFY_LOG_ENV and os.path.isfile(COMFY_LOG_ENV):
        _COMFY_LOG_CACHED = COMFY_LOG_ENV
        return _COMFY_LOG_CACHED
    if _PACKAGE_ROOT is not None:
        p = _package_log(str(_PACKAGE_ROOT))
        if os.path.isfile(p):
            _COMFY_LOG_CACHED = p
            return _COMFY_LOG_CACHED
    try:
        bat, _ = find_launcher()
    except Exception:
        bat = ""
    if bat:
        p = _package_log(os.path.dirname(bat))
        if os.path.isfile(p):
            _COMFY_LOG_CACHED = p
            return _COMFY_LOG_CACHED
    best, best_mtime = "", 0.0
    try:
        for root in _scan_for_packages():
            p = os.path.join(root, "ComfyUI", "user", "comfyui_8181.log")
            if os.path.isfile(p):
                try:
                    mt = os.path.getmtime(p)
                except Exception:
                    mt = 0.0
                if mt >= best_mtime:
                    best, best_mtime = p, mt
    except Exception:
        pass
    if best:
        _COMFY_LOG_CACHED = best
        return best
    _COMFY_LOG_CACHED = COMFY_LOG_ENV or os.path.join(DATA_DIR, "no-comfyui.log")
    return _COMFY_LOG_CACHED

POLL = 3.0
MAX_RETRY = 2
RETRY_DELAY = [45, 150]
CHAIN_GRACE = 30.0      # 段完成后等续排节点自己排队的宽限
VANISH_GRACE = 25.0     # 队列空了但历史里查不到这条 prompt 的宽限

# 按需退出：看护是懒拉起的子进程，只在续排工作流期间常驻。
# - 一直没等到续排任务（刚被别的工作流误触发 / 启动时队列已是别的任务）→ 静默退出；
# - 跑的是别的工作流(foreign) → 不介入，短暂观察后退出；
# - 全部段跑完(done) → 收工退出，不占后台；
# - 空闲断点(waiting/retrying/paused) 属正常续排待命，保留等用户继续。
IDLE_EXIT_DELAY = float(os.environ.get("BSAI_AUTOCHAIN_IDLE_EXIT", "120"))
FOREIGN_EXIT_DELAY = float(os.environ.get("BSAI_AUTOCHAIN_FOREIGN_EXIT", "12"))

# 开机后 ComfyUI 没启动 → 自己找到整合包的 8181 启动脚本拉起来再续排
# 不写死盘符：优先环境变量 → 上次记录 → 反查正在跑的 8181 进程 → 扫盘找整合包
AUTO_LAUNCH = os.environ.get("BSAI_AUTO_LAUNCH_COMFY", "1").strip().lower() not in ("0", "false", "no", "off")
LAUNCHER_RECORD = os.path.join(DATA_DIR, "launcher.txt")
OFFLINE_GRACE = 15.0    # 连续离线多久才开始拉起（避免重启瞬间误判）
LAUNCH_COOLDOWN = 180.0 # 两次启动之间的最小间隔
LAUNCH_MAX = 3          # 连续启动失败上限，超过就停机喊人
LAUNCH_WAIT = 420.0     # 单次启动最多等多久（模型多，冷启动慢）

CHAIN_CLASS = "A_MiniMaxH3AutoChainAll"
SESSION = requests.Session()

WEB_PORT = int(os.environ.get("BSAI_WATCH_PORT", "8787"))


def out_dir_uri():
    """输出目录链接跟着整合包走，不写死盘符。"""
    bat, _ = find_launcher()
    if bat:
        base = os.path.dirname(bat)
    elif _PACKAGE_ROOT is not None:
        base = str(_PACKAGE_ROOT)
    else:
        base = os.getcwd()
    return "file:///" + os.path.join(base, "ComfyUI", "output", "BSAI-MV").replace("\\", "/")

PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>BSAI 续排看护</title>
<style>
 *{box-sizing:border-box}
 body{margin:0;background:#0f1115;color:#e6e8eb;font-family:"Microsoft YaHei UI","Segoe UI",sans-serif;
      display:flex;align-items:center;justify-content:center;min-height:100vh}
 .card{width:min(760px,94vw);background:#171a20;border:1px solid #232833;border-radius:16px;padding:26px 30px 22px}
 .big{font-size:42px;font-weight:700;letter-spacing:1px}
 .pill{display:inline-block;margin-top:8px;padding:5px 14px;border-radius:999px;font-size:15px;
       background:#2a2f3a;color:#c9cfd8}
 .pill.running{background:#123a22;color:#4ade80}
 .pill.queued,.pill.waiting{background:#3a3212;color:#fbbf24}
 .pill.retrying{background:#3a2412;color:#fb923c}
 .pill.paused{background:#3d1616;color:#f87171}
 .pill.done{background:#122436;color:#60a5fa}
 .meta{margin-top:14px;color:#9aa3ae;font-size:15px}
 .bar{margin:16px 0 12px;height:10px;background:#242933;border-radius:999px;overflow:hidden}
 #fill{height:100%;width:0;background:linear-gradient(90deg,#2563eb,#4ade80);transition:width .6s}
 .msg{font-size:16px;color:#dfe4ea;min-height:22px}
 .log{margin-top:8px;font-family:Consolas,monospace;font-size:12px;color:#7c8794;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .btns{margin-top:18px;display:flex;gap:10px;flex-wrap:wrap}
 button,.btn{cursor:pointer;border:1px solid #2c3340;background:#212733;color:#e6e8eb;padding:9px 16px;
      border-radius:10px;font-size:14px;text-decoration:none}
 button:hover,.btn:hover{background:#2b323f}
 .auto-on{border-color:#1f6b45;background:#123a22;color:#4ade80}
 .hint{margin-top:14px;font-size:12px;color:#6b7480}
</style></head><body><div class="card">
 <div class="big" id="big">第 - / - 段</div>
 <div><span class="pill" id="pill">初始化</span></div>
 <div class="meta"><span id="elapsed">本段 --:--</span> · <span id="done">已完成 -/- 段</span></div>
 <div class="bar"><div id="fill"></div></div>
 <div class="msg" id="msg">正在连接看护进程…</div>
 <div class="log" id="log"></div>
 <div class="btns">
   <button id="autoBtn" onclick="cmd('auto_toggle')">自动续渲：关</button>
   <button onclick="cmd('resume')">继续 / 从断点续排</button>
   <button onclick="cmd('pause')">暂停自动续排</button>
   <a class="btn" href="OUTDIR" target="_blank">打开输出目录</a>
 </div>
 <div class="hint" id="hint"></div>
</div>
<script>
const names={running:'运行中',queued:'已排队',waiting:'等待续排',retrying:'重试中',paused:'已暂停',
             done:'全部完成',offline:'离线',idle:'空闲',foreign:'别的任务',init:'启动中'};
function mmss(e){e=e||0;return String(Math.floor(e/60)).padStart(2,'0')+':'+String(e%60).padStart(2,'0');}
async function tick(){
 try{
  const r=await fetch('/api',{cache:'no-store'}); const s=await r.json();
  const seg=Math.max(s.seed||0,1), total=s.total||0, e=s.elapsed||0;
  document.getElementById('big').textContent='第 '+seg+' / '+(total||'?')+' 段';
  const pill=document.getElementById('pill');
  pill.textContent=names[s.status]||s.status||'';
  pill.className='pill '+(s.status||'');
  document.getElementById('elapsed').textContent='本段 '+mmss(e);
  document.getElementById('done').textContent='已完成 '+(s.done||0)+'/'+(total||0)+' 段';
  document.getElementById('fill').style.width=(total?Math.min(100,Math.round((s.done||0)*100/total)):0)+'%';
  document.getElementById('msg').textContent=s.msg||'';
  document.getElementById('log').textContent=(s.last_log||'').slice(0,120);
  const ab=document.getElementById('autoBtn');
  ab.textContent='自动续渲：'+(s.auto_resume?'开':'关');
  ab.className=(s.auto_resume?'auto-on':'');
  const stale=(s.age||0)>20;
  document.getElementById('hint').textContent = stale
    ? ('看护进程 '+(s.age||0)+' 秒没有更新，可能已退出')
    : ('看护进程正常运行 · 最后更新 '+(s.age||0)+' 秒前 · 页面每 1.5 秒自动刷新');
  document.title=(s.status==='paused'?'⚠ 续排暂停 ':'')+'第'+seg+'/'+(total||'?')+'段 '+mmss(e);
 }catch(err){
  document.getElementById('hint').textContent='连不上看护进程（内置看护未运行？）';
  document.title='⚠ 看护进程离线';
 }
}
async function cmd(a){try{await fetch('/cmd?action='+a,{method:'POST'});}catch(e){} tick();}
setInterval(tick,1500); tick();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, PAGE.replace("OUTDIR", out_dir_uri()), "text/html; charset=utf-8")
            return
        if path == "/api":
            st = read_json(STATE_FILE, {}) or {}
            st["age"] = int(time.time() - float(st.get("updated") or 0))
            self._send(200, json.dumps(st, ensure_ascii=False))
            return
        self._send(404, "{}")

    def do_POST(self):
        p = urlparse(self.path)
        if p.path == "/cmd":
            action = (parse_qs(p.query).get("action") or [""])[0]
            if action in ("pause", "resume", "auto_toggle", "auto_on", "auto_off"):
                try:
                    with open(CMD_FILE, "w", encoding="utf-8") as f:
                        f.write(action)
                    self._send(200, '{"ok":true}')
                    return
                except Exception:
                    pass
        self._send(400, '{"ok":false}')


def start_web():
    srv = ThreadingHTTPServer(("127.0.0.1", WEB_PORT), Handler)  # 端口占用会抛 OSError
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log("状态面板 http://127.0.0.1:%d/" % WEB_PORT)


def log(msg):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except Exception:
        pass
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def get(path, timeout=8):
    try:
        r = SESSION.get(BASE + path, timeout=timeout)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


def post(path, payload, timeout=30):
    # 图里有节点使用 NaN 值（如 bsai_temperature），requests 的 json= 会拒绝，
    # 这里手动序列化并允许 NaN，ComfyUI 端 json.loads 能正常接收。
    body = json.dumps(payload, ensure_ascii=False, allow_nan=True).encode("utf-8")
    r = SESSION.post(
        BASE + path, data=body, headers={"Content-Type": "application/json"}, timeout=timeout
    )
    try:
        data = r.json()
    except Exception:
        data = {"raw": r.text[:400]}
    return r.status_code, data


def tail_line():
    """读 ComfyUI 日志最后一行（去掉时间戳），给 HUD 当“当前动作”。"""
    try:
        log_path = comfy_log_path()
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            f.seek(max(0, size - 4000))
            chunk = f.read().decode("utf-8", "replace")
        lines = [x.strip() for x in chunk.splitlines() if x.strip()]
        for line in reversed(lines):
            if line.startswith("["):
                # 形如 [2026-12-06 12:03:01.123] xxx
                m = re.match(r"^\[[^\]]+\]\s*(.*)$", line)
                if m and m.group(1).strip():
                    return m.group(1).strip()[:80]
            else:
                return line[:80]
    except Exception:
        pass
    return ""


def chain_ctx(prompt):
    """从 API 格式的 prompt 里找续排节点、seed 节点与当前 seed。"""
    if not isinstance(prompt, dict):
        return None
    for nid, node in prompt.items():
        if not isinstance(node, dict) or node.get("class_type") != CHAIN_CLASS:
            continue
        inputs = node.get("inputs") or {}
        seed_link = inputs.get("seed")
        if not (isinstance(seed_link, (list, tuple)) and seed_link):
            continue
        seed_node = str(seed_link[0])
        seed_val = (prompt.get(seed_node, {}).get("inputs") or {}).get("seed")
        if not isinstance(seed_val, (int, float)):
            continue
        return {"chain": nid, "seed_node": seed_node, "seed": int(seed_val)}
    return None


def total_from_log(default=0):
    try:
        log_path = comfy_log_path()
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            f.seek(max(0, size - 200000))
            chunk = f.read().decode("utf-8", "replace")
        hits = re.findall(r"\[A-AutoChain\]\s*segment\s+(\d+)/(\d+)", chunk)
        if hits:
            return int(hits[-1][1])
    except Exception:
        pass
    return default


def enqueue(seed):
    prompt = read_json(PROMPT_FILE)
    if not prompt:
        raise RuntimeError("没有缓存到可续排的 prompt.json")
    ctx = chain_ctx(prompt)
    if not ctx:
        raise RuntimeError("缓存的 prompt 里找不到续排节点")
    prompt = copy.deepcopy(prompt)
    prompt[ctx["seed_node"]]["inputs"]["seed"] = int(seed)
    code, data = post("/prompt", {"prompt": prompt, "client_id": "bsai_autochain"})
    if code != 200 or "prompt_id" not in data:
        raise RuntimeError("排队失败 %s: %s" % (code, json.dumps(data, ensure_ascii=False)[:300]))
    return data["prompt_id"]


def new_state():
    return {
        "status": "init",
        "msg": "",
        "total": 0,
        "seed": 0,
        "done": 0,
        "next": 0,
        "retry": 0,
        "pid": None,
        "queued_pid": None,
        "seg_start": 0,
        "wait_since": 0,
        "retry_at": 0,
        "paused": False,
        "last_log": "",
        "off_since": 0,
        "launching": False,
        "launcher": "",
        "launcher_src": "",
        "auto_resume": False,
        "open_ui_at": 0,
        "launch_at": 0,
        "launch_n": 0,
        "updated": 0,
    }


def save(st):
    st["updated"] = time.time()
    try:
        write_json(STATE_FILE, st)
    except Exception:
        log("写 state.json 失败: %s" % traceback.format_exc(limit=1))


def resume_target(st):
    """断点段号：上一段没跑完就重跑那一段，跑完了才续下一段。"""
    seed = int(st.get("seed") or 0)
    done = int(st.get("done") or 0)
    if seed and done < seed:
        return seed
    nxt = int(st.get("next") or 0)
    if nxt:
        return nxt
    return (seed + 1) if seed else 1


def handle_cmd(st, queue_empty):
    if not os.path.exists(CMD_FILE):
        return
    try:
        # PowerShell 5.1 的 Set-Content -Encoding UTF8 会写 BOM，
        # 必须用 utf-8-sig 读，否则 "resume" 变成 "\ufeffresume" 被当成未知指令丢掉。
        with open(CMD_FILE, "r", encoding="utf-8-sig") as f:
            cmd = f.read().replace("\ufeff", "").strip().lower()
        os.remove(CMD_FILE)
    except Exception:
        return
    if cmd == "pause":
        st["paused"] = True
        st["status"] = "paused"
        st["msg"] = "已暂停自动续排（不会自动补排/重试）"
        log("收到暂停指令")
    elif cmd in ("auto_toggle", "auto_on", "auto_off"):
        if cmd == "auto_toggle":
            st["auto_resume"] = not bool(st.get("auto_resume"))
        else:
            st["auto_resume"] = (cmd == "auto_on")
        on = bool(st["auto_resume"])
        log("自动续渲 → %s" % ("开" if on else "关"))
        if on:
            st["paused"] = False
            st["retry"] = 0
            st["msg"] = "自动续渲已开启：中断/崩溃/重启后会自动启动 ComfyUI 并从断点续渲"
            # 现在什么都没跑、又有断点 → 立刻接着续
            if queue_empty:
                target = resume_target(st)
                if int(st.get("done") or 0) >= 1 and target and (
                    not st.get("total") or target <= int(st["total"])
                ):
                    try:
                        pid = enqueue(target)
                        st["queued_pid"] = pid
                        st["status"] = "queued"
                        st["msg"] = "自动续渲已开启，已从第 %d 段续排" % target
                        log("开启自动续渲并立即续排 seed=%d pid=%s" % (target, pid))
                    except Exception as exc:
                        st["msg"] = "自动续渲已开启，但续排没排上：%s" % str(exc)[:100]
        else:
            st["msg"] = "自动续渲已关闭：中断/重启后不会自动启动 ComfyUI，也不会自动续渲"
    elif cmd == "resume":
        st["paused"] = False
        st["retry"] = 0
        target = resume_target(st)
        if st.get("total") and target > st["total"]:
            st["status"] = "done"
            st["msg"] = "已全部完成，无可续排"
        elif not queue_empty:
            st["status"] = "queued"
            st["msg"] = "队列里已有任务，等它跑完再续"
        else:
            try:
                pid = enqueue(target)
                st["queued_pid"] = pid
                st["status"] = "queued"
                st["msg"] = "已从第 %d 段续排" % target
                log("手动续排 seed=%d pid=%s" % (target, pid))
            except Exception as exc:
                st["status"] = "paused"
                st["msg"] = "续排失败：%s" % str(exc)[:120]
                log("续排失败: %s" % traceback.format_exc(limit=2))


_LAUNCHER = ""
_LAUNCHER_SRC = ""


def remember_launcher(path):
    global _LAUNCHER
    _LAUNCHER = path or ""
    try:
        with open(LAUNCHER_RECORD, "w", encoding="utf-8") as f:
            f.write(_LAUNCHER)
    except Exception:
        pass


def _bat_pick(root):
    """在整合包根目录里挑最像 8181 启动器的那个 bat。"""
    best, best_score = None, 0
    try:
        names = os.listdir(root)
    except Exception:
        return None
    for name in names:
        if not name.lower().endswith((".bat", ".cmd")):
            continue
        path = os.path.join(root, name)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                txt = f.read(40000).lower()
        except Exception:
            continue
        if "comfyui\\main.py" not in txt and "comfyui/main.py" not in txt:
            continue
        score = 1
        if "--port 8181" in txt:
            score += 3
        if "8181" in name:
            score += 4
        if "sage-attention" in txt:
            score += 1
        if score > best_score:
            best, best_score = path, score
    return best


def _launcher_from_running():
    """反查正在监听 8181 的进程，用它的 cwd 找到整合包，再挑出启动器。"""
    try:
        import psutil
    except Exception:
        return None
    try:
        port = int(str(BASE).rsplit(":", 1)[-1] or 8181)
        conns = psutil.net_connections(kind="tcp")
    except Exception:
        return None
    for conn in conns:
        try:
            if conn.status != psutil.CONN_LISTEN or not conn.laddr or conn.laddr.port != port:
                continue
            proc = psutil.Process(conn.pid)
            roots = []
            try:
                roots.append(proc.cwd())
            except Exception:
                pass
            try:
                for part in proc.cmdline():
                    if part.lower().endswith("main.py"):
                        roots.append(os.path.dirname(os.path.abspath(part)))
            except Exception:
                pass
            for root in roots:
                for _ in range(3):
                    if root and os.path.isfile(os.path.join(root, "python", "python.exe")):
                        bat = _bat_pick(root)
                        if bat:
                            return bat
                    root = os.path.dirname(root) if root else ""
        except Exception:
            continue
    return None


def _scan_for_packages():
    """没在跑的实例时，按盘符扫两层目录找整合包（有 ComfyUI\\main.py 的才算）。"""
    hits = []
    for drive in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        base = drive + ":\\"
        if not os.path.isdir(base):
            continue
        try:
            level1 = [os.path.join(base, n) for n in os.listdir(base)]
        except Exception:
            continue
        for p in level1:
            if not os.path.isdir(p):
                continue
            cands = [p]
            try:
                cands += [os.path.join(p, n) for n in os.listdir(p)]
            except Exception:
                pass
            for cand in cands:
                if os.path.isfile(os.path.join(cand, "ComfyUI", "main.py")):
                    hits.append(cand)
            if len(hits) >= 40:
                return hits
    return hits


def find_launcher(force=False):
    """定位 8181 启动器：整合包换盘符、换目录都能重新找到。"""
    global _LAUNCHER_SRC
    if _LAUNCHER and not force and os.path.isfile(_LAUNCHER):
        return _LAUNCHER, _LAUNCHER_SRC
    env = (os.environ.get("BSAI_COMFY_LAUNCHER") or "").strip()
    if env and os.path.isfile(env):
        _LAUNCHER_SRC = "环境变量"
        remember_launcher(env)
        return env, _LAUNCHER_SRC
    try:
        with open(LAUNCHER_RECORD, "r", encoding="utf-8") as f:
            rec = f.read().strip()
    except Exception:
        rec = ""
    if rec and os.path.isfile(rec):
        _LAUNCHER_SRC = "上次记录"
        return rec, _LAUNCHER_SRC
    bat = _launcher_from_running()
    if bat:
        _LAUNCHER_SRC = "运行中的进程"
        remember_launcher(bat)
        return bat, _LAUNCHER_SRC
    # 本地反推到的整合包根优先（插件随包安装时就在本包内）
    if _PACKAGE_ROOT is not None:
        bat = _bat_pick(str(_PACKAGE_ROOT))
        if bat:
            _LAUNCHER_SRC = "插件所在整合包"
            remember_launcher(bat)
            return bat, _LAUNCHER_SRC
    # 扫盘兜底：命中多个整合包时，优先最近真的跑过 8181 的那个
    cands = []
    for root in _scan_for_packages():
        bat = _bat_pick(root)
        if not bat:
            continue
        newest = 0.0
        for rel in ("ComfyUI/user/comfyui_8181.log", "ComfyUI/user/comfyui.log", ""):
            p = os.path.join(root, rel) if rel else bat
            try:
                newest = max(newest, os.path.getmtime(p))
            except Exception:
                pass
        cands.append((newest, bat))
    if cands:
        cands.sort(reverse=True)
        _LAUNCHER_SRC = "扫盘找到（%d 个整合包，取最近用过的）" % len(cands) if len(cands) > 1 else "扫盘找到"
        remember_launcher(cands[0][1])
        return cands[0][1], _LAUNCHER_SRC
    return "", "未找到"


def maybe_launch_comfy(st):
    """ComfyUI 没在跑 → 只有在【自动续渲】打开时才自动拉起启动器。"""
    if not AUTO_LAUNCH or st.get("paused"):
        return
    if not st.get("auto_resume"):
        st["msg"] = "ComfyUI 没在运行；【自动续渲】是关的，不会自动启动"
        return
    now = time.time()
    if not st.get("off_since"):
        st["off_since"] = now
        st["msg"] = "连不上 ComfyUI，%d 秒后尝试自动启动" % int(OFFLINE_GRACE)
        return
    if now - float(st["off_since"]) < OFFLINE_GRACE:
        return
    # 已经在启动过程中，等它就绪
    if st.get("launching") and now - float(st.get("launch_at") or 0) < LAUNCH_WAIT:
        st["msg"] = "正在等 ComfyUI 启动完成（已等 %d 秒）" % int(now - float(st["launch_at"] or now))
        return
    if st.get("launching"):
        st["launching"] = False
        log("ComfyUI 启动等待超时，本轮放弃")
    if int(st.get("launch_n") or 0) >= LAUNCH_MAX:
        st["msg"] = "ComfyUI 自动启动连续失败 %d 次，请手动运行 8181 启动脚本" % LAUNCH_MAX
        return
    if now - float(st.get("launch_at") or 0) < LAUNCH_COOLDOWN:
        return
    bat, src = find_launcher()
    if not bat:
        st["launch_at"] = now          # 别每 3 秒扫一次盘
        st["msg"] = "找不到 ComfyUI 启动器（整合包路径变了？），稍后再试"
        log("找不到启动器，跳过本轮自动启动")
        return
    st["launching"] = True
    st["launch_at"] = now
    st["launch_n"] = int(st.get("launch_n") or 0) + 1
    st["launcher"] = bat
    st["launcher_src"] = src
    st["msg"] = "ComfyUI 没在运行，正在自动启动（第 %d 次）" % st["launch_n"]
    log("ComfyUI 离线 → 自动启动 %s（%s，第 %d 次）" % (bat, src, st["launch_n"]))
    try:
        subprocess.Popen(
            ["cmd", "/c", bat],
            cwd=os.path.dirname(bat),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        st["open_ui_at"] = now
    except Exception:
        log("自动启动失败: %s" % traceback.format_exc(limit=2))


def hud_off_requested():
    """用户在状态牌上手动退出过（存在 hud.off 标记）。"""
    return os.path.exists(HUD_OFF_FILE)


def launch_hud(reason=""):
    """删掉「手动退出」标记并重新拉起状态牌（只在进入新一轮工作时调用）。"""
    try:
        if os.path.exists(HUD_OFF_FILE):
            os.remove(HUD_OFF_FILE)
    except Exception:
        log("清理 hud.off 失败（不阻塞渲染）")
    if not os.path.exists(HUD_PS1):
        log("找不到 hud.ps1，跳过自动弹出状态牌")
        return
    try:
        ps = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                          "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        subprocess.Popen(
            [ps, "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-WindowStyle", "Hidden", "-File", HUD_PS1, "-DataDir", DATA_DIR],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        log("新一轮工作流开始 → 自动弹出状态牌（%s）" % (reason or "run"))
    except Exception:
        log("自动弹出状态牌失败: %s" % traceback.format_exc(limit=2))


def tick(st):
    # v2.146: 记下进入本 tick 前的状态，用来判断是不是「新一轮工作流开始」。
    _prev_status = str(st.get("status") or "")
    q = get("/queue")
    empty = True
    if q is not None:
        running = q.get("queue_running") or []
        pending = q.get("queue_pending") or []
        empty = not running and not pending
        # 连上了就清掉“离线/正在启动”的记账
        st["off_since"] = 0
        st["launching"] = False
        st["launch_n"] = 0
        if st.get("open_ui_at"):
            st["open_ui_at"] = 0
            try:
                import webbrowser
                webbrowser.open(BASE)
                log("ComfyUI 已就绪，打开界面 %s" % BASE)
            except Exception:
                pass
    else:
        # 离线也先消费指令，避免 cmd.txt 堆积到下次上线才处理；
        # 处于暂停时不把状态覆盖回 offline。
        handle_cmd(st, True)
        if not st.get("paused"):
            st["status"] = "offline"
            if not st.get("launching"):
                st["msg"] = "连不上 ComfyUI %s" % BASE
        maybe_launch_comfy(st)
        return

    if not st.get("total"):
        st["total"] = total_from_log(0)

    handle_cmd(st, empty)

    if running:
        entry = running[0]
        pid, prompt = str(entry[1]), entry[2]
        ctx = chain_ctx(prompt)
        if ctx is None:
            # 不是续排工作流，别乱动
            st["status"] = "foreign"
            st["msg"] = "当前任务是别的工作流，看护器不介入"
            st["pid"] = None
            if not st.get("foreign_since"):
                st["foreign_since"] = time.time()
            return
        if st.get("pid") != pid:
            prev_seed = st.get("seed")
            st["pid"] = pid
            st["queued_pid"] = None
            st["foreign_since"] = 0
            st["seed"] = ctx["seed"]
            st["done"] = max(int(st.get("done") or 0), ctx["seed"] - 1)
            st["next"] = ctx["seed"] + 1
            if ctx["seed"] != prev_seed:
                st["retry"] = 0
            st["seg_start"] = time.time()
            st["status"] = "running"
            st["msg"] = "第 %d 段运行中" % ctx["seed"]
            try:
                write_json(PROMPT_FILE, prompt)
            except Exception:
                log("缓存 prompt 失败")
            t = total_from_log(st.get("total") or 0)
            if t:
                st["total"] = t
            log("捕获运行中任务 seed=%d pid=%s total=%s" % (ctx["seed"], pid, st.get("total")))
        else:
            st["pid"] = pid
            st["status"] = "running"
            st["seg_start"] = st.get("seg_start") or time.time()
            st["msg"] = "第 %d 段运行中" % st["seed"]
        st["last_log"] = tail_line()
        # 状态牌只由看护进程在「续排工作流真正进入 running」这一处按需拉起；
        # 开机 / 空闲 / 离线 / 别的工作流 / 段间续排都不弹。段内持续运行不重复弹。
        # 手动退出写的 hud.off 标记保留到下一次续排工作流真正开跑，由 launch_hud 清除。
        if _prev_status not in ("running", "queued", "waiting", "retrying"):
            launch_hud("第 %d 段开始" % int(st.get("seed") or 0))
        return

    if pending:
        st["status"] = "queued"
        st["msg"] = "下一段已排队，等待调度"
        return

    # 队列空：判断上一段的结果
    pid = st.get("pid") or st.get("queued_pid")
    if not pid:
        # 重试倒计时 / 用户暂停 / 已收工：不要在这里把状态覆盖掉
        if st["status"] in ("retrying", "paused", "done") or st.get("paused"):
            return
        target = resume_target(st)
        total = int(st.get("total") or 0)
        done = int(st.get("done") or 0)
        # 重启/崩溃后队列是空的：只有【自动续渲】开着才自动接着跑
        if done >= 1 and target and (not total or target <= total) and st.get("auto_resume"):
            try:
                pid2 = enqueue(target)
            except Exception as exc:
                st["status"] = "idle"
                st["msg"] = "空闲 · 自动续排没排上（%s）" % str(exc)[:90]
                return
            st["queued_pid"] = pid2
            st["status"] = "queued"
            st["msg"] = "队列空闲，自动从第 %d 段接着续排" % target
            log("空闲自动续排 seed=%d pid=%s" % (target, pid2))
            return
        st["status"] = "idle"
        if done >= 1 and target:
            st["msg"] = "空闲 · 断点在第 %d 段。【自动续渲】关闭，不会自动接着跑" % target
        else:
            st["msg"] = "空闲，没有进行中的续排任务"
        return

    hist = get("/history/%s" % pid) or {}
    entry = hist.get(pid) or hist.get(str(pid))
    if entry:
        status = (entry.get("status") or {})
        s = status.get("status_str")
        blob = json.dumps(status.get("messages") or [], ensure_ascii=False).lower()
        st["pid"] = None
        st["queued_pid"] = None
        if s == "success":
            st["done"] = max(int(st.get("done") or 0), int(st.get("seed") or 0))
            st["next"] = int(st["seed"]) + 1
            st["retry"] = 0
            st["status"] = "waiting"
            st["wait_since"] = time.time()
            st["msg"] = "第 %d 段完成，等续排节点排下一段" % st["seed"]
            log("第 %d 段完成（%s/%s）" % (st["seed"], st["done"], st.get("total")))
        elif "interrupt" in blob:
            seed = int(st.get("seed") or 1)
            if st.get("auto_resume"):
                st["status"] = "retrying"
                st["retry"] = 0
                st["retry_at"] = time.time() + 15
                st["msg"] = "检测到手动中断，15 秒后自动重跑第 %d 段（自动续渲已开）" % seed
                log("手动中断 → 自动续渲已开，15s 后重跑 seed=%d" % seed)
            else:
                st["status"] = "paused"
                st["next"] = seed
                st["msg"] = "你手动中断了第 %d 段，已暂停（点【继续】从这段重跑）" % seed
                log("检测到手动中断，暂停在 seed=%d" % seed)
        else:
            retry_or_pause(st, "第 %d 段报错" % st["seed"])
        return

    # 历史里还查不到这条 → 可能刚结束、也可能被吞
    st.setdefault("vanish_since", 0)
    if not st["vanish_since"]:
        st["vanish_since"] = time.time()
        return
    if time.time() - st["vanish_since"] < VANISH_GRACE:
        return
    st["vanish_since"] = 0
    st["pid"] = None
    st["queued_pid"] = None
    retry_or_pause(st, "第 %s 段任务丢失（ComfyUI 可能重启/崩溃）" % st.get("seed"))


def retry_or_pause(st, why):
    seed = int(st.get("seed") or 1)
    st["retry"] = int(st.get("retry") or 0)
    if st.get("paused"):
        st["status"] = "paused"
        st["next"] = seed
        st["msg"] = "%s，已暂停（点【继续】）" % why
        return
    if st["retry"] < MAX_RETRY:
        st["retry"] += 1
        delay = RETRY_DELAY[min(st["retry"] - 1, len(RETRY_DELAY) - 1)]
        st["retry_at"] = time.time() + delay
        st["status"] = "retrying"
        st["msg"] = "%s，%d 秒后第 %d 次重试（同一段）" % (why, delay, st["retry"])
        log("%s → 计划 %ds 后重试第 %d 次" % (why, delay, st["retry"]))
    else:
        st["status"] = "paused"
        st["next"] = seed
        st["msg"] = "%s，连续失败 %d 次，已暂停在第 %d 段" % (why, MAX_RETRY + 1, seed)
        log("连续失败，暂停在 seed=%d" % seed)


def do_pending_actions(st):
    now = time.time()
    if st.get("paused"):
        return
    if st["status"] == "retrying" and now >= (st.get("retry_at") or 0):
        try:
            pid = enqueue(st["seed"])
            st["queued_pid"] = pid
            st["status"] = "queued"
            st["msg"] = "第 %d 段第 %d 次重试已排队" % (st["seed"], st["retry"])
            log("重试排队 seed=%d pid=%s" % (st["seed"], pid))
        except Exception as exc:
            st["status"] = "paused"
            st["msg"] = "重试排队失败：%s" % str(exc)[:150]
            log("重试排队失败: %s" % traceback.format_exc(limit=2))
    elif st["status"] == "waiting" and now - (st.get("wait_since") or now) > CHAIN_GRACE:
        nxt = int(st.get("next") or 0)
        total = int(st.get("total") or 0)
        if total and nxt > total:
            st["status"] = "done"
            st["msg"] = "全部 %d 段已完成" % total
            log("全部完成 %d/%d" % (total, total))
            return
        if nxt <= 0:
            st["status"] = "paused"
            st["msg"] = "不知道下一段是几号，已暂停"
            return
        try:
            pid = enqueue(nxt)
            st["queued_pid"] = pid
            st["status"] = "queued"
            st["msg"] = "续排节点没有排下一段，已补排第 %d 段" % nxt
            log("补排 seed=%d pid=%s" % (nxt, pid))
        except Exception as exc:
            st["status"] = "paused"
            st["msg"] = "补排失败：%s" % str(exc)[:150]
            log("补排失败: %s" % traceback.format_exc(limit=2))


def _prime_launcher():
    """启动后在后台把启动器路径认一遍（ComfyUI 正在跑时直接反查进程）。"""
    try:
        time.sleep(3)
        bat, src = find_launcher()
        if bat:
            log("启动器已定位（%s）：%s" % (src, bat))
    except Exception:
        pass


def main():
    log("=== BSAI 自动续排看护器启动 base=%s ===" % BASE)
    try:
        start_web()
    except OSError:
        log("端口 %d 已被占用（说明已有一个看护进程在跑），本进程退出以避免重复排队" % WEB_PORT)
        return
    st = read_json(STATE_FILE) or new_state()
    for k, v in new_state().items():
        st.setdefault(k, v)
    # 同步刷新启动器路径：整合包换盘/换版本后，清掉 state 里陈旧的旧路径，
    # HUD / 网页面板的输出目录推导才能拿到当前有效整合包。
    try:
        bat, src = find_launcher()
        if bat:
            st["launcher"] = bat
            st["launcher_src"] = src
    except Exception:
        pass
    st["status"] = "init"
    save(st)
    threading.Thread(target=_prime_launcher, daemon=True).start()
    start_ts = time.time()
    while True:
        try:
            tick(st)
            do_pending_actions(st)

            # 段内计时 & 当前动作
            if st["status"] == "running" and st.get("seg_start"):
                st["elapsed"] = int(time.time() - st["seg_start"])
            st["last_log"] = tail_line() or st.get("last_log", "")

            # ---- 按需退出判定 ----
            now = time.time()
            if _should_exit(st, now, start_ts):
                log("无续排任务，看护进程自动退出（释放后台资源；下次提交续排工作流会再拉起）")
                st["status"] = "exited"
                st["msg"] = "空闲退出"
                save(st)
                return
            save(st)
        except SystemExit:
            raise
        except Exception:
            log("tick 异常: %s" % traceback.format_exc(limit=3))
        time.sleep(POLL)


def _should_exit(st, now, start_ts):
    """按需模式：没有续排任务时看护子进程自行退出，不常驻后台。

    退出条件（任一命中即退）：
    - done：全部段跑完收工；
    - foreign：跑的是别的工作流，观察 FOREIGN_EXIT_DELAY 后退出；
    - 启动后一直 idle / waiting 断点但从没捕获到续排任务，超过 IDLE_EXIT_DELAY 退出。
    保留：running / queued / waiting / retrying / paused / offline / 续排断点待命。
    """
    status = str(st.get("status") or "")
    if status == "done":
        return True
    if status == "foreign":
        since = st.get("foreign_since") or now
        if now - float(since) >= FOREIGN_EXIT_DELAY:
            return True
        return False
    # 尚未捕获过任何续排段（pid/seed 都空）且处于空闲态 → 启动超时退出，
    # 避免被普通工作流误触发后一直空转。
    never_chain = not st.get("pid") and not st.get("queued_pid") and not st.get("seed")
    if never_chain and status in ("idle", "init", "waiting"):
        if now - start_ts >= IDLE_EXIT_DELAY:
            return True
    return False


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("看护器退出")
