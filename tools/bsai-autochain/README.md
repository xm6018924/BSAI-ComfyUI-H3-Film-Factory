# BSAI 自动续排看护器 / BSAI Auto-Chain Watchdog

**独立外挂进程**：不改 ComfyUI 本体、不注册节点、不需要重启 ComfyUI。
配合 `A_MiniMaxH3AutoChainAll`（全段自动续排）节点使用，负责「段与段之间别断」和「断了能接上」。

Standalone sidecar process — does not modify ComfyUI itself, registers no nodes, needs no ComfyUI restart.
Works alongside the `A_MiniMaxH3AutoChainAll` node: keeps segments chained, and picks up where it stopped.

---

## 它解决什么 / What It Solves

1. 每段跑完，续排节点没把下一段排进队列 → 看护器补排
2. 某段报错 → 45s / 150s 两次同段重试，连续失败则暂停并记住断点段号
3. ComfyUI 崩溃 / 重启 / 任务被吞 → 从断点那一整段重排
4. 队列空但还有断点 → 可选地自动接着渲（取决于「自动续渲」开关）

1. Segment finished but the chain node did not queue the next one → the watchdog queues it.
2. A segment errors → retry the same segment after 45s, then 150s; after repeated failures it pauses and remembers the breakpoint.
3. ComfyUI crashed / restarted / the job vanished → re-queue the whole segment from the breakpoint.
4. Queue is empty but a breakpoint exists → optionally resume automatically (governed by the Auto-Resume switch).

它同时提供一个深色状态牌窗口（画布右上角）和一个网页面板，显示正在跑第几段、本段用时、是否在正常续排。
It also provides a dark floating status HUD (top-right of the canvas) and a web panel showing the current segment, elapsed time and whether chaining is healthy.

---

## 快速开始 / Quick Start

```bat
wscript.exe "C:\BSAI\bsai-autochain\start-watch.vbs"
```

`start-watch.vbs` 会先起 `watch.py`（隐藏窗口），3 秒后再起状态牌 `hud.ps1`。
The VBS starts `watch.py` (hidden console), waits 3 s, then starts the HUD `hud.ps1`.

也可以单独跑 / Run them separately:

```powershell
& "C:\BSAI\ComfyUI-BSAI_pro_v43\python\python.exe" "C:\BSAI\bsai-autochain\watch.py"
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\BSAI\bsai-autochain\hud.ps1"
```

- 状态面板 / Web panel: <http://127.0.0.1:8787/>
- 开机自启 / Autostart: 把指向 `start-watch.vbs` 的快捷方式放进
  `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup`
  (put a shortcut to `start-watch.vbs` into the Startup folder)

> **注意 / Note**：`hud.ps1` 含中文，必须保存为 **UTF-8 带 BOM**，否则 PowerShell 5.1 按 ANSI 解码会整片语法错误。
> `hud.ps1` contains Chinese text and must be saved as **UTF-8 with BOM**, otherwise PowerShell 5.1 parses it as ANSI and fails.
> `watch.py` 的端口占用守卫会让第二个实例直接退出，避免重复往队列里塞任务。
> A port guard makes a second `watch.py` instance exit immediately, so the queue never gets duplicate jobs.

---

# 按钮功能详解 / Button Reference

状态牌（悬浮窗）和网页面板上的每个按钮，作用完全一致——它们都是通过同一条指令通道
（向 `cmd.txt` 写入 `pause` / `resume` / `auto_on` / `auto_off`）通知看护进程，看护进程每 3 秒消费一次。
Every button on the floating HUD and on the web panel behaves identically — they all talk to the watchdog through the
same channel (writing `pause` / `resume` / `auto_on` / `auto_off` into `cmd.txt`), which the watchdog consumes every 3 seconds.

## 状态牌布局 / HUD Layout

```
┌──────────────────────────────────────────┐
│ 第 9 / 21 段 · 运行中                     │  ← 段号 / 总段数 / 状态（颜色随状态变化）
│ 本段 07:10 · 已完成 8/21 段 · 1 秒前刷新   │  ← 本段计时 / 进度 / 心跳
│ 第 9 段运行中                             │  ← 状态说明（暂停原因、重试倒计时等）
│ [H3 Extender] 系统字体清单: 534 个         │  ← ComfyUI 日志最后一行（当前节点动作）
│ [继续续排] [暂停] [输出目录] [收起] [退出]  │
│ [自动续渲：关]                            │  ← 第二行，默认灰色=关，绿色=开
└──────────────────────────────────────────┘
```

---

## 1. 【自动续渲：开 / 关】 Auto-Resume (toggle) — 默认关闭 / OFF by default

**中文**

- **作用**：控制“被动恢复”能力。开着的时候，手动中断、ComfyUI 崩溃、电脑重启，看护器都会主动把渲染接上；关着的时候一律不插手。
- **点击 关 → 开**：
  - 写 `auto_on`，状态变绿显示“自动续渲：开”，托盘弹出气泡「自动续渲已开启」。
  - 同时解除暂停（`paused=false`）、清零重试计数。
  - 若此刻队列是**空**的、且已有断点（至少完成过 1 段），**立刻**从断点段补排一次，不用等下一次出事。
  - 若此刻有任务在跑，就只是把开关打开，等下一次中断/崩溃/重启时生效。
- **点击 开 → 关**：
  - 写 `auto_off`，按钮变灰，气泡「自动续渲已关闭」。
  - 只关掉“重启/中断后自动拉起”的能力；**正在跑的段不受影响**，当前会话内的段间补排、段失败重试照旧（那是运行中的兜底，不是被动恢复）。
- **持久化**：开关写在 `state.json` 的 `auto_resume` 字段，重启电脑后保持上次的选择，不会自己跳回默认值。
- **典型用法**：白天守着电脑手动调参 → 关；晚上挂机出片 → 开。

**English**

- **What it does**: governs passive recovery. When ON, a manual interrupt, a ComfyUI crash or a machine reboot will be recovered automatically; when OFF the watchdog never interferes.
- **OFF → ON**: writes `auto_on`; the button turns green (“自动续渲：开”) and a tray balloon confirms. It also clears the pause flag and the retry counter. If the queue is **empty** and a breakpoint exists (at least one segment finished), it immediately queues the breakpoint segment. If something is already running, the switch simply arms itself for the next interrupt/crash/reboot.
- **ON → OFF**: writes `auto_off`; the button turns grey. Only passive recovery is disabled — the running segment is untouched, and in-session chaining/retries continue as before.
- **Persistence**: stored as `auto_resume` in `state.json`, so it survives a reboot.
- **Typical use**: OFF while you are at the machine tuning parameters; ON for overnight unattended renders.

---

## 2. 【继续续排】 Resume from Breakpoint

**中文**

- **作用**：手动从断点接上渲染，不依赖自动续渲开关。
- **点击后**：写 `resume` → 解除暂停、清零重试 → 按下面的规则算出该跑哪一段并排队。
- **断点怎么算**（`resume_target`）：
  - 上一段**没跑完**（`已完成段数 < 当前段号`，比如停在第 9 段、只完成 8 段）→ **重跑第 9 段**；
  - 上一段**已经跑完** → 跑下一段（`next`）。
  这样不会出现“跳过没跑完的那一段”。
- **四种结果**：
  - 成功 → 状态变「已排队」→「运行中」，日志写 `手动续排 seed=N`；
  - 队列里已经有任务 → 不重复排队，提示「队列里已有任务，等它跑完再续」；
  - 全部段已完成 → 提示「已全部完成，无可续排」；
  - 排队失败（比如 ComfyUI 没开）→ 状态转「已暂停」并显示失败原因。
- **什么时候用**：自动续渲关着、但你就是想现在接着跑；或者看护器暂停后你想手动恢复。
- **可点条件**：只有状态是「已暂停 / 空闲 / 重试中」时按钮才亮；「运行中 / 已排队」时是灰的，防止重复排队。

**English**

- **What it does**: manually continues from the breakpoint, independent of the Auto-Resume switch.
- **On click**: writes `resume` → clears pause and retries → computes the target segment and queues it.
- **Enabled only** when the state is paused, idle or retrying; greyed out while running/queued to prevent duplicate jobs.
- **Breakpoint rule** (`resume_target`): if the last segment did **not** finish (`done < seed`, e.g. stopped at segment 9 with 8 done) it **re-runs segment 9**; if it **did** finish, it queues `next`. A half-finished segment is never skipped.
- **Outcomes**: queued → `queued` → `running` (log `手动续排 seed=N`); queue already busy → no duplicate job, message “queue already has a job”; all segments done → “nothing to resume”; enqueue failure (ComfyUI down) → state becomes `paused` with the reason.

---

## 3. 【暂停】 Pause — 总闸 / master stop

**中文**

- **作用**：停掉看护器的所有主动动作。
- **点击后**：写 `pause`，状态变红「已暂停」，日志 `收到暂停指令`。
- **暂停期间不做**：自动补排下一段、段失败自动重试、自动启动 ComfyUI、断点自动续渲。
- **暂停不会做**：不会中断正在跑的任务（要真停请在 ComfyUI 里点取消）；也不会阻止工作流内部的 `A_MiniMaxH3AutoChainAll` 节点自己把下一段排进队列——那是 ComfyUI 内部行为，看护器管不到。
- **解除方式**：点【继续续排】，或把【自动续渲】打开。

**English**

- **What it does**: stops every active intervention of the watchdog.
- **On click**: writes `pause`; the HUD turns red (“已暂停”); log line `收到暂停指令`.
- **While paused it will not**: queue the next segment, retry a failed segment, launch ComfyUI, or auto-resume from a breakpoint.
- **It will not**: abort the job that is currently running (cancel it in ComfyUI if you really want to stop), nor prevent the workflow's own `A_MiniMaxH3AutoChainAll` node from queuing the next segment — that happens inside ComfyUI and is outside the watchdog's control.
- **To release**: click **继续续排** or switch **自动续渲** on.

---

## 4. 【输出目录】 Open Output Folder

**中文**

- **作用**：用资源管理器打开出片目录。
- **路径怎么来**：`<定位到的启动器所在目录>\ComfyUI\output\BSAI-MV`。整合包换盘、换目录后依然指向正确位置。
- **兜底**：如果算出来的目录不存在、而默认路径存在，就退回到默认路径；两者都不存在则什么也不发生（不弹错误框）。
- **注意**：这里只负责“打开文件夹”，不负责生成；段还没输出完时目录可能是空的或只有前几段。

**English**

- **What it does**: opens the render output folder in Explorer.
- **Path**: `<folder of the resolved launcher>\ComfyUI\output\BSAI-MV`, so it follows the package if you move it to another drive.
- **Fallback**: if the computed folder is missing but the default path exists, the default is used; if neither exists, nothing happens (no error dialog).
- **Note**: it only opens the folder; unfinished segments simply are not there yet.

---

## 5. 【收起】 Collapse

**中文**

- **作用**：把状态牌窗口隐藏，**不退出**、**不停止看护**。
- **点击后**：窗口消失，托盘图标还在；看护逻辑、计时、日志全部继续。
- **恢复**：双击托盘图标（任务栏右下角），窗口重新出现并置顶。
- **什么时候用**：想看清画布又不希望窗口挡着，但还要保留状态提醒。

**English**

- **What it does**: hides the HUD window **without** quitting or stopping the watchdog.
- **On click**: the window disappears, the tray icon stays, monitoring/timing/logging continue.
- **Restore**: double-click the tray icon (notification area).
- **When to use**: when the window covers the canvas but you still want the tray presence.

---

## 6. 【退出】 Quit

**中文**

- **作用**：只关掉**状态牌**，不关看护进程。
- **点击后**：隐藏托盘图标、停止刷新计时器、窗口关闭；`watch.py` 仍在后台监控队列，续排/重试/自动续渲照常工作，只是你看不到状态。
- **重新打开**：双击 `start-watch.vbs`，或直接运行 `hud.ps1`；已有实例在跑时，新实例会自己退出（单实例守卫）。
- **v2.146 起：手动退出后就闭嘴**。点【退出】（或直接关窗口）会写一个标记文件 `hud.off`；此后无论重启 Excel 以外的任何东西——包括重新双击 `start-watch.vbs`、开机自启——状态牌都**不再自动弹出**（启动时看到 `hud.off` 直接静默退出，`hud.log` 里留一行记录）。
- **恢复条件**：下一次**运行工作流**（队列里出现新的续排任务，`watch.py` 检测到状态从 空闲/完成/离线 → 运行中）时，`watch.py` 会删掉 `hud.off` 并把状态牌重新拉起一次；段与段之间的自动续排**不会**反复弹。
- **想手动叫回来**：删掉 `C:\BSAI\bsai-autochain\hud.off`，再双击 `start-watch.vbs`。
- **注意**：**不会**停止渲染，也**不会**停掉看护逻辑。要真正停手请用【暂停】或直接结束 `watch.py` 进程。

**English**

- **What it does**: quits only the **HUD**, not the watchdog.
- **On click**: tray icon removed, refresh timer stopped, window closed; `watch.py` keeps monitoring in the background, so chaining/retries/auto-resume still work — you just lose the display.
- **Reopen**: run `start-watch.vbs`, or `hud.ps1` directly; a single-instance guard makes a duplicate exit immediately.
- **Since v2.146 — quitting is remembered**: clicking **Quit** (or closing the window) drops a marker file `hud.off`. From then on the HUD will not auto-appear again — not on `start-watch.vbs`, not on login autostart; a start attempt sees `hud.off` and exits silently (one line in `hud.log`).
- **It comes back once** when the next **workflow run** starts: `watch.py` notices the transition idle/done/offline → running, deletes `hud.off` and relaunches the HUD a single time. Chained continuation between segments does **not** re-pop it.
- **Bring it back manually**: delete `C:\BSAI\bsai-autochain\hud.off`, then run `start-watch.vbs`.
- **Note**: it does **not** stop rendering or the watchdog. Use **Pause** (or kill `watch.py`) to actually stop.

---

## 网页面板 / Web Panel

`http://127.0.0.1:8787/`，每 1.5 秒自动刷新，标签页标题同步显示「第 N/M 段 + 本段用时」，暂停时标题带 ⚠。
Refreshes every 1.5 s; the tab title mirrors “segment N/M + elapsed”, prefixed with ⚠ when paused.

| 按钮 / Button | 等价指令 / Command | 说明 / Notes |
|---|---|---|
| 自动续渲 / Auto-Resume | `auto_toggle` | 与状态牌开关同一逻辑；按钮变绿表示开 / same logic as the HUD toggle |
| 继续 / 从断点续排 / Resume | `resume` | 同【继续续排】/ same as Resume |
| 暂停自动续排 / Pause | `pause` | 同【暂停】/ same as Pause |
| 打开输出目录 / Open Output | `file:///` 链接 | 浏览器打开本地输出目录 / opens the folder via browser |

面板下方还有一行提示：`看护进程正常运行 · 最后更新 N 秒前`；超过 20 秒没更新会变成红字“看护进程 X 秒没有更新，可能已退出”。
Below the buttons a health line shows how long ago `state.json` was updated; over 20 s it turns red, meaning `watch.py` probably died.

---

## 自动续渲 开关语义 / Auto-Resume Semantics

| 场景 / Scenario | 关（默认）/ OFF (default) | 开 / ON |
|---|---|---|
| ComfyUI 没开（重启后）/ ComfyUI not running after reboot | 不启动，只在状态里提示 / not launched, message only | 自动定位上次的启动器 → 启动 ComfyUI → 就绪后打开界面 → 从断点段排队 / resolve launcher → start ComfyUI → open UI → queue breakpoint segment |
| 手动中断某段 / manual interrupt | 暂停，等你点继续 / paused until you resume | 15 秒后自动重跑这一段 / re-runs that segment after 15 s |
| 段间没排下一段 / node didn't queue next | 照旧补排（运行中兜底，不受开关影响）/ still queues (in-session safety net) | 同左 / same |

【暂停】是总闸：暂停状态下一律不自动启动、不自动补排、不自动重试。
**Pause** is the master stop: nothing is launched, queued or retried while paused.

---

## 启动器定位 / Launcher Resolution（不写死盘符 / no hard-coded drive）

整合包换盘、换目录都能找到，按优先级 / resolved in this order:

1. 环境变量 `BSAI_COMFY_LAUNCHER` / environment variable
2. `launcher.txt` 上次记录（路径失效自动作废）/ last recorded path, discarded if missing
3. **反查正在监听 8181 的进程**（psutil 取 cwd）→ 整合包根 → 挑启动器 / reverse-lookup the process listening on 8181, use its cwd
4. **扫盘兜底**：各盘符往下两层找带 `ComfyUI\main.py` 的整合包，命中多个时按 `ComfyUI\user\comfyui_8181.log` 修改时间取最近跑过的 / scan every drive two levels deep; if several packages match, take the one whose log was touched most recently

启动器挑选规则 / selection scoring：脚本里必须含 `ComfyUI\main.py`；含 `--port 8181` 加分、文件名带 `8181` 加分、含 `--use-sage-attention` 加分。
启动时 cwd 设为启动器所在目录，所以 bat 里的 `.\python\python.exe`、`ComfyUI\main.py` 相对路径原样生效。
The launcher is started with its own folder as cwd, so relative paths inside the .bat keep working.

---

## 数据文件 / Data Files（同目录 / same folder）

| 文件 / File | 作用 / Purpose |
|---|---|
| `state.json` | 运行状态，给状态牌和网页面板读 / runtime state for HUD and web panel |
| `prompt.json` | 缓存的任务图（API 格式），续排时重放 / cached API prompt, replayed on resume |
| `cmd.txt` | 控制指令：`pause` / `resume` / `auto_on` / `auto_off` / `auto_toggle`，消费后删除 / consumed then deleted |
| `launcher.txt` | 记住的启动器路径 / remembered launcher path |
| `watch.log` / `hud.log` | 日志 / logs |

`cmd.txt` 用 **无 BOM 的 UTF-8** 写；读取端用 `utf-8-sig`，带 BOM 也能识别（PowerShell 5.1 的 `Set-Content -Encoding UTF8` 会加 BOM，这是历史坑）。
`cmd.txt` is written as **UTF-8 without BOM**; the reader uses `utf-8-sig` so a BOM still parses (PowerShell 5.1 adds one, a historical pitfall).

---

## 环境变量 / Environment Variables

| 变量 / Variable | 默认 / Default | 说明 / Description |
|---|---|---|
| `BSAI_COMFY_URL` | `http://127.0.0.1:8181` | ComfyUI 地址 / ComfyUI base URL |
| `BSAI_WATCH_PORT` | `8787` | 网页面板端口 / web panel port |
| `BSAI_AUTO_LAUNCH_COMFY` | `1` | 是否允许自动启动 ComfyUI（0 关闭）/ allow launching ComfyUI |
| `BSAI_COMFY_LAUNCHER` | 空 / empty | 强制指定启动器路径 / force a launcher path |
| `BSAI_COMFY_LOG` | `...\ComfyUI\user\comfyui_8181.log` | 读取当前节点动作 / source of the “current action” line |

---

## 状态值 / State Values

`running` 运行中 / running · `queued` 已排队 / queued · `waiting` 等待续排 / waiting for chain ·
`retrying` 重试中 / retrying · `paused` 已暂停 / paused · `done` 全部完成 / all done ·
`offline` 离线 / offline · `idle` 空闲 / idle · `foreign` 别的工作流 / other workflow · `init` 启动中 / starting

只对含 `A_MiniMaxH3AutoChainAll` 节点的工作流生效，其他工作流一律 `foreign` 不干预。
Only workflows containing `A_MiniMaxH3AutoChainAll` are handled; anything else is `foreign` and left alone.

---

## 自检 / Self-check

```powershell
& "<整合包>\python\python.exe" selfcheck.py
```

覆盖 / covers：补排 / top-up queueing、宽限期内不动 / grace period、同段重试 / same-segment retry、暂停不动作 / paused no-op、首次失败转重试 / first failure → retrying、上限后暂停并记段号 / pause after max retries with breakpoint、跑完收工 / done、识别 seed 节点 / seed node detection.
