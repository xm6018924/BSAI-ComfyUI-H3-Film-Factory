# BSAI 自动续排看护器 / BSAI Auto-Chain Watchdog

**独立外挂进程**：不改 ComfyUI 本体、不注册节点、不需要重启 ComfyUI。
配合 `A_MiniMaxH3AutoChainAll`（全段自动续排）节点使用，负责「段与段之间别断」和「断了能接上」。

Standalone sidecar process — does not modify ComfyUI itself, registers no nodes, needs no restart.

---

## 它解决什么

1. 每段跑完，续排节点没把下一段排进队列 → 看护器补排
2. 某段报错 → 45s / 150s 两次同段重试，连续失败则暂停并记住断点段号
3. ComfyUI 崩溃 / 重启 / 任务被吞 → 从断点那一整段重排
4. 队列空但还有断点 → 可选地自动接着渲（取决于「自动续渲」开关）

它同时提供一个深色状态牌窗口（画布右上角）和一个网页面板，显示正在跑第几段、本段用时、是否在正常续排。

---

## 快速开始

```bat
wscript.exe "C:\BSAI\bsai-autochain\start-watch.vbs"
```

`start-watch.vbs` 会先起 `watch.py`（隐藏窗口），3 秒后再起状态牌 `hud.ps1`。
也可以单独跑：

```powershell
& "C:\BSAI\ComfyUI-BSAI_pro_v43\python\python.exe" "C:\BSAI\bsai-autochain\watch.py"
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\BSAI\bsai-autochain\hud.ps1"
```

- 状态面板：<http://127.0.0.1:8787/>
- 开机自启：把指向 `start-watch.vbs` 的快捷方式放进
  `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup`

> **注意**：`hud.ps1` 含中文，必须保存为 **UTF-8 带 BOM**，否则 PowerShell 5.1 按 ANSI 解码会整片语法错误。
> `watch.py` 的端口占用守卫会让第二个实例直接退出，避免重复往队列里塞任务。

---

## 【自动续渲】开关（默认关闭）

状态牌第二行和网页面板上都有这个按钮，默认**关**。

| 场景 | 关（默认） | 开 |
|---|---|---|
| ComfyUI 没开（重启后） | 不启动，只在状态里提示 | 自动定位上次用的启动器 → 启动 ComfyUI → 就绪后打开界面 → 从断点段排队续渲 |
| 手动中断某段 | 暂停，等你点【继续】 | 15 秒后自动重跑这一段 |
| 段与段之间节点没排下一段 | 照旧补排（运行中兜底，不受开关影响） | 同左 |

【暂停】是总闸：暂停状态下一律不自动启动、不自动补排、不自动重试。

---

## 启动器定位（不写死盘符）

整合包换盘、换目录都能找到，按优先级：

1. 环境变量 `BSAI_COMFY_LAUNCHER`
2. `launcher.txt` 上次记录（路径失效自动作废）
3. **反查正在监听 8181 的进程**（psutil 取 cwd）→ 整合包根 → 挑启动器
4. **扫盘兜底**：各盘符往下两层找带 `ComfyUI\main.py` 的整合包，命中多个时按 `ComfyUI\user\comfyui_8181.log` 修改时间取最近跑过的

启动器挑选规则：脚本里必须含 `ComfyUI\main.py`；含 `--port 8181` 加分、文件名带 `8181` 加分、含 `--use-sage-attention` 加分。
启动时 cwd 设为启动器所在目录，所以 bat 里的 `.\python\python.exe`、`ComfyUI\main.py` 相对路径原样生效。

---

## 数据文件（同目录）

| 文件 | 作用 |
|---|---|
| `state.json` | 运行状态，给状态牌和网页面板读 |
| `prompt.json` | 缓存的任务图（API 格式），续排时就重放它 |
| `cmd.txt` | 控制指令：`pause` / `resume` / `auto_on` / `auto_off` / `auto_toggle`，消费后删除 |
| `launcher.txt` | 记住的启动器路径 |
| `watch.log` / `hud.log` | 日志 |

`cmd.txt` 用 **无 BOM 的 UTF-8** 写；读取端用 `utf-8-sig`，带 BOM 也能识别（PowerShell 5.1 的 `Set-Content -Encoding UTF8` 会加 BOM，这是历史坑）。

---

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `BSAI_COMFY_URL` | `http://127.0.0.1:8181` | ComfyUI 地址 |
| `BSAI_WATCH_PORT` | `8787` | 网页面板端口 |
| `BSAI_AUTO_LAUNCH_COMFY` | `1` | 是否允许自动启动 ComfyUI（0 关闭） |
| `BSAI_COMFY_LAUNCHER` | 空 | 强制指定启动器路径 |
| `BSAI_COMFY_LOG` | `...\ComfyUI\user\comfyui_8181.log` | 读取当前节点动作 |

---

## 状态值

`running` 运行中 / `queued` 已排队 / `waiting` 等待续排 / `retrying` 重试中 /
`paused` 已暂停 / `done` 全部完成 / `offline` 离线 / `idle` 空闲 /
`foreign` 当前是别的工作流，看护器不介入 / `init` 启动中

只对含 `A_MiniMaxH3AutoChainAll` 节点的工作流生效，其他工作流一律 `foreign` 不干预。

---

## 自检

```powershell
& "<整合包>\python\python.exe" selfcheck.py
```

覆盖：补排、宽限期内不动、同段重试、暂停不动作、首次失败转重试、上限后暂停并记段号、跑完收工、识别 seed 节点。
