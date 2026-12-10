# BSAI 电影工厂内置 · 自动续排看护器（bsai_autochain）

随 **BSAI-ComfyUI-H3-Film-Factory** 插件一起发布。代码全部位于本插件包内，
相对路径解析，**不再依赖任何外挂目录**；插件升级即同步看护器代码。

## 形态：子进程托管（按需懒拉起，不常驻）

- 看护主体 `watchdog.py` 由插件托管层 `../autochain_host.py` 作为**独立后台子进程**拉起；
- **默认不再常驻**：插件加载后不起守护线程、不预拉起子进程；只有提交含
  `A_MiniMaxH3AutoChainAll` 续排节点的工作流时，才通过 `/prompt` 钩子懒拉起看护；
- 看护进程在没有续排任务时自行退出：跑别的工作流(`foreign`)短暂观察后退出、
  全部段跑完(`done`)收工退出、启动后一直没等到续排任务超时退出；
  续排运行中 / 排队 / 等待续排 / 重试 / 暂停断点期间保留待命；
- 保留 ComfyUI 崩溃 / 被杀后的断点兜底与自动拉起 8181 的能力（需【自动续渲】开启）；
- 内置控制节点与 `/bsai/autochain/launch` 路由仍可手动强制拉起看护；
- ComfyUI 未启动时的独立兜底入口是 `resources/start-watch.vbs`（开机自启快捷方式指向它）。

## 目录布局

| 路径 | 作用 |
|---|---|
| `watchdog.py` | 看护主体：队列/历史监视、段间补排、同段重试、断点续排、状态面板(8787)、HUD 拉起 |
| `selfcheck.py` | 离线状态机自检（补排/宽限/重试/暂停/转重试/上限暂停/收工/识别 seed） |
| `resources/hud.ps1` | 画布右上角悬浮状态牌（UTF-8 带 BOM） |
| `resources/toast.ps1` | 托盘气泡提示 |
| `resources/start-watch.vbs` | 独立兜底启动器：相对定位内嵌 Python 与 watchdog.py |
| `../autochain_host.py` | 托管层：单实例守卫、健康检查、指令下发、`/bsai/autochain/*` 路由、内置控制节点 |

## 运行时数据（不随插件提交）

数据目录解析优先级：环境变量 `BSAI_AUTOCHAIN_DATA_DIR` →
`<ComfyUI 根>/user/bsai_autochain` → 包内 `runtime_data/`（兜底）。

| 文件 | 作用 |
|---|---|
| `state.json` | 运行状态，给状态牌 / 网页面板 / 内置节点读 |
| `prompt.json` | 缓存的任务图（API 格式），续排时重放 |
| `cmd.txt` | 控制指令：`pause` / `resume` / `auto_on` / `auto_off` / `auto_toggle`，消费后删除 |
| `launcher.txt` | 记住的启动器路径 |
| `watch.log` / `hud.log` | 日志 |
| `hud.off` | 状态牌手动退出标记 |

## 内置节点

`BSAI_AutoChainWatchdog`（显示名「BSAI 续排看护（内置）」）：

- 触发时确认看护常驻，可下发 `none / pause / resume / auto_toggle / auto_on / auto_off`；
- 回显当前段状态：`[在线/离线] 状态 | 段 seed/total | 说明`。

## HTTP 路由（托管层注册到 ComfyUI server）

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/bsai/autochain/status` | 聚合看护状态 + 托管层信息 |
| POST | `/bsai/autochain/command` | 下发指令（body `{"action": "..."}`） |
| POST | `/bsai/autochain/launch` | 强制重新拉起看护子进程 |

看护自带面板：`http://127.0.0.1:8787/`。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `BSAI_AUTOCHAIN_DATA_DIR` | 自动解析 | 运行时数据目录 |
| `BSAI_COMFY_URL` | `http://127.0.0.1:8181` | ComfyUI 地址 |
| `BSAI_WATCH_PORT` | `8787` | 看护面板端口 |
| `BSAI_COMFY_LAUNCHER` | 空 | 强制指定启动器路径 |
| `BSAI_COMFY_LOG` | 自动解析 | 读取当前节点动作的日志 |
| `BSAI_AUTOCHAIN_DISABLE` | 空 | `1/true/yes` 关闭按需拉起（控制节点/路由手动拉起仍可用） |
| `BSAI_AUTOCHAIN_IDLE_EXIT` | `120` | 启动后一直没等到续排任务，多少秒后看护自行退出 |
| `BSAI_AUTOCHAIN_FOREIGN_EXIT` | `12` | 跑别的工作流(foreign)多少秒后看护自行退出 |

## 离线自检

```powershell
& "<整合包>\python\python.exe" -c "import sys; sys.path.insert(0, r'<插件根>'); import bsai_autochain.selfcheck"
```

覆盖：补排、宽限期内不动、同段重试、暂停不动作、首次失败转重试、上限后暂停并记段号、跑完收工、识别 seed 节点。

## 状态值

`running` 运行中 · `queued` 已排队 · `waiting` 等待续排 · `retrying` 重试中 ·
`paused` 已暂停 · `done` 全部完成 · `offline` 离线 · `idle` 空闲 ·
`foreign` 别的工作流 · `init` 启动中。

只对含 `A_MiniMaxH3AutoChainAll` 节点的工作流生效，其它工作流一律 `foreign` 不干预。
