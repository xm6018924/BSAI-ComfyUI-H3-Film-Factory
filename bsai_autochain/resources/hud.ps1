# BSAI 电影工厂内置 · 自动续排悬浮状态牌
# 读取看护进程的 state.json，实时显示段号 / 本段计时 / 是否正常续排。
# 数据目录由看护进程通过 -DataDir 传入；缺省按环境变量，再按插件相对路径反推。
param([string]$DataDir = '')
if (-not $DataDir) { $DataDir = $env:BSAI_AUTOCHAIN_DATA_DIR }
if (-not $DataDir) {
  # resources -> bsai_autochain -> 插件 -> custom_nodes -> ComfyUI 根
  $comfyRoot = Join-Path $PSScriptRoot '..\..\..'
  $DataDir = Join-Path $comfyRoot 'user\bsai_autochain'
}
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

Add-Type @'
using System;
using System.Runtime.InteropServices;
public class HudWin {
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
}
'@

function Resolve-OutDir {
  # 输出目录跟着整合包走，不写死版本/盘符：
  # 1) state.json 里看护进程定位到的启动器 -> 其父目录拼 output\BSAI-MV
  try {
    if (Test-Path -LiteralPath $StateFile) {
      $raw = Get-Content -LiteralPath $StateFile -Raw -Encoding UTF8 -ErrorAction Stop
      $st = $raw | ConvertFrom-Json
      if ($st -and $st.launcher) {
        $p = Join-Path (Split-Path -Parent ([string]$st.launcher)) 'ComfyUI\output\BSAI-MV'
        if (Test-Path -LiteralPath $p) { return $p }
      }
    }
  } catch {}
  # 1b) 插件所在整合包相对路径：resources 上 4 级 = ComfyUI 根
  try {
    $comfy = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..') -ErrorAction Stop).Path
    # 只要当前整合包还在就直接用它，不再要求 output\BSAI-MV 已经生成，
    # 避免回落到下面"扫 C:\BSAI 取版本号最大的包"从而指到别的整合包
    if (Test-Path -LiteralPath $comfy) { return (Join-Path $comfy 'output\BSAI-MV') }
  } catch {}
  # 2) 扫 C:\BSAI 及其它固定盘两层，取含 ComfyUI\main.py 且版本号最大的包
  $roots = @('C:\BSAI')
  foreach ($d in 'D:\','E:\','F:\','G:\','H:\') { if (Test-Path -LiteralPath $d) { $roots += $d } }
  foreach ($root in $roots) {
    $dirs = @(Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue)
    foreach ($sub in @($dirs)) { $dirs += @(Get-ChildItem -LiteralPath $sub.FullName -Directory -ErrorAction SilentlyContinue) }
    $best = $null; $bestVer = -1
    foreach ($dir in $dirs) {
      if (-not (Test-Path -LiteralPath (Join-Path $dir.FullName 'ComfyUI\main.py'))) { continue }
      $ver = 0
      if ($dir.Name -match 'pro_v(\d+)') { $ver = [int]$Matches[1] }
      if ($ver -gt $bestVer) { $bestVer = $ver; $best = $dir.FullName }
    }
    if ($best) {
      $p = Join-Path $best 'ComfyUI\output\BSAI-MV'
      if (Test-Path -LiteralPath $p) { return $p }
    }
  }
  return ''
}

$StateFile = Join-Path $DataDir 'state.json'
$CmdFile   = Join-Path $DataDir 'cmd.txt'
$LogFile   = Join-Path $DataDir 'hud.log'
$OffFile   = Join-Path $DataDir 'hud.off'      # 手动退出标记
# 输出目录兜底路径：不写死整合包版本/盘符，运行时扫描解析（见 Resolve-OutDir）
$OutDir    = Resolve-OutDir

function WLog([string]$m) {
  try { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content -LiteralPath $LogFile -Encoding UTF8 } catch {}
}

function Get-State {
  try {
    $raw = Get-Content -LiteralPath $StateFile -Raw -Encoding UTF8 -ErrorAction Stop
    if (-not $raw) { return $null }
    return $raw | ConvertFrom-Json
  } catch { return $null }
}

function Set-Off([string]$why) {
  try {
    [System.IO.File]::WriteAllText($OffFile, ((Get-Date).ToString('o') + ' ' + $why), (New-Object System.Text.UTF8Encoding($false)))
    WLog "写入 hud.off($why)：手动退出后不再自动弹出，下次跑工作流才恢复"
  } catch { WLog "写 hud.off 失败: $why" }
}

function Send-Cmd([string]$c) {
  # 必须写成无 BOM 的 UTF-8；PowerShell 5.1 的 Set-Content -Encoding UTF8 会加 BOM，
  # 看护进程读到的是 "\ufeffresume"，指令会被当成未知指令丢掉，点了没反应。
  try {
    [System.IO.File]::WriteAllText($CmdFile, $c, (New-Object System.Text.UTF8Encoding($false)))
    WLog "发送指令: $c"
  } catch { WLog "写指令失败: $c" }
}

# 单实例：已经有状态牌在跑就不重复开
$others = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -like '*hud.ps1*' -and $_.ProcessId -ne $PID }
if ($others) { WLog '已有状态牌在运行，本次退出'; return }

# v2.146: 上次是手动退出的 -> 本次启动不弹出。
# 由 watch.py 在「检测到新一轮工作流开始」时删掉标记并重新拉起，其它时候保持安静。
if (Test-Path -LiteralPath $OffFile) {
  WLog '检测到 hud.off(上次手动退出)，本次不自动弹出'
  return
}

# ---------- 托盘气泡 ----------
$notify = New-Object System.Windows.Forms.NotifyIcon
$notify.Icon = [System.Drawing.SystemIcons]::Information
$notify.Text = 'BSAI 续排看护'
$notify.Visible = $true

function Balloon([string]$title, [string]$text, [string]$kind = 'Info') {
  try {
    $icon = [System.Windows.Forms.ToolTipIcon]::Info
    if ($kind -eq 'Warning') { $icon = [System.Windows.Forms.ToolTipIcon]::Warning }
    $notify.ShowBalloonTip(5000, $title, $text, $icon)
  } catch {}
}

# ---------- 窗体 ----------
$dark   = [System.Drawing.Color]::FromArgb(26, 28, 33)
$txt    = [System.Drawing.Color]::FromArgb(232, 235, 240)
$dim    = [System.Drawing.Color]::FromArgb(150, 158, 170)
$green  = [System.Drawing.Color]::FromArgb(74, 222, 128)
$amber  = [System.Drawing.Color]::FromArgb(251, 191, 36)
$orange = [System.Drawing.Color]::FromArgb(251, 146, 60)
$red    = [System.Drawing.Color]::FromArgb(248, 113, 113)
$blue   = [System.Drawing.Color]::FromArgb(96, 165, 250)
$grey   = [System.Drawing.Color]::FromArgb(156, 163, 175)

$form = New-Object System.Windows.Forms.Form
$form.Text = 'BSAI 续排看护'
$form.ClientSize = New-Object System.Drawing.Size(340, 186)
$form.FormBorderStyle = 'FixedToolWindow'
$form.ShowInTaskbar = $false
$form.TopMost = $true
$form.BackColor = $dark
$form.ForeColor = $txt
$form.StartPosition = 'Manual'

$screen = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$form.Location = New-Object System.Drawing.Point(($screen.Right - $form.Width - 18), ($screen.Top + 66))

$lblSeg = New-Object System.Windows.Forms.Label
$lblSeg.AutoSize = $false
$lblSeg.SetBounds(14, 8, 312, 32)
$lblSeg.Font = New-Object System.Drawing.Font('Microsoft YaHei UI', 15, [System.Drawing.FontStyle]::Bold)
$lblSeg.ForeColor = $txt
$lblSeg.BackColor = [System.Drawing.Color]::Transparent

$lblTime = New-Object System.Windows.Forms.Label
$lblTime.AutoSize = $false
$lblTime.SetBounds(15, 44, 312, 20)
$lblTime.Font = New-Object System.Drawing.Font('Microsoft YaHei UI', 9)
$lblTime.ForeColor = $dim
$lblTime.BackColor = [System.Drawing.Color]::Transparent

$lblMsg = New-Object System.Windows.Forms.Label
$lblMsg.AutoSize = $false
$lblMsg.SetBounds(15, 66, 312, 34)
$lblMsg.Font = New-Object System.Drawing.Font('Microsoft YaHei UI', 9)
$lblMsg.ForeColor = $txt
$lblMsg.BackColor = [System.Drawing.Color]::Transparent

$lblLog = New-Object System.Windows.Forms.Label
$lblLog.AutoSize = $false
$lblLog.SetBounds(15, 100, 312, 16)
$lblLog.Font = New-Object System.Drawing.Font('Consolas', 7.5)
$lblLog.ForeColor = $dim
$lblLog.BackColor = [System.Drawing.Color]::Transparent
$lblLog.AutoEllipsis = $true

$mkBtn = {
  param($text, $x, $y, $w, $bg)
  $b = New-Object System.Windows.Forms.Button
  $b.Text = $text
  $b.SetBounds($x, $y, $w, 26)
  $b.FlatStyle = 'Flat'
  $b.FlatAppearance.BorderSize = 0
  $b.BackColor = $bg
  $b.ForeColor = [System.Drawing.Color]::White
  $b.Font = New-Object System.Drawing.Font('Microsoft YaHei UI', 8.5)
  return $b
}

$btnResume = & $mkBtn '继续续排'   14 118 74 ([System.Drawing.Color]::FromArgb(37, 99, 60))
$btnPause  = & $mkBtn '暂停'       92 118 54 ([System.Drawing.Color]::FromArgb(70, 74, 82))
$btnOut    = & $mkBtn '输出目录'  150 118 66 ([System.Drawing.Color]::FromArgb(52, 58, 68))
$btnHide   = & $mkBtn '收起'      220 118 50 ([System.Drawing.Color]::FromArgb(52, 58, 68))
$btnQuit   = & $mkBtn '退出'      274 118 52 ([System.Drawing.Color]::FromArgb(88, 44, 44))
$btnAuto   = & $mkBtn '自动续渲：关' 14 152 120 ([System.Drawing.Color]::FromArgb(52, 58, 68))

$btnResume.Add_Click({ Send-Cmd 'resume'; Balloon '已请求续排' '看护器会从断点段接着排队' })
$btnAuto.Add_Click({
  $st = Get-State
  $on = $false
  if ($st -and $st.PSObject.Properties.Name -contains 'auto_resume') { $on = [bool]$st.auto_resume }
  if ($on) {
    Send-Cmd 'auto_off'
    Balloon '自动续渲已关闭' '中断 / 崩溃 / 重启后不会自动启动 ComfyUI，也不会自动续渲'
  } else {
    Send-Cmd 'auto_on'
    Balloon '自动续渲已开启' '中断 / 崩溃 / 重启后会自动启动 ComfyUI 并从断点续渲'
  }
})
$btnPause.Add_Click({  Send-Cmd 'pause';  Balloon '已暂停' '不会再自动补排或重试' })
$btnOut.Add_Click({
  # 输出目录跟着整合包走：优先看护进程定位到的启动器目录，失效再扫描兜底
  $dir = ''
  try {
    $st = Get-State
    if ($st -and $st.launcher) { $dir = Join-Path (Split-Path -Parent ([string]$st.launcher)) 'ComfyUI\output\BSAI-MV' }
  } catch {}
  if (-not (Test-Path -LiteralPath $dir)) { $dir = Resolve-OutDir }
  if ($dir -and (Test-Path -LiteralPath $dir)) { try { Start-Process explorer.exe $dir } catch {} }
})
$btnHide.Add_Click({   $form.Hide() })
$btnQuit.Add_Click({   Set-Off 'btn-quit'; $notify.Visible = $false; [System.Windows.Forms.Application]::Exit() })

$form.Controls.AddRange(@($lblSeg, $lblTime, $lblMsg, $lblLog, $btnResume, $btnPause, $btnOut, $btnHide, $btnQuit, $btnAuto))

$names = @{
  running='运行中'; queued='已排队'; waiting='等待续排'; retrying='重试中'
  paused='已暂停'; done='全部完成'; offline='离线'; idle='空闲'; foreign='别的任务'; init='启动中'
}
$colorOf = @{
  running=$green; queued=$amber; waiting=$amber; retrying=$orange
  paused=$red; done=$blue; offline=$grey; idle=$grey; foreign=$grey; init=$grey
}

$script:lastKey = ''

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 1000
$timer.Add_Tick({
  try {
    $st = Get-State
    if (-not $st) {
      $lblSeg.Text = '看护器未运行'
      $lblSeg.ForeColor = $red
      $lblTime.Text = ''
      $lblMsg.Text = '没有读到 state.json'
      $lblMsg.ForeColor = $red
      $lblLog.Text = ''
      return
    }

    $age = [int](([datetime]::UtcNow - [datetime]'1970-01-01').TotalSeconds - [double]$st.updated)
    if ($age -gt 20) {
      $lblSeg.Text = '看护器无响应'
      $lblSeg.ForeColor = $red
      $lblTime.Text = ('state.json 已 ' + $age + ' 秒没更新')
      $lblMsg.Text = '看护进程可能已退出，由电影工厂内置看护重新拉起'
      $lblMsg.ForeColor = $red
      $lblLog.Text = ''
      return
    }

    $status = [string]$st.status
    $total  = [int]$st.total
    $seed   = [int]$st.seed
    $done   = [int]$st.done
    $el     = 0
    if ($st.PSObject.Properties.Name -contains 'elapsed') { $el = [int]$st.elapsed }

    $label = $names[$status]
    if (-not $label) { $label = $status }

    if ($total -gt 0) {
      $lblSeg.Text = ('第 {0} / {1} 段 · {2}' -f [math]::Max($seed, 1), $total, $label)
    } else {
      $lblSeg.Text = ('第 {0} 段 · {1}' -f [math]::Max($seed, 1), $label)
    }
    $c = $colorOf[$status]
    if (-not $c) { $c = $grey }
    $lblSeg.ForeColor = $c

    $lblTime.Text = ('本段 {0:00}:{1:00}   ·   已完成 {2}/{3} 段   ·   {4} 秒前刷新' -f `
      [math]::Floor($el / 60), ($el % 60), $done, $total, $age)

    $lblMsg.Text = [string]$st.msg
    $lblMsg.ForeColor = $c

    $ll = [string]$st.last_log
    # 去掉表情符号等无法显示的字符，避免出现 “?” 和断字
    $ll = ($ll -replace '[\uD800-\uDFFF]', '' -replace '\s+', ' ').Trim()
    if ($ll.Length -gt 46) { $ll = $ll.Substring(0, 46) + '…' }
    $lblLog.Text = $ll

    $btnResume.Enabled = ($status -eq 'paused' -or $status -eq 'idle' -or $status -eq 'retrying')

    $autoOn = $false
    if ($st.PSObject.Properties.Name -contains 'auto_resume') { $autoOn = [bool]$st.auto_resume }
    if ($autoOn) {
      $btnAuto.Text = '自动续渲：开'
      $btnAuto.BackColor = [System.Drawing.Color]::FromArgb(20, 84, 52)
    } else {
      $btnAuto.Text = '自动续渲：关'
      $btnAuto.BackColor = [System.Drawing.Color]::FromArgb(52, 58, 68)
    }

    $key = "$status|$seed|$($st.retry)"
    if ($script:lastKey -ne '' -and $script:lastKey -ne $key) {
      if ($status -eq 'running') { Balloon ('第 ' + $seed + ' 段开始') ('自动续排正常，共 ' + $total + ' 段') }
      elseif ($status -eq 'paused') { Balloon '续排已暂停' ([string]$st.msg) 'Warning' }
      elseif ($status -eq 'retrying') { Balloon '某段出错，正在重试' ([string]$st.msg) 'Warning' }
      elseif ($status -eq 'done') { Balloon '全部完成' ('共 ' + $total + ' 段') }
    }
    $script:lastKey = $key
  } catch {
    WLog ("tick 异常: " + $_.Exception.Message)
    $lblMsg.Text = '状态牌刷新出错，详见 hud.log'
    $lblMsg.ForeColor = $red
  }
})
$timer.Start()

$notify.Add_MouseDoubleClick({ $form.Show(); [void][HudWin]::ShowWindow($form.Handle, 5) })
$form.Add_FormClosing({ param($s, $e) if ($e.CloseReason -eq 'UserClosing') { Set-Off 'window-close'; $notify.Visible = $false; $timer.Stop() } })

WLog '状态牌启动'
[void][HudWin]::ShowWindow($form.Handle, 5)
$form.Show()
$form.Activate()
[System.Windows.Forms.Application]::Run()
