Option Explicit
' BSAI Film Factory built-in auto-chain watchdog launcher (standalone fallback).
' Normally the plugin host (autochain_host.py) spawns the watchdog child process.
' This VBS is only a fallback for when ComfyUI itself is not running yet
' (e.g. boot-time startup shortcut). Paths are resolved relative to this file;
' no package version or drive letter is hard-coded.
'
' Layout: <package>\ComfyUI\custom_nodes\<plugin>\bsai_autochain\resources\start-watch.vbs
'   here        = resources
'   parent(0)   = bsai_autochain   -> watchdog.py lives here
'   parent(1)   = <plugin>
'   parent(2)   = custom_nodes
'   parent(3)   = ComfyUI
'   parent(4)   = package root      -> python\python.exe lives here

Dim sh, fso, here, resParent, pkgRoot, watchScript, hudPs1, py
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
here = fso.GetParentFolderName(WScript.ScriptFullName)
resParent = fso.GetParentFolderName(here)
watchScript = fso.BuildPath(resParent, "watchdog.py")
hudPs1 = fso.BuildPath(here, "hud.ps1")

py = ResolvePython(resParent)
If py = "" Then
  sh.Popup "BSAI watchdog: embedded python.exe not found." & vbCrLf & _
           "Set env BSAI_PYTHON to the package python.exe.", _
           0, "BSAI Auto-Chain", 48
  WScript.Quit 1
End If

' hidden console: watchdog.py
sh.Run """" & py & """ """ & watchScript & """", 0, False
WScript.Sleep 3000
' hidden PowerShell: status HUD (pass data dir resolved by the watchdog convention)
sh.Run """C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & hudPs1 & """", 0, False


Function ResolvePython(ByVal bsaiDir)
  Dim env
  env = Trim(sh.ExpandEnvironmentStrings("%BSAI_PYTHON%"))
  If env <> "" And env <> "%BSAI_PYTHON%" And fso.FileExists(env) Then
    ResolvePython = env
    Exit Function
  End If

  ' relative: bsai_autochain -> plugin -> custom_nodes -> ComfyUI -> package root
  Dim node
  node = bsaiDir
  Dim i
  For i = 1 To 4
    If node <> "" Then node = fso.GetParentFolderName(node)
  Next
  If node <> "" Then
    Dim relPy
    relPy = fso.BuildPath(node, "python\python.exe")
    If fso.FileExists(relPy) Then
      ResolvePython = relPy
      Exit Function
    End If
  End If

  If fso.FolderExists("C:\BSAI") Then
    ResolvePython = ScanFolder("C:\BSAI", True)
    If ResolvePython <> "" Then Exit Function
  End If

  Dim drives, d
  drives = Array("D:\", "E:\", "F:\", "G:\", "H:\")
  For Each d In drives
    If fso.FolderExists(d) Then
      ResolvePython = ScanFolder(d, False)
      If ResolvePython <> "" Then Exit Function
    End If
  Next
  ResolvePython = ""
End Function


' A folder counts as a BSAI package only if it has both ComfyUI\main.py and python\python.exe.
Function IsPackage(folderPath)
  IsPackage = fso.FileExists(fso.BuildPath(folderPath, "ComfyUI\main.py")) _
          And fso.FileExists(fso.BuildPath(folderPath, "python\python.exe"))
End Function


' firstLevelOnly=True: immediate children only (C:\BSAI); False: two levels deep.
Function ScanFolder(root, firstLevelOnly)
  Dim bestVer, bestPath, folder, subf, cand, ver
  bestVer = -1
  bestPath = ""
  On Error Resume Next
  For Each folder In fso.GetFolder(root).SubFolders
    cand = folder.Path
    If IsPackage(cand) Then
      ver = VersionOf(folder.Name)
      If ver > bestVer Then
        bestVer = ver
        bestPath = fso.BuildPath(cand, "python\python.exe")
      End If
    End If
    If Not firstLevelOnly Then
      For Each subf In folder.SubFolders
        cand = subf.Path
        If IsPackage(cand) Then
          ver = VersionOf(subf.Name)
          If ver > bestVer Then
            bestVer = ver
            bestPath = fso.BuildPath(cand, "python\python.exe")
          End If
        End If
      Next
    End If
  Next
  On Error GoTo 0
  ScanFolder = bestPath
End Function


' Trailing version number: "ComfyUI-BSAI_pro_v44" -> 44; unknown -> 0.
Function VersionOf(name)
  Dim lower, marker, m, i, ch, num
  lower = LCase(name)
  marker = "pro_v"
  If InStr(lower, marker) > 0 Then
    m = Mid(lower, InStr(lower, marker) + Len(marker))
  Else
    i = Len(name)
    Do While i > 0
      ch = Mid(name, i, 1)
      If Not (ch >= "0" And ch <= "9") Then Exit Do
      i = i - 1
    Loop
    m = Mid(name, i + 1)
  End If
  num = 0
  If m <> "" And IsNumeric(m) Then num = CLng(m)
  VersionOf = num
End Function
