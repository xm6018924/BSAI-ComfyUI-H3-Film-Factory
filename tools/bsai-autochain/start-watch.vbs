Set sh = CreateObject("WScript.Shell")
sh.Run """C:\BSAI\ComfyUI-BSAI_pro_v43\python\python.exe"" ""C:\BSAI\bsai-autochain\watch.py""", 0, False
WScript.Sleep 3000
sh.Run """C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""C:\BSAI\bsai-autochain\hud.ps1""", 0, False