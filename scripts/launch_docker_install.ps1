$installer = "C:\Users\admin\AppData\Local\Temp\codex-install-docker.ps1"
Start-Process -FilePath "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $installer) `
    -Verb RunAs `
    -WindowStyle Normal
