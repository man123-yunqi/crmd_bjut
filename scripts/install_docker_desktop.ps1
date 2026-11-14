$ErrorActionPreference = "Continue"
$logPath = "C:\Users\admin\AppData\Local\Temp\docker-install.log"

Start-Transcript -Path $logPath -Force
try {
    Write-Host "Installing Docker Desktop with the WSL2 backend..."
    & winget install --id Docker.DockerDesktop --exact --silent --accept-package-agreements --accept-source-agreements --disable-interactivity 2>&1 | Tee-Object -FilePath $logPath -Append
    Write-Host "Docker Desktop installer exit code: $LASTEXITCODE"
}
catch {
    Write-Host $_.Exception.Message
}
finally {
    Stop-Transcript
}
