$ErrorActionPreference = "Continue"
$logPath = "C:\Users\admin\AppData\Local\Temp\wsl-install.log"

Start-Transcript -Path $logPath -Force
try {
    $env:WSL_UTF8 = "1"
    Write-Host "Updating the WSL runtime from the web..."
    & "$env:SystemRoot\System32\wsl.exe" --update --web-download
    Write-Host "WSL update exit code: $LASTEXITCODE"

    Write-Host "Setting the default WSL version to 2..."
    & "$env:SystemRoot\System32\wsl.exe" --set-default-version 2
    Write-Host "WSL default-version exit code: $LASTEXITCODE"

    Write-Host "Trying to install Ubuntu 22.04 without launching it..."
    & "$env:SystemRoot\System32\wsl.exe" --install --distribution Ubuntu-22.04 --no-launch --web-download
    Write-Host "Ubuntu installation exit code: $LASTEXITCODE"
}
catch {
    Write-Host $_.Exception.Message
}
finally {
    Stop-Transcript
    Write-Host ""
    Write-Host "Installation finished. Keep this window open if you need to review errors."
}
