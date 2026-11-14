# Launch Edge with a dedicated automation profile and remote debugging enabled.
# The normal Edge profile is not touched.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\launch_edge_debug.ps1

$ErrorActionPreference = "Stop"

$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) {
    $edge = "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
}
if (-not (Test-Path $edge)) {
    throw "Microsoft Edge not found."
}

$root = Split-Path -Parent $PSScriptRoot
$profile = Join-Path $root ".browser-profile"
$port = 9223

New-Item -ItemType Directory -Force $profile | Out-Null

$edgeArgs = @(
    "--remote-debugging-port=$port",
    "--user-data-dir=$profile",
    "--no-first-run",
    "--no-default-browser-check",
    "https://pytrio.com/dashboard"
)

Start-Process -FilePath $edge -ArgumentList $edgeArgs | Out-Null
Write-Host "[i] Edge launched with automation profile:"
Write-Host "    $profile"
Write-Host "[i] Debug endpoint: http://127.0.0.1:$port"
Write-Host "[i] Log in to PyTRiO in the new window, then run scripts/pytrio_dump.py"
