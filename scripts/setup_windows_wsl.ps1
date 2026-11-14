#Requires -Version 5.1
<#
.SYNOPSIS
    One-click WSL2 + Ubuntu 22.04 setup for the team (Windows 11).

.DESCRIPTION
    What this script does:
      1. Enables Microsoft-Windows-Subsystem-Linux and VirtualMachinePlatform.
      2. Makes sure the Appx default install volume is the system drive
         (otherwise the WSL package fails with error 0x80073D21).
      3. Installs the WSL runtime from Microsoft Store via winget.
         Do NOT use "wsl --install --web-download": GitHub is blocked on the
         team network and returns HTTP 403.
      4. Installs Ubuntu 22.04 without launching it.
      5. Prints the next command to run inside WSL.

    The script self-elevates (UAC prompt) when started without administrator
    rights. It is idempotent and safe to run again.

.PARAMETER Distro
    WSL distribution name. Default: Ubuntu-22.04

.PARAMETER SkipDistro
    Only install the WSL runtime, skip the Ubuntu distribution.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
#>
[CmdletBinding()]
param(
    [string]$Distro = "Ubuntu-22.04",
    [switch]$SkipDistro
)

$ErrorActionPreference = "Stop"
$env:WSL_UTF8 = "1"

$scriptPath = $PSCommandPath
try { Unblock-File -Path $scriptPath -ErrorAction SilentlyContinue } catch { }

# --- self-elevate -----------------------------------------------------------
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[i] Administrator rights are required. Relaunching with a UAC prompt..." -ForegroundColor Yellow
    $argList = @(
        "-NoProfile", "-ExecutionPolicy", "RemoteSigned",
        "-File", ('"{0}"' -f $scriptPath),
        "-Distro", ('"{0}"' -f $Distro)
    )
    if ($SkipDistro) { $argList += "-SkipDistro" }
    Start-Process -FilePath "powershell.exe" -ArgumentList $argList -Verb RunAs | Out-Null
    return
}

$logPath = Join-Path $env:TEMP "team-wsl-setup.log"
try { Start-Transcript -Path $logPath -Force | Out-Null } catch { }

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host ("=== " + $Message + " ===") -ForegroundColor Cyan
}

$wsl = Join-Path $env:SystemRoot "System32\wsl.exe"

try {
    # --- 1. Windows version -------------------------------------------------
    Write-Step "1/6 Checking Windows version"
    $os = Get-CimInstance Win32_OperatingSystem
    $build = [int]$os.BuildNumber
    Write-Host ("[i] {0} (build {1})" -f $os.Caption, $build)
    if ($build -lt 19041) {
        throw "Windows build $build is too old. WSL2 requires build 19041 or newer."
    }

    # --- 2. CPU virtualization ---------------------------------------------
    Write-Step "2/6 Checking CPU virtualization"
    $cs = Get-CimInstance Win32_ComputerSystem
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    if (-not $cs.HypervisorPresent -and -not $cpu.VirtualizationFirmwareEnabled) {
        Write-Warning "CPU virtualization looks disabled. Enable VT-x/AMD-V in BIOS, then run this script again."
    } else {
        Write-Host "[i] virtualization is available."
    }

    # --- 3. Windows optional features --------------------------------------
    Write-Step "3/6 Enabling WSL Windows features"
    $rebootNeeded = $false
    foreach ($feature in "Microsoft-Windows-Subsystem-Linux", "VirtualMachinePlatform") {
        $state = (Get-WindowsOptionalFeature -Online -FeatureName $feature).State
        Write-Host ("[feature] {0}: {1}" -f $feature, $state)
        if ($state -ne "Enabled") {
            & dism.exe /online /enable-feature /featurename:$feature /all /norestart | Out-Null
            $code = $LASTEXITCODE
            Write-Host ("[dism] {0} exit code {1}" -f $feature, $code)
            if ($code -eq 3010) {
                $rebootNeeded = $true
            } elseif ($code -ne 0) {
                throw "Failed to enable $feature (DISM exit code $code)."
            }
        }
    }

    # --- 4. Appx default volume --------------------------------------------
    Write-Step "4/6 Checking Appx default install volume"
    $volume = Get-AppxDefaultVolume
    Write-Host ("[appx] current default volume: {0}" -f $volume.PackageStorePath)
    if (-not $volume.IsSystemVolume) {
        Write-Host "[appx] WSL is a system component and must live on the system drive." -ForegroundColor Yellow
        Write-Host "[appx] Switching the default Appx volume back to the system drive..." -ForegroundColor Yellow
        $systemDrive = (Get-Item $env:SystemDrive).Root
        Set-AppxDefaultVolume -Volume $systemDrive
        $volume = Get-AppxDefaultVolume
        Write-Host ("[appx] new default volume: {0}" -f $volume.PackageStorePath)
        Write-Host "[appx] You can change it back later in Settings > System > Storage." -ForegroundColor Yellow
    }

    # --- 5. WSL runtime -----------------------------------------------------
    Write-Step "5/6 Installing the WSL runtime (Microsoft Store)"
    & $wsl --version | Out-Null
    $wslInstalled = ($LASTEXITCODE -eq 0)
    if ($wslInstalled) {
        Write-Host "[i] WSL runtime is already installed."
    } else {
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
            throw "winget not found. Install 'App Installer' from Microsoft Store, or open ms-windows-store://pdp/?ProductId=9P9TQF7MRM4R and install WSL manually."
        }
        & winget install --id 9P9TQF7MRM4R --source msstore --accept-package-agreements --accept-source-agreements --disable-interactivity --force
        if ($LASTEXITCODE -ne 0) {
            throw "WSL runtime installation failed (winget exit code $LASTEXITCODE). Open ms-windows-store://pdp/?ProductId=9P9TQF7MRM4R and install it from the Store."
        }
    }

    # --- 6. Ubuntu distribution --------------------------------------------
    Write-Step "6/6 Installing $Distro"
    if ($rebootNeeded) {
        Write-Host "[!] A reboot is required before the distribution can be installed." -ForegroundColor Yellow
        Write-Host "[!] Reboot Windows, then run this script again." -ForegroundColor Yellow
        exit 3010
    }

    if ($SkipDistro) {
        Write-Host "[i] -SkipDistro given, distribution installation skipped."
    } else {
        & $wsl -d $Distro -- true | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[i] $Distro is already installed."
        } else {
            & $wsl --install --distribution $Distro --no-launch
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to install $Distro (wsl exit code $LASTEXITCODE)."
            }
            Write-Host "[i] $Distro installed."
        }
        & $wsl --set-default-version 2 | Out-Null
    }

    Write-Step "Status"
    & $wsl --version
    & $wsl --list --verbose

    Write-Host ""
    Write-Host "Next step (run from the repository root):" -ForegroundColor Green
    Write-Host ("  wsl -d {0} -u root -e bash scripts/setup_ubuntu.sh" -f $Distro) -ForegroundColor Green
}
catch {
    Write-Host ""
    Write-Host ("[ERROR] " + $_.Exception.Message) -ForegroundColor Red
    Write-Host ("[ERROR] Full log: " + $logPath) -ForegroundColor Red
    exit 1
}
finally {
    try { Stop-Transcript | Out-Null } catch { }
}
