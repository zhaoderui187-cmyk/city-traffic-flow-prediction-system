param()

$ErrorActionPreference = "Stop"

function Write-Info([string]$Message) {
    Write-Host "[INFO] $Message" -ForegroundColor Cyan
}

function Write-WarnMessage([string]$Message) {
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Write-Ok([string]$Message) {
    Write-Host "[OK] $Message" -ForegroundColor Green
}

function Stop-IfAlive([Nullable[int]]$ProcessId, [string]$Label) {
    if ($null -eq $ProcessId) {
        return $false
    }
    try {
        $process = Get-Process -Id $ProcessId -ErrorAction Stop
        Stop-Process -Id $process.Id -Force -ErrorAction Stop
        Write-Ok "$Label stopped, PID=$ProcessId"
        return $true
    }
    catch {
        Write-WarnMessage "$Label process was not found, PID=$ProcessId"
        return $false
    }
}

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogsRoot = Join-Path $ScriptRoot "logs"
$StateFile = Join-Path $LogsRoot "service_state.json"

if (-not (Test-Path $StateFile)) {
    Write-WarnMessage "State file was not found. The system may not have been started by the helper script."
    exit 0
}

try {
    $state = Get-Content -Path $StateFile -Raw | ConvertFrom-Json
}
catch {
    Write-WarnMessage "State file could not be parsed. It has been removed."
    Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue
    exit 1
}

$backendStopped = Stop-IfAlive -ProcessId $state.backend_shell_pid -Label "Backend shell"
$frontendStopped = Stop-IfAlive -ProcessId $state.frontend_shell_pid -Label "Frontend shell"

Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue

if (-not $backendStopped -and -not $frontendStopped) {
    Write-WarnMessage "No managed processes were found."
}
else {
    Write-Info "State file has been cleaned."
}
