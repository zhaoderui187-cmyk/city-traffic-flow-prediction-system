param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 4173,
    [switch]$DryRun,
    [switch]$NoBrowser
)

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

function Get-ListeningProcessId([int]$Port) {
    try {
        $connection = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($null -ne $connection) {
            return [int]$connection.OwningProcess
        }
    }
    catch {
        return $null
    }
    return $null
}

function Test-ProcessAlive([Nullable[int]]$ProcessId) {
    if ($null -eq $ProcessId) {
        return $false
    }
    try {
        $null = Get-Process -Id $ProcessId -ErrorAction Stop
        return $true
    }
    catch {
        return $false
    }
}

function Wait-ForPort([int]$Port, [int]$TimeoutSeconds = 30) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($null -ne (Get-ListeningProcessId -Port $Port)) {
            return $true
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptRoot
$FrontendRoot = Join-Path $ScriptRoot "frontend"
$LogsRoot = Join-Path $ScriptRoot "logs"
$StateFile = Join-Path $LogsRoot "service_state.json"
$BackendUrl = "http://127.0.0.1:$BackendPort"
$FrontendUrl = "http://127.0.0.1:$FrontendPort"

if (-not (Test-Path $LogsRoot)) {
    New-Item -ItemType Directory -Path $LogsRoot | Out-Null
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python command was not found. Please install Python and add it to PATH."
}

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm command was not found. Please install Node.js."
}

if (-not (Test-Path (Join-Path $FrontendRoot "node_modules"))) {
    throw "Frontend dependencies were not found. Run: cd my_traffic_system/frontend && npm install"
}

if (Test-Path $StateFile) {
    try {
        $state = Get-Content -Path $StateFile -Raw | ConvertFrom-Json
        $backendAlive = Test-ProcessAlive -ProcessId $state.backend_shell_pid
        $frontendAlive = Test-ProcessAlive -ProcessId $state.frontend_shell_pid
        if ($backendAlive -and $frontendAlive) {
            Write-Ok "System is already running."
            Write-Host "Frontend: $FrontendUrl"
            Write-Host "Backend: $BackendUrl"
            if (-not $NoBrowser) {
                Start-Process $FrontendUrl
            }
            exit 0
        }
        Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue
    }
    catch {
        Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue
    }
}

$backendOwner = Get-ListeningProcessId -Port $BackendPort
if ($null -ne $backendOwner) {
    throw "Backend port $BackendPort is already occupied by process $backendOwner."
}

$frontendOwner = Get-ListeningProcessId -Port $FrontendPort
if ($null -ne $frontendOwner) {
    throw "Frontend port $FrontendPort is already occupied by process $frontendOwner."
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backendLog = Join-Path $LogsRoot "backend_$timestamp.log"
$frontendLog = Join-Path $LogsRoot "frontend_$timestamp.log"

$escapedRepoRoot = $RepoRoot.Replace("'", "''")
$escapedFrontendRoot = $FrontendRoot.Replace("'", "''")
$escapedBackendLog = $backendLog.Replace("'", "''")
$escapedFrontendLog = $frontendLog.Replace("'", "''")

$backendCommand = @"
Set-Location '$escapedRepoRoot'
python -m uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port $BackendPort 2>&1 | Tee-Object -FilePath '$escapedBackendLog'
"@

$frontendCommand = @"
Set-Location '$escapedFrontendRoot'
npm run dev -- --host 127.0.0.1 --port $FrontendPort --strictPort 2>&1 | Tee-Object -FilePath '$escapedFrontendLog'
"@

Write-Info "Preparing backend service..."
Write-Info "Preparing frontend service..."

if ($DryRun) {
    Write-Host "=== Backend Command ==="
    Write-Host $backendCommand
    Write-Host "=== Frontend Command ==="
    Write-Host $frontendCommand
    exit 0
}

$backendProcess = Start-Process -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCommand) `
    -WorkingDirectory $RepoRoot `
    -WindowStyle Normal `
    -PassThru

Start-Sleep -Seconds 2

$frontendProcess = Start-Process -FilePath "powershell.exe" `
    -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCommand) `
    -WorkingDirectory $FrontendRoot `
    -WindowStyle Normal `
    -PassThru

$backendReady = Wait-ForPort -Port $BackendPort -TimeoutSeconds 40
$frontendReady = Wait-ForPort -Port $FrontendPort -TimeoutSeconds 40

$statePayload = [ordered]@{
    started_at = (Get-Date).ToString("s")
    backend_shell_pid = $backendProcess.Id
    frontend_shell_pid = $frontendProcess.Id
    backend_port = $BackendPort
    frontend_port = $FrontendPort
    backend_url = $BackendUrl
    frontend_url = $FrontendUrl
    backend_log = $backendLog
    frontend_log = $frontendLog
}
$statePayload | ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8

if ($backendReady) {
    Write-Ok "Backend is ready: $BackendUrl"
}
else {
    Write-WarnMessage "Backend startup timed out. Check log: $backendLog"
}

if ($frontendReady) {
    Write-Ok "Frontend is ready: $FrontendUrl"
    if (-not $NoBrowser) {
        Start-Process $FrontendUrl
    }
}
else {
    Write-WarnMessage "Frontend startup timed out. Check log: $frontendLog"
}

Write-Host ""
Write-Host "Logs:"
Write-Host "  Backend -> $backendLog"
Write-Host "  Frontend -> $frontendLog"
Write-Host ""
Write-Host "Stop command:"
Write-Host "  powershell -ExecutionPolicy Bypass -File .\my_traffic_system\stop_system.ps1"
