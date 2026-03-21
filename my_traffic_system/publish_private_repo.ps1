param(
    [string]$RepoName = "city-traffic-flow-prediction-system",
    [string]$RemoteName = "origin"
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$gitExe = "D:\Programs\Git\cmd\git.exe"
$ghExe = "D:\Programs\bin\gh.exe"

if (-not (Test-Path $gitExe)) {
    throw "Git executable not found at $gitExe"
}

if (-not (Test-Path $ghExe)) {
    throw "GitHub CLI executable not found at $ghExe"
}

Push-Location $repoRoot
try {
    & $ghExe auth status | Out-Null

    $owner = (& $ghExe api user --jq ".login").Trim()
    if (-not $owner) {
        throw "Failed to resolve GitHub username after authentication."
    }

    $remoteUrl = "https://github.com/$owner/$RepoName.git"

    $existingRemote = & $gitExe -C $repoRoot remote
    if ($existingRemote -contains $RemoteName) {
        & $gitExe -C $repoRoot remote set-url $RemoteName $remoteUrl
    } else {
        & $gitExe -C $repoRoot remote add $RemoteName $remoteUrl
    }

    & $ghExe repo create "$owner/$RepoName" --private --source $repoRoot --remote $RemoteName --push

    Write-Host ""
    Write-Host "[OK] Repository published successfully." -ForegroundColor Green
    Write-Host "[INFO] GitHub URL: https://github.com/$owner/$RepoName"
}
finally {
    Pop-Location
}
