# Starts the Qdrant vector database server (native Windows build, no Docker needed).
# Usage, from the project folder:   powershell -ExecutionPolicy Bypass -File scripts\start_qdrant.ps1
# Leave this terminal open while you use the project. Stop with Ctrl+C.
# Dashboard: http://localhost:6333/dashboard

$ProjectDir = Split-Path -Parent $PSScriptRoot

# Already running? Two copies can't share the same port (and, for Qdrant, the same data folder).
if (Get-NetTCPConnection -LocalPort 6333 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Qdrant tourne déjà (port 6333 occupé) : rien à relancer. Tableau de bord : http://localhost:6333/dashboard" -ForegroundColor Yellow
    Write-Host "Pour le redémarrer : Ctrl+C dans le terminal où il tourne, puis relance ce script." -ForegroundColor Yellow
    exit 0
}

$env:QDRANT__STORAGE__STORAGE_PATH   = Join-Path $ProjectDir "data\qdrant_storage"
$env:QDRANT__STORAGE__SNAPSHOTS_PATH = Join-Path $ProjectDir "data\qdrant_snapshots"
$env:QDRANT__SERVICE__HOST           = "127.0.0.1"   # only reachable from this PC
$env:QDRANT__TELEMETRY_DISABLED      = "true"

& (Join-Path $ProjectDir "tools\qdrant\qdrant.exe")
