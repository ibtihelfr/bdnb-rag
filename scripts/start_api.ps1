# Step 10 - Start the API on http://127.0.0.1:8000  (interactive docs: http://127.0.0.1:8000/docs)
# Qdrant (scripts\start_qdrant.ps1) and Ollama must be running first.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start_api.ps1
$project = Split-Path -Parent $PSScriptRoot
# Already running? Two copies can't share the same port (and, for Qdrant, the same data folder).
if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "L'API tourne déjà (port 8000 occupé) : rien à relancer. Documentation : http://127.0.0.1:8000/docs" -ForegroundColor Yellow
    Write-Host "Pour le redémarrer : Ctrl+C dans le terminal où il tourne, puis relance ce script." -ForegroundColor Yellow
    exit 0
}
Set-Location $project
& "$project\.venv\Scripts\python.exe" -m uvicorn bdnb_rag.api:app --host 127.0.0.1 --port 8000
