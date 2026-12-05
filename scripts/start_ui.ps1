# Step 11 - Start the user interface on http://127.0.0.1:8501
# The API (scripts\start_api.ps1) must be running, with Qdrant and Ollama.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start_ui.ps1
$project = Split-Path -Parent $PSScriptRoot
# Already running? Two copies can't share the same port (and, for Qdrant, the same data folder).
if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "L'interface tourne déjà (port 8501 occupé) : rien à relancer. Ouverture du navigateur..." -ForegroundColor Yellow
    Write-Host "Pour le redémarrer : Ctrl+C dans le terminal où il tourne, puis relance ce script." -ForegroundColor Yellow
    Start-Process "http://127.0.0.1:8501"
    exit 0
}
Set-Location $project
# open the browser once the server has had time to start
Start-Job { Start-Sleep -Seconds 5; Start-Process "http://127.0.0.1:8501" } | Out-Null
& "$project\.venv\Scripts\python.exe" -m streamlit run ui\app.py --server.address 127.0.0.1 --server.port 8501   # this PC only
