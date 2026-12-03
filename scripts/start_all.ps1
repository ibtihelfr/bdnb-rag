# Starts the whole application: Qdrant, the API and the interface, EACH IN ITS OWN WINDOW
# (a server occupies its terminal while it runs: getting the prompt back = stopping it).
# Waits for each one to be ready before starting the next, then opens the browser.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1
# To stop everything: close the 3 windows (or Ctrl+C in each).

$scripts = $PSScriptRoot

function Test-Port($port) {
    [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

function Start-Server($title, $script, $port, $seconds) {
    if (Test-Port $port) {
        Write-Host "$title : déjà en marche (port $port)." -ForegroundColor Green
        return $false
    }
    Write-Host "$title : démarrage dans une nouvelle fenêtre..."
    Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command",
        "`$Host.UI.RawUI.WindowTitle = '$title'; & '$scripts\$script'"
    for ($i = 0; $i -lt $seconds; $i++) {
        if (Test-Port $port) {
            Write-Host "$title : prêt." -ForegroundColor Green
            return $true
        }
        Start-Sleep -Seconds 1
    }
    Write-Host "$title : pas prêt après $seconds s. Regarde sa fenêtre pour lire l'erreur." -ForegroundColor Red
    exit 1
}

# Ollama is a Windows application, not a script: we can only check it is running
try {
    Invoke-RestMethod "http://localhost:11434/api/tags" -TimeoutSec 3 | Out-Null
    Write-Host "Ollama : en marche." -ForegroundColor Green
} catch {
    Write-Host "Ollama ne répond pas : lance l'application Ollama (icône du lama), puis relance ce script." -ForegroundColor Red
    exit 1
}

Start-Server "Qdrant" "start_qdrant.ps1" 6333 60 | Out-Null
Start-Server "API BDNB" "start_api.ps1" 8000 120 | Out-Null       # ready = models loaded
$uiStarted = Start-Server "Interface BDNB" "start_ui.ps1" 8501 60
if (-not $uiStarted) { Start-Process "http://127.0.0.1:8501" }    # start_ui.ps1 opens it otherwise
Write-Host "`nTout est prêt : http://127.0.0.1:8501   (API : http://127.0.0.1:8000/docs)" -ForegroundColor Green
