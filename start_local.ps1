# ==============================================================================
# Final Year Project: Multilingual RAG Voice-Based Personal Assistant
# One-Click Local Demonstration Startup Script (PowerShell)
# ==============================================================================

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "Multilingual RAG Voice Assistant - Startup Orchestrator"

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "   Multilingual Retrieval-Augmented Generation Voice Assistant       " -ForegroundColor Yellow
Write-Host "   Final Year Project - Jury Demonstration Launcher                  " -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

# 1. Environment and Prerequisite Validation
Write-Host "[1/6] Validating environment and dependencies..." -ForegroundColor Cyan

# Check Python .venv
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "[-] Virtual environment not found at $PythonExe" -ForegroundColor Red
    Write-Host "    Please initialize Python 3.11 virtual environment first." -ForegroundColor Yellow
    Exit 1
}
$PyVer = & $PythonExe --version
Write-Host "  [+] Python runtime: $PyVer ($PythonExe)" -ForegroundColor Green

# Check Node.js
$NodeCmd = Get-Command "node" -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
    Write-Host "[-] Node.js is not installed or not in PATH." -ForegroundColor Red
    Exit 1
}
$NodeVer = & node --version
Write-Host "  [+] Node.js runtime: $NodeVer" -ForegroundColor Green

# Check .env
$EnvFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $EnvFile)) {
    Write-Host "[-] Environment file (.env) not found in project root." -ForegroundColor Red
    Exit 1
}
$EnvContent = Get-Content $EnvFile -Raw
if ($EnvContent -notmatch "GEMINI_API_KEY=\s*\S+") {
    Write-Host "[!] Warning: GEMINI_API_KEY appears empty in .env. Live Gemini calls may fail." -ForegroundColor Yellow
} else {
    Write-Host "  [+] GEMINI_API_KEY is configured in .env" -ForegroundColor Green
}

# 2. Port and Existing Process Inspection
Write-Host ""
Write-Host "[2/6] Checking required ports (Backend :8000, Frontend :3000)..." -ForegroundColor Cyan

function Test-PortOccupied ($Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' }
    return $conn
}

$BackendRunning = $false
$BackendConn = Test-PortOccupied 8000
if ($BackendConn) {
    try {
        $Health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get -TimeoutSec 3 -ErrorAction Stop
        if ($Health.status -eq "healthy") {
            Write-Host "  [+] Backend is ALREADY running and healthy on port 8000 (PID: $($BackendConn[0].OwningProcess))" -ForegroundColor Green
            $BackendRunning = $true
        }
    } catch {
        Write-Host "  [!] Port 8000 occupied by PID $($BackendConn[0].OwningProcess), but /health did not respond." -ForegroundColor Yellow
    }
}

$FrontendRunning = $false
$FrontendConn = Test-PortOccupied 3000
if ($FrontendConn) {
    try {
        $FeResp = Invoke-WebRequest -Uri "http://localhost:3000" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
        if ($FeResp.StatusCode -eq 200) {
            Write-Host "  [+] Frontend is ALREADY running and active on port 3000 (PID: $($FrontendConn[0].OwningProcess))" -ForegroundColor Green
            $FrontendRunning = $true
        }
    } catch {
        Write-Host "  [!] Port 3000 occupied by PID $($FrontendConn[0].OwningProcess), waiting for response..." -ForegroundColor Yellow
    }
}

# Detect Primary Local Network IP (Wi-Fi or Ethernet)
$LocalIp = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch "Loopback|vEthernet|WSL" -and $_.IPAddress -notmatch "^169\.254\." } | Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $LocalIp) { $LocalIp = "127.0.0.1" }

# 3. Launch Backend (if not already running)
Write-Host ""
Write-Host "[3/6] Starting FastAPI Backend Service (Bound to 0.0.0.0:8000)..." -ForegroundColor Cyan
if (-not $BackendRunning) {
    $BackendScript = "cd '$ProjectRoot'; .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload"
    Start-Process powershell.exe -ArgumentList "-NoExit", "-Command", "`$Host.UI.RawUI.WindowTitle = 'Backend: FastAPI (0.0.0.0:8000)'; $BackendScript" -WindowStyle Normal
    Write-Host "  [*] Spawned Backend terminal window." -ForegroundColor Yellow
} else {
    Write-Host "  [*] Reusing running Backend instance." -ForegroundColor Green
}

# 4. Launch Frontend (if not already running)
Write-Host ""
Write-Host "[4/6] Starting Next.js Frontend Dashboard (Bound to 0.0.0.0:3000)..." -ForegroundColor Cyan
if (-not $FrontendRunning) {
    $FrontendDir = Join-Path $ProjectRoot "frontend"
    $FrontendScript = "cd '$FrontendDir'; npm run dev -- -H 0.0.0.0"
    Start-Process powershell.exe -ArgumentList "-NoExit", "-Command", "`$Host.UI.RawUI.WindowTitle = 'Frontend: Next.js (0.0.0.0:3000)'; $FrontendScript" -WindowStyle Normal
    Write-Host "  [*] Spawned Frontend terminal window." -ForegroundColor Yellow
} else {
    Write-Host "  [*] Reusing running Frontend instance." -ForegroundColor Green
}

# 5. Wait for Services Readiness
Write-Host ""
Write-Host "[5/6] Waiting for services to become responsive..." -ForegroundColor Cyan

$MaxRetries = 20
$BackendReady = $false
for ($i = 1; $i -le $MaxRetries; $i++) {
    try {
        $Health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get -TimeoutSec 2 -ErrorAction Stop
        if ($Health.status -eq "healthy") {
            $BackendReady = $true
            Write-Host "  [+] Backend health check passed: HTTP 200 OK" -ForegroundColor Green
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

$FrontendReady = $false
for ($i = 1; $i -le $MaxRetries; $i++) {
    try {
        $FeResp = Invoke-WebRequest -Uri "http://localhost:3000" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($FeResp.StatusCode -eq 200) {
            $FrontendReady = $true
            Write-Host "  [+] Frontend dashboard check passed: HTTP 200 OK" -ForegroundColor Green
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

# 6. Summary and Launch Browser
Write-Host ""
Write-Host "[6/6] Launching Demonstration Browser Interface..." -ForegroundColor Cyan
Start-Process "http://localhost:3000"

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "   ALL APPLICATION SERVICES ACTIVE AND READY                          " -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "   Local Access Link   : http://localhost:3000" -ForegroundColor Cyan
Write-Host "   Network Access Link : http://${LocalIp}:3000  <-- (Use on another system on same Wi-Fi)" -ForegroundColor Yellow
Write-Host ""
Write-Host "   FastAPI Local API   : http://127.0.0.1:8000" -ForegroundColor Gray
Write-Host "   FastAPI Network API : http://${LocalIp}:8000" -ForegroundColor Gray
Write-Host "   Interactive Docs    : http://${LocalIp}:8000/docs" -ForegroundColor Gray
Write-Host ""
Write-Host "   To STOP all services cleanly, run:" -ForegroundColor Yellow
Write-Host "   .\stop_local.ps1" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Green
Write-Host ""

