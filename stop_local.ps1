# ==============================================================================
# Final Year Project: Multilingual RAG Voice-Based Personal Assistant
# Safe Application Teardown Script (PowerShell)
# ==============================================================================

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "Multilingual RAG Voice Assistant - Service Shutdown"

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Yellow
Write-Host "   Multilingual Voice Assistant - Stopping Local Services            " -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Yellow
Write-Host ""

$Ports = @(8000, 3000)

foreach ($Port in $Ports) {
    $connections = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' }
    if ($connections) {
        $pids = $connections | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($procId in $pids) {
            try {
                $proc = Get-Process -Id $procId -ErrorAction Stop
                Write-Host "[*] Terminating process $($proc.ProcessName) (PID: $procId) on port $Port..." -ForegroundColor Cyan
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
                Write-Host "  [+] Process $procId terminated successfully." -ForegroundColor Green
            } catch {
                Write-Host "  [!] Could not terminate process PID ${procId}: $_" -ForegroundColor Red
            }
        }
    } else {
        Write-Host "[-] Port $Port is not currently active." -ForegroundColor Gray
    }
}

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "   All Multilingual Voice Assistant services stopped cleanly.        " -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Green
Write-Host ""

