# Hydroponics AI — One-Command Evaluator Demo Launcher
# Starts the FastAPI perception backend and mock IoT hardware controller,
# verifies system health, and opens the interactive dashboard.

$ErrorActionPreference = "Stop"

Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  HYDROPONICS AI — EVALUATOR DEMO LAUNCHER                              " -ForegroundColor Green
Write-Host "  Active Model: Exp 3 Unified-12 ONNX (97.6% Test Acc, T=0.3642)        " -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green

# 1. Resolve Python executable
$PYTHON = "C:\Python312\python.exe"
if (-not (Test-Path $PYTHON)) {
    $PYTHON = "python"
}

# 2. Check current directory
if (Test-Path "hydro-ml") {
    Set-Location "hydro-ml"
}

Write-Host "[1/4] Verifying models and configuration..." -ForegroundColor Cyan
if (-not (Test-Path "results\exp3_unified12\vision.onnx")) {
    Write-Host "WARNING: results\exp3_unified12\vision.onnx not found. Falling back to mock mode." -ForegroundColor Yellow
} else {
    Write-Host "  ✓ Found trained ONNX model: results\exp3_unified12\vision.onnx" -ForegroundColor DarkGreen
}

# 3. Start Backend Server (Uvicorn)
Write-Host "[2/4] Starting FastAPI backend server on http://localhost:8000..." -ForegroundColor Cyan
$serverJob = Start-Process -FilePath $PYTHON -ArgumentList "-m uvicorn api.main:app --host 127.0.0.1 --port 8000 --log-level info" -PassThru -NoNewWindow

# 4. Wait for health check
Write-Host "[3/4] Waiting for backend to become healthy..." -ForegroundColor Cyan
$healthy = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -Method Get -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $healthy = $true
            break
        }
    } catch {
        # Retry
    }
}

if (-not $healthy) {
    Write-Host "ERROR: Backend server failed to start within 15 seconds." -ForegroundColor Red
    Stop-Process -Id $serverJob.Id -Force
    exit 1
}
Write-Host "  ✓ Backend API healthy and operational!" -ForegroundColor DarkGreen

# 5. Start Hardware Mock Device Daemon
Write-Host "[4/4] Starting IoT hardware controller simulator (ESP32)..." -ForegroundColor Cyan
$deviceJob = Start-Process -FilePath $PYTHON -ArgumentList "tools\mock_device.py --url http://127.0.0.1:8000 --interval 3.0 --scenario normal" -PassThru -NoNewWindow
Start-Sleep -Seconds 1
Write-Host "  ✓ Mock hardware controller publishing telemetry and polling commands!" -ForegroundColor DarkGreen

# 6. Launch Web Browser
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  DASHBOARD READY: Opening http://127.0.0.1:8000 in your browser...      " -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"

Write-Host @"

EVALUATOR QUICK CHEAT SHEET:
------------------------------------------------------------------------
1. Tab 'Analyze Plant':
   - Click any 1-Click sample card (e.g. Magnesium Deficiency or Healthy)
   - Click 'Run Multi-Modal Diagnosis'
2. Tab 'Diagnosis & Plan':
   - Inspect Calibrated Pathology Predictions (Top-3 bars)
   - Inspect Bayesian Nutrient Deficiency Likelihoods (%)
   - If nutrient dosing is planned: Click 'Approve & Queue Dose' (L1 Autonomy)
   - Watch the mock device in this terminal log pump execution and update TDS!
3. Tab 'Model Report':
   - Review 97.6% Test Accuracy, 72.2% Domain Collapse, Calibration, and Grad-CAM.
4. Tab 'About & Limits':
   - Review strict boundaries, biological truths, and L1 autonomy invariants.

Press Ctrl+C to gracefully stop the API server and mock device.
------------------------------------------------------------------------
"@ -ForegroundColor Yellow

# Wait for Ctrl+C or job termination
try {
    while ($true) {
        if ($serverJob.HasExited) {
            Write-Host "Backend server stopped unexpectedly." -ForegroundColor Red
            break
        }
        Start-Sleep -Seconds 1
    }
} finally {
    Write-Host "`nStopping background services..." -ForegroundColor Cyan
    if (-not $serverJob.HasExited) {
        Stop-Process -Id $serverJob.Id -Force
    }
    if (-not $deviceJob.HasExited) {
        Stop-Process -Id $deviceJob.Id -Force
    }
    Write-Host "All services cleanly stopped. Goodbye!" -ForegroundColor Green
}
