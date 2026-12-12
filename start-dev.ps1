$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"
$pythonExe = Join-Path $backendDir ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    throw "Backend virtual environment not found at $pythonExe"
}

Write-Host "Starting VeritySync PS-04 Backend on http://127.0.0.1:8000 ..."
$backendProc = Start-Process -FilePath $pythonExe `
    -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $backendDir `
    -PassThru

try {
    Write-Host "Starting VeritySync PS-04 Frontend on http://localhost:5173 ..."
    Set-Location $frontendDir
    & "C:\Program Files\nodejs\npm.cmd" run dev
}
finally {
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping backend process ($($backendProc.Id))..."
        Stop-Process -Id $backendProc.Id -Force
    }
}
