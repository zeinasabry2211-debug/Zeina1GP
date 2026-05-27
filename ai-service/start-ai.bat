@echo off
REM Start AI engine without relying on "python" on PATH (avoids Microsoft Store stub).
REM In PowerShell run:  .\start-ai.bat
setlocal
cd /d "%~dp0"

set VENV_PY=%~dp0.venv\Scripts\python.exe
if not exist "%VENV_PY%" (
  echo [ERROR] Virtual environment not found.
  echo Run setup-ai.bat first, or see README "Windows: Python not found".
  pause
  exit /b 1
)

set AI_PORT=8000
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%AI_PORT%/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if %ERRORLEVEL%==0 (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\check-ai-health.ps1" -Port %AI_PORT% >nul 2>&1
  if %ERRORLEVEL%==2 (
    echo [WARN] Port %AI_PORT% is in use by an OLD AI build ^(TrOCR / zeina_metrics^).
    echo Stop it, then run this script again:
    echo   netstat -ano ^| findstr ":%AI_PORT%"
    echo   Stop-Process -Id ^<PID^> -Force
    echo Or run: restart-ai.bat
    pause
    exit /b 2
  )
  echo AI engine is already running on http://localhost:%AI_PORT%
  echo Check /health — ocr.provider should match OCR_PROVIDER in .env (groq / ollama / trocr)
  echo To restart: run restart-ai.bat
  pause
  exit /b 0
)

echo Starting Zeina1GP AI engine on http://localhost:%AI_PORT%
echo Using: %VENV_PY%
set AI_PORT=%AI_PORT%
"%VENV_PY%" app.py
pause
