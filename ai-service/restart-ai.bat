@echo off
REM Stop whatever listens on AI_PORT, wait until free, then start ai-service (always fresh).
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set AI_PORT=8000
set VENV_PY=%~dp0.venv\Scripts\python.exe

if not exist "%VENV_PY%" (
  echo [ERROR] Virtual environment not found. Run setup-ai.bat first.
  pause
  exit /b 1
)

echo Stopping any process on port %AI_PORT%...
set /a TRIES=0
:kill_again
set /a TRIES+=1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%AI_PORT% " ^| findstr LISTENING') do (
  echo   taskkill PID %%a
  taskkill /PID %%a /F >nul 2>&1
)
ping 127.0.0.1 -n 3 >nul
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%AI_PORT%/health' -UseBasicParsing -TimeoutSec 1; exit 0 } catch { exit 1 }" >nul 2>&1
if !ERRORLEVEL!==0 (
  if !TRIES! LSS 5 (
    echo Port %AI_PORT% still responding - retry !TRIES! of 5...
    goto kill_again
  )
  echo [ERROR] Could not free port %AI_PORT%. Stop the process manually:
  echo   netstat -ano ^| findstr ":%AI_PORT%"
  pause
  exit /b 1
)

echo Port %AI_PORT% is free.
echo Starting Zeina1GP AI engine on http://localhost:%AI_PORT%
echo Using: %VENV_PY%
set AI_PORT=%AI_PORT%
"%VENV_PY%" app.py
pause
