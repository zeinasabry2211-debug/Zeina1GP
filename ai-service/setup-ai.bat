@echo off
REM One-time setup: venv + dependencies + personality MLP training
setlocal
cd /d "%~dp0"

set "REAL_PY=%LOCALAPPDATA%\Python\bin\python.exe"
if exist "%REAL_PY%" goto :found
where py >nul 2>&1
if %ERRORLEVEL%==0 (
  set "REAL_PY=py -3"
  goto :found
)
echo [ERROR] Python is not installed.
echo Install from https://www.python.org/downloads/ and check "Add python.exe to PATH".
echo Also disable Store aliases: Settings ^> Apps ^> Advanced app settings ^> App execution aliases ^> turn OFF python.exe / python3.exe
pause
exit /b 1

:found
echo Using Python: %REAL_PY%

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %REAL_PY% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    pause
    exit /b 1
  )
)

set VENV_PY=%~dp0.venv\Scripts\python.exe
echo Installing packages...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] pip install failed.
  pause
  exit /b 1
)

echo Syncing zeina-gp trained checkpoints (TrOCR + MLP)...
"%VENV_PY%" sync_zeina_models.py
if errorlevel 1 (
  echo [WARN] Zeina checkpoint sync failed — copy zeina_results manually or set ZEINA_RESULTS_DIR.
)

echo Training local fallback personality MLP...
"%VENV_PY%" scripts\train_mlp.py --samples 1500 --epochs 80

echo.
echo Setup complete. Start the AI engine with: .\start-ai.bat
pause
