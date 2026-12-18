@echo off
setlocal
cd /d "%~dp0"
title Local AI Project Server
if not exist ".venv\Scripts\python.exe" (
  echo The local environment is missing. Run setup_windows.bat first.
  pause
  exit /b 1
)
if not defined PORT set "PORT=5003"
if not defined HOST set "HOST=127.0.0.1"
echo Starting local server at http://%HOST%:%PORT%
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" run.py --host %HOST% --port %PORT%
if errorlevel 1 (
  echo.
  echo The server stopped. If the port is busy, close the other program or run:
  echo   set PORT=5103 ^&^& start_windows.bat
)
pause
