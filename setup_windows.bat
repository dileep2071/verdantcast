@echo off
setlocal
cd /d "%~dp0"
title AI Project Setup
echo ============================================================
echo  One-time local Python setup
echo ============================================================
echo.
where py >nul 2>nul
if %errorlevel%==0 (
  set "PYTHON=py -3"
) else (
  set "PYTHON=python"
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv virtual environment...
  %PYTHON% -m venv .venv
  if errorlevel 1 goto :error
) else (
  echo Existing .venv found; using it.
)
echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
echo Installing project requirements. This can take a few minutes.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo Setup complete. Now double-click start_windows.bat.
echo.
pause
exit /b 0
:error
echo.
echo Setup could not complete. Check that Python 3.12 64-bit is installed
echo with "Add python.exe to PATH" enabled, then run this file again.
echo See docs\Installation_Guide.pdf for manual commands.
echo.
pause
exit /b 1
