@echo off
title BoneScan AI Research Workstation
cd /d "%~dp0"
cls
echo =====================================================================
echo              BONESCAN AI - FRACTURE RESEARCH WORKSTATION
echo =====================================================================
echo.
echo [1/3] Checking the Python environment...
set "PY_EXE="
for %%P in (".venv\Scripts\python.exe" ".venv\python.exe" "venv\Scripts\python.exe") do (
    if not defined PY_EXE if exist %%P (
        %%P -s -c "import sys; assert sys.version_info[:2] == (3,10)" >nul 2>&1
        if not errorlevel 1 set "PY_EXE=%%~P"
    )
)
if not defined PY_EXE (
    echo No working Python 3.10 environment. Run setup_environment.ps1 first.
    pause
    exit /b 1
)

echo [2/3] Starting Docker Desktop and the local Orthanc PACS...
echo.

echo [3/3] BoneScan will open after the PACS is ready...
echo       Workstation URL: http://127.0.0.1:8000
echo       API Docs:        http://127.0.0.1:8000/docs
echo.
echo Ctrl+C stops a server started in this window.
echo An existing server is reused and keeps running in its original window.
echo Orthanc keeps running when this backend window is closed.
echo =====================================================================
echo.

"%PY_EXE%" -s start_workstation.py

echo.
if errorlevel 1 (
    echo Launcher reported an error. See the message above.
) else (
    echo Launcher finished. A reused server keeps running.
)
pause
