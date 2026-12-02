@echo off
TITLE Project 04 - Algorithmic Diversity Retrieval Runner
cd /d "%~dp0"

echo ======================================================================
echo  PROJECT 04: AUTOMATED 1-CLICK LAUNCHER
echo ======================================================================
echo.

IF EXIST "venv\Scripts\python.exe" (
    echo [INFO] Found local virtual environment: venv\Scripts\python.exe
    venv\Scripts\python.exe run_all.py
) ELSE (
    echo [INFO] No local venv found. Using system Python from PATH...
    python run_all.py
)

echo.
echo ======================================================================
echo Execution complete. Press any key to exit.
echo ======================================================================
pause
