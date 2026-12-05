@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project Python not found. Create .venv and install requirements.txt first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B app.py
if errorlevel 1 pause
