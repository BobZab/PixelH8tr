@echo off
rem Launch PixelH8tr. First run creates a local Python environment and installs dependencies.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setting up Python environment...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)
start "" ".venv\Scripts\pythonw.exe" -m pixelh8tr %*
exit /b 0
:error
echo Setup failed. Make sure Python 3.10+ is installed and on PATH.
pause
