@echo off
rem Builds a standalone Windows app (no Python needed) into dist\PixelH8tr\PixelH8tr.exe
rem This script only BUILDS the app. To run it afterwards, double-click dist\PixelH8tr\PixelH8tr.exe
rem (Same settings as the GitHub Actions release build in .github\workflows\release.yml.)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller || goto :error
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --noupx --name PixelH8tr ^
    --icon pixelh8tr\assets\icon.ico --version-file packaging\version_info.txt ^
    --add-data "pixelh8tr\assets;pixelh8tr\assets" ^
    --collect-submodules OpenGL --exclude-module tkinter run_pixelh8tr.py || goto :error
echo.
echo ============================================================
echo  Build finished.
echo  The app is:  %~dp0dist\PixelH8tr\PixelH8tr.exe
echo  Copy the whole dist\PixelH8tr folder anywhere you like.
echo ============================================================
echo.
choice /C YN /M "Launch PixelH8tr now"
if errorlevel 2 goto :end
start "" "%~dp0dist\PixelH8tr\PixelH8tr.exe"
explorer "%~dp0dist\PixelH8tr"
:end
exit /b 0
:error
echo.
echo Build failed - see the messages above.
pause
exit /b 1
