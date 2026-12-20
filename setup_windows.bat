@echo off
rem One-time setup on Windows: creates a private Python environment and installs the free libraries.
cd /d "%~dp0"
where py >nul 2>&1 && (set "PY=py -3") || (set "PY=python")
echo Creating the Python environment ...
%PY% -m venv .venv || (echo Python 3.10+ is needed: install it free from python.org, tick "Add to PATH", then run this again. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Install failed - check the internet connection. & pause & exit /b 1)
echo.
echo Done. Double-click start_market_brain.bat to open the app.
pause
