@echo off
rem Starts the Market Brain web app on this PC and opens it in your browser.
rem Your phone can open it too (same Wi-Fi): use the "On your phone" address printed below.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup_windows.bat
".venv\Scripts\python.exe" -m brain web --lan --open
pause
