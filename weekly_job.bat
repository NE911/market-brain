@echo off
rem Saturday job: weekly report, then the 10-year paper-trade test and self-learning refresh.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m brain web weekly
".venv\Scripts\python.exe" -m brain web strategy
