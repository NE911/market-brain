@echo off
rem Runs the morning forecast automatically at 08:40 Monday-Friday and sends your Bullish/Bearish summary
rem (WhatsApp / email / Telegram / ntfy as set in the app's Settings), plus a weekly report on Saturday 09:05.
rem The PC must be on at those times.
cd /d "%~dp0"
schtasks /create /f /tn "Market Brain morning forecast" /sc weekly /d MON,TUE,WED,THU,FRI /st 08:40 ^
  /tr "cmd /c cd /d \"%~dp0\" && \"%~dp0.venv\Scripts\python.exe\" -m brain web daily --ensure-tests >> \"%~dp0morning_log.txt\" 2>&1"
schtasks /create /f /tn "Market Brain weekly report" /sc weekly /d SAT /st 09:05 ^
  /tr "cmd /c \"%~dp0weekly_job.bat\" >> \"%~dp0morning_log.txt\" 2>&1"
echo Scheduled. To remove: schtasks /delete /tn "Market Brain morning forecast" /f  and  schtasks /delete /tn "Market Brain weekly report" /f
pause
