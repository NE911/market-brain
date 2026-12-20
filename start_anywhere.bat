@echo off
rem Open Market Brain from anywhere (phone on mobile data, office PC ...), free.
rem 1) In the app on this PC: Settings -> Access from anywhere -> set a PIN (6+ digits). Visitors from the
rem    internet must enter it; on this PC and your home Wi-Fi no PIN is asked.
rem 2) This script starts the app and a free Cloudflare quick tunnel, which prints a https://....trycloudflare.com
rem    address. Open it on your phone. The address changes each time you run this; for a fixed address see README.
cd /d "%~dp0"
where cloudflared >nul 2>nul
if errorlevel 1 (
  if not exist "%~dp0cloudflared.exe" (
    echo cloudflared was not found. Install it once with:  winget install --id Cloudflare.cloudflared
    echo or download cloudflared-windows-amd64.exe from Cloudflare, rename it to cloudflared.exe and put it in this folder.
    pause
    exit /b 1
  )
  set CF="%~dp0cloudflared.exe"
) else (
  set CF=cloudflared
)
start "Market Brain" cmd /c ""%~dp0.venv\Scripts\python.exe" -m brain web --port 8790"
timeout /t 4 >nul
echo Starting the tunnel - look for the https://....trycloudflare.com line below and open it on your phone.
%CF% tunnel --url http://localhost:8790
