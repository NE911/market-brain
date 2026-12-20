@echo off
setlocal
rem ---------------------------------------------------------------------------------------------
rem  Market Brain: put the project on GitHub (NE911/market-brain), one time.
rem  After this, GitHub builds the over-the-air updates, the website (also served by Cloudflare
rem  Pages) and the Android app by itself. Nothing personal is uploaded: your data, settings,
rem  keys and journals on this PC are excluded (.gitignore).
rem ---------------------------------------------------------------------------------------------
set "REPO=https://github.com/NE911/market-brain.git"
set "ZIP=%~dp0MarketBrain_project.zip"
set "DEST=%USERPROFILE%\MarketBrain"
title Market Brain - upload to GitHub
echo.
echo  Market Brain - upload to GitHub (NE911/market-brain)
echo  ---------------------------------------------------
if not exist "%ZIP%" ( echo  MarketBrain_project.zip was not found next to this file. & pause & exit /b 1 )

where git >nul 2>&1
if errorlevel 1 (
  echo  [1/4] Git is not installed - installing Git for Windows with winget ...
  winget install --id Git.Git -e --silent --accept-package-agreements --accept-source-agreements
  set "PATH=%PATH%;%ProgramFiles%\Git\cmd"
  where git >nul 2>&1 || ( echo  Could not install Git. Install it from https://git-scm.com and run this again. & pause & exit /b 1 )
) else ( echo  [1/4] Git found. )

echo  [2/4] Unpacking the project into %DEST% ...
if not exist "%DEST%" mkdir "%DEST%"
powershell -NoProfile -Command "Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%DEST%' -Force"
cd /d "%DEST%\market_brain" || ( echo  Unpacking failed. & pause & exit /b 1 )

echo  [3/4] Preparing the first version ...
if not exist ".git" git init -q
git checkout -q -B main
git config user.name >nul 2>&1 || git config user.name "NE911"
git config user.email >nul 2>&1 || git config user.email "NE911@users.noreply.github.com"
git add -A
git commit -q -m "Market Brain: first upload" || echo  (nothing new to commit)
git remote remove origin >nul 2>&1
git remote add origin %REPO%

echo  [4/4] Uploading. If a GitHub sign-in window opens, sign in and click Authorize ...
git push -u origin main
if errorlevel 1 ( echo. & echo  Upload failed - see the message above. & pause & exit /b 1 )
echo.
echo  Done. GitHub is now building the website, the update package and the Android app.
echo  You can close this window.
pause
