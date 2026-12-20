@echo off
rem Builds the Market Brain Android app (APK) on this PC - free, no Android Studio needed.
rem Reuses the tools your Personal AI OS build already installed in %USERPROFILE%\pai-android-tools
rem (Java 17, Android SDK 34, Gradle 8.9). If they are missing it downloads them once (about 1 GB).
rem The finished file is copied to your Downloads folder as MarketBrain.apk.
setlocal EnableDelayedExpansion
set "T=%USERPROFILE%\pai-android-tools"
set "SDK=%T%\sdk"
set "JDK=%T%\jdk"
set "LOG=%~dp0build_log_%RANDOM%.txt"
set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"
set "NET=[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue';"
if not exist "%T%" mkdir "%T%"
> "%LOG%" echo Build started %DATE% %TIME%

rem ---- 1. Java 17 (Eclipse Temurin, free)
if exist "%ProgramFiles%\Android\Android Studio\jbr\bin\java.exe" if not exist "%JDK%\bin\java.exe" set "JDK=%ProgramFiles%\Android\Android Studio\jbr"
if not exist "%JDK%\bin\java.exe" (
  echo [1/4] Downloading Java 17 ...
  %PS% "%NET% Invoke-WebRequest -UseBasicParsing 'https://api.adoptium.net/v3/binary/latest/17/ga/windows/x64/jdk/hotspot/normal/eclipse' -OutFile '%T%\jdk.zip'" >> "%LOG%" 2>&1
  if errorlevel 1 goto fail
  %PS% "Expand-Archive -Force '%T%\jdk.zip' '%T%\jdk_tmp'; Get-ChildItem '%T%\jdk_tmp' | Select-Object -First 1 | Move-Item -Destination '%T%\jdk'; Remove-Item -Recurse -Force '%T%\jdk_tmp','%T%\jdk.zip'" >> "%LOG%" 2>&1
  if not exist "%JDK%\bin\java.exe" goto fail
) else (echo [1/4] Java 17 found.)
set "JAVA_HOME=%JDK%"

rem ---- 2-3. Android SDK 34 (Google, free)
if exist "%LOCALAPPDATA%\Android\Sdk\platforms\android-34" if not exist "%SDK%\platforms\android-34" set "SDK=%LOCALAPPDATA%\Android\Sdk"
if not exist "%SDK%\platforms\android-34" (
  if not exist "%SDK%\cmdline-tools\latest\bin\sdkmanager.bat" (
    echo [2/4] Downloading Android command-line tools ...
    %PS% "%NET% Invoke-WebRequest -UseBasicParsing 'https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip' -OutFile '%T%\cmd.zip'" >> "%LOG%" 2>&1
    if errorlevel 1 goto fail
    %PS% "New-Item -ItemType Directory -Force '%SDK%\cmdline-tools' | Out-Null; Expand-Archive -Force '%T%\cmd.zip' '%SDK%\cmdline-tools\tmp'; Move-Item '%SDK%\cmdline-tools\tmp\cmdline-tools' '%SDK%\cmdline-tools\latest'; Remove-Item -Recurse -Force '%SDK%\cmdline-tools\tmp','%T%\cmd.zip'" >> "%LOG%" 2>&1
  )
  echo [3/4] Installing Android platform 34 and build tools ...
  if not exist "%SDK%\licenses" mkdir "%SDK%\licenses"
  > "%SDK%\licenses\android-sdk-license" (echo 24333f8a63b6825ea9c5514f83c2829b004d1fee& echo 8933bad161af4178b1185d1a37fbf41ea5269c55& echo d56f5187479451eabf01fb78af6dfcb131a6481e& echo 84831b9409646a918e30573bab4c9c91346d8abd)
  ( for /l %%i in (1,1,40) do @echo y ) | call "%SDK%\cmdline-tools\latest\bin\sdkmanager.bat" --sdk_root="%SDK%" "platforms;android-34" "build-tools;34.0.0" "platform-tools" >> "%LOG%" 2>&1
  if not exist "%SDK%\platforms\android-34" goto fail
) else (echo [2-3/4] Android SDK found.)
set "ANDROID_HOME=%SDK%"
set "ANDROID_SDK_ROOT=%SDK%"

rem ---- 3b. Python 3.10 for the build (Chaquopy needs the same Python version as the app)
set "PY310="
for /f "delims=" %%p in ('py -3.10 -c "import sys;print(sys.executable)" 2^>nul') do set "PY310=%%p"
if not defined PY310 if exist "%T%\python310\python.exe" set "PY310=%T%\python310\python.exe"
if not defined PY310 (
  echo [3b] Installing Python 3.10 for the build only (into %T%\python310, does not change your normal Python) ...
  %PS% "%NET% Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe' -OutFile '%T%\py310.exe'" >> "%LOG%" 2>&1
  "%T%\py310.exe" /quiet InstallAllUsers=0 TargetDir="%T%\python310" Include_launcher=0 Include_test=0 Shortcuts=0 AssociateFiles=0 PrependPath=0 >> "%LOG%" 2>&1
  del "%T%\py310.exe" >nul 2>&1
  if exist "%T%\python310\python.exe" set "PY310=%T%\python310\python.exe"
)
if not defined PY310 goto fail
echo [3b] Build Python: %PY310%

rem ---- 4. Build
echo [4/4] Building Market Brain (first time: downloads Python for Android and numpy/pandas/scikit-learn, 10-20 min) ...
cd /d "%~dp0webview"
set "SDKP=%SDK:\=/%"
> local.properties echo sdk.dir=%SDKP%
set "JAVA_TOOL_OPTIONS=-Djava.net.preferIPv4Stack=true"
set "GRADLE_OPTS=-Djava.net.preferIPv4Stack=true"
if not exist "%T%\gradle-8.9-bin.zip" (
  echo Downloading Gradle ...
  %PS% "%NET% Invoke-WebRequest -UseBasicParsing 'https://services.gradle.org/distributions/gradle-8.9-bin.zip' -OutFile '%T%\gradle-8.9-bin.zip'" >> "%LOG%" 2>&1
)
if exist "%T%\gradle-8.9-bin.zip" (
  set "GZ=%T:\=/%/gradle-8.9-bin.zip"
  > gradle\wrapper\gradle-wrapper.properties echo distributionBase=GRADLE_USER_HOME
  >> gradle\wrapper\gradle-wrapper.properties echo distributionPath=wrapper/dists
  >> gradle\wrapper\gradle-wrapper.properties echo distributionUrl=file\:///!GZ!
  >> gradle\wrapper\gradle-wrapper.properties echo networkTimeout=300000
  >> gradle\wrapper\gradle-wrapper.properties echo zipStoreBase=GRADLE_USER_HOME
  >> gradle\wrapper\gradle-wrapper.properties echo zipStorePath=wrapper/dists
)
set "TRIES=0"
:build_try
set /a TRIES+=1
set "PYG=%PY310:\=/%"
call gradlew.bat assembleDebug --stacktrace "-PmbBuildPython=!PYG!" >> "%LOG%" 2>&1
if errorlevel 1 if !TRIES! LSS 3 (
  echo Build step failed, retrying ^(!TRIES!/2^) - often just a slow network ...
  timeout /t 20 >nul
  goto build_try
)
if errorlevel 1 goto fail
copy /y "app\build\outputs\apk\debug\app-debug.apk" "%USERPROFILE%\Downloads\MarketBrain.apk" >nul
echo.
echo Done: %USERPROFILE%\Downloads\MarketBrain.apk
echo Copy it to your phone, allow "install unknown apps" for your file manager, and open it.
pause
exit /b 0

:fail
echo.
echo The build did not finish. Send me this file: %LOG%
pause
exit /b 1
