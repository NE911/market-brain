# Market Brain for Android (APK)

Same recipe as Personal AI OS: a WebView app with Python inside (Chaquopy, MIT licence). Free.

**Build:** double-click `build_apk.bat`. It reuses `%USERPROFILE%\pai-android-tools` (Java 17, Android SDK,
Gradle 8.9). The finished app is saved to `Downloads\MarketBrain.apk`. Copy it to the phone, allow
*install unknown apps*, and install it.

**First launch** asks where Market Brain should run:
1. **On this phone.** The whole engine runs on the phone: download data, 10-year tests, forecasts,
   reasons and track record. The first forecast for a new share takes a few minutes.
2. **On my PC (same Wi-Fi).** Start `start_market_brain.bat` on the PC and type the address it shows.
3. **Online copy.** Your free GitHub Pages address (read-only daily results, works anywhere).

Long-press Back to switch modes.

**Notifications:** a reminder appears every weekday at about 08:40. Opening the app runs that day's
forecast and shows a *Bullish / Bearish* notification. WhatsApp, email, Telegram and ntfy messages
are set up in the app under *Settings → Morning message*.

**Honest status:** this project could not be compiled in the cloud workspace, which has no Android
SDK, so the first build may need a small fix. If it fails, send the `build_log_*.txt` file it names.

## Update (Dec 2026)
- The app now uses **Python 3.10** on the phone: it is the newest version with Android builds of
  scikit-learn (1.3.2) and scipy (1.8.1) on Chaquopy's package index (3.11 has none). `build_apk.bat`
  installs a private Python 3.10 for the build into `%USERPROFILE%\pai-android-tools\python310` if your
  PC doesn't have one; your normal Python is not touched.
- **No PC tools at all:** push the project to a public GitHub repository and run **Actions → Build
  Android APK → Run workflow**. Download `MarketBrain.apk` from the run or the "apk-latest" release.
- New professional icon (rising bars with a trend line).
