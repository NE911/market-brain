# Free cloud setup (GitHub Actions + GitHub Pages)

Each weekday at 08:40 IST, GitHub's free servers:
1. download fresh data
2. make the forecasts
3. send your Bullish/Bearish summary
4. publish the app (read-only) at `https://<your-name>.github.io/<repo>/`

**One-time setup** (about 10 minutes, free):
1. Create a free GitHub account. Make a **public** repository (GitHub Pages is free for public
   repos) and upload the `market_brain` folder. Do not upload `.venv`, `data_*`, `ledger*` or
   `state` folders.
2. Go to *Settings → Pages → Source:* **GitHub Actions**.
3. Go to *Settings → Secrets and variables → Actions → New repository secret*. Add only the ones
   you use:
   - `MB_WHATSAPP_PHONE`, `MB_WHATSAPP_APIKEY` (CallMeBot)
   - `MB_EMAIL_SMTP_HOST`, `MB_EMAIL_SMTP_PORT`, `MB_EMAIL_USER`, `MB_EMAIL_PASSWORD`, `MB_EMAIL_TO`
   - `MB_TELEGRAM_TOKEN`, `MB_TELEGRAM_CHAT_ID`
   - `MB_NTFY_TOPIC`
4. Go to *Actions → Market Brain daily forecast → Run workflow* to try it now. You can also type a
   share name there to run a 10-year test for it.
5. Edit `cloud/settings.json` to change your list (symbols, exchange, points or pct).

**Notes:**
- Secrets stay in GitHub's encrypted store. They are never written to the repository or the page.
- The public page shows forecasts only. No keys or personal data appear on it.
- GitHub may pause scheduled workflows in repositories with no activity for 60 days. The daily
  commit usually keeps it active; if it stops, press *Run workflow* once.
- Research and paper testing only. Not investment advice.
