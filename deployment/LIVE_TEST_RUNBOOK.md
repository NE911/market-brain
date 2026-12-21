# Five-day live test: runbook (21, 22, 23, 24 and 28 Dec 2026)

**Correction, 21 Dec:** GitHub's 07:20 schedule fired about 6 hours late on day 1 (it ran 13:26–15:27 IST and correctly locked nothing). So the morning lock stays on the browser-based run through the laptop, and GitHub is the backup and publisher.

**Backup runner: GitHub Actions, `daily.yml`.** It runs:
- **07:20 IST:** `web daily`, which fetches data, retrains and locks the pre-open forecasts. It won't lock after 09:10 IST.
- **16:20 IST:** `lab cycle evening`, which scores, retrains, self-learns and writes `cloud/live/<date>_review.md`.

It skips weekends and NSE holidays. Results are committed to `NE911/market-brain` under `cloud/`, and the website is updated at https://ne911.github.io/market-brain.

**At each scheduled check-in:**
1. Read the GitHub results first with WebFetch:
   - https://github.com/NE911/market-brain/actions
   - raw `cloud/live/<date>_review.md`
   - raw `cloud/latest.json`
2. Report from those results.
3. Use the browser-based runs below only as a fallback, if GitHub's run failed or didn't happen.

NSE/BSE are closed on Fri 25 Dec (Christmas), so the five working days are Mon 21, Tue 22, Wed 23,
Thu 24 and Mon 28 Dec. Research and paper testing only: no orders, no trading.

## Morning (07:35 IST: all Asian markets are open by 07:00 IST; the run takes ~25–30 min and must finish before 09:15)
1. Built-in browser: open `https://query1.finance.yahoo.com/v8/finance/chart/%5ENSEI?range=5d&interval=1d`
   so the page origin is query1.
2. Run `deployment/fetch_recent.js` with javascript_tool. It returns JSON for every ticker on file:
   the last 3 daily bars, including today's opening bar for Japan, Korea, Hong Kong, China and Australia.
3. Write the JSON to `live_bars/<date>_morning.json`.
3a. News (Moneycontrol, ET, Mint, Business Standard, CNBC-TV18, NDTV Profit, plus a Google News search per watchlist name and the geopolitics topics):
    1. Run `python3 -m brain lab news-js`. It prints a JS snippet for each website.
    2. For each website, open a page on that site in the browser, run its JS, and save the returned JSON.
    3. Merge the results and run `python3 -m brain lab news-save <file>`.

    The news module reads these cached feeds (fresh for 12 h) when direct access is blocked.
4. In the background, run `python3 -m brain lab cycle morning live_bars/<date>_morning.json`. It:
   - merges the bars, keeping Asia's still-open bars only for the opening gaps;
   - retrains every model;
   - locks each pre-open forecast in its hash-chained journal.

   It takes about 25–30 minutes for 20 instruments.
5. Re-export the site (`python3 -m brain web export --out site`), then:
   - update the Market Brain artifact;
   - rebuild `market-brain-site.zip` in Downloads;
   - tell the user the calls in a short message.

## Evening (16:15 IST, after the 15:30 close)
1. Same fetch, saved as `live_bars/<date>_evening.json`.
2. In the background, run `python3 -m brain lab cycle evening live_bars/<date>_evening.json`. It:
   - merges the closes;
   - retrains every model on data including today (no new lock);
   - scores the morning's forecasts;
   - runs the after-close Nifty/Sensex forecasts;
   - refreshes the self-learning profiles;
   - writes `reports_live/<date>_review.md`, with every call vs the result and likely reasons.
3. Export, update the artifact and rebuild the zip.
4. Send the user that day's predicted-vs-actual and what was learnt.

## After the last evening (28 Dec)
Write a five-day summary:
- live right % against the 10-year replay;
- the reasons behind the misses;
- whether any learning rule changed.

Save it to the project. Be honest: five sessions (about 100 calls across 20 instruments, which are strongly correlated) can't confirm or rule out the replayed accuracy.

## If something fails
- **Browser pane offline (PC asleep):** say so. A later run can catch up, because each evening fetch carries the last 3 bars. A missed morning means no locked forecast that day; never back-fill one after the open.
- **Morning run still going at 09:15:** forecasts that weren't locked in time are not counted.

## Keeping the phone app and laptop in sync (from 21 Dec)
Both devices open the same online copy, https://ne911.github.io/market-brain/; the APK does this by default.
That copy is built only from the GitHub repo's `cloud/` folder.

- **After a local (fallback) run:** `cycle.morning` and `cycle.evening` call `to_cloud()`, which copies the journals, latest.json, learning and reviews into `cloud/`.
  1. Rebuild `MarketBrain_project.zip` into Downloads.
  2. Ask Neelesh to double-click `update_github.bat`.
  3. The push of `cloud/latest.json` or `cloud/journals/**` rebuilds the site.
- **When GitHub's own scheduled run works:** it commits `cloud/` itself and nothing is needed.
