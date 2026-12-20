# Market Brain

A local-first research engine that runs **point-in-time prediction tests** on Indian indices.
A central **Brain** agent coordinates specialist agents. For every trading day in history it
predicts the next 1 and 5 sessions using only what was knowable at that day's close. It stores
each prediction in a tamper-evident ledger, checks it against what actually happened, and
learns from the result.

> This is a research and simulation tool. It is not investment advice, and a good backtest is
> not a promise of future results.

---

## 0. The easy way: the Market Brain app (free)

Everything below can also be done from a simple app in your browser or on your phone,
with no commands to type.

**On a Windows PC**

1. Double-click `setup_windows.bat` once. It installs what's needed.
2. Double-click `start_market_brain.bat`. The app opens at http://localhost:8790.
   The window shows a second address (http://192.168.x.x:8790); open that on your phone
   while it's on the same Wi-Fi.
3. Optional: double-click `schedule_daily.bat`. The forecast then runs by itself at 08:40 on
   weekdays and sends your morning message.

**The app's layout** (dark design modelled on the Proton VPN app): on the left, a search box (Ctrl+F), Today / Ask / Track record (Ctrl+1/2/3) and your list with filters; in the middle, a big call for the selected item with a gauge (chance up / within / down), one main button and a status strip; on the right, 10-year test, Message, Simple/Technical view and Settings. On a phone the right rail becomes a bottom bar. The previous design is still at `/classic.html`.

**The app's sections**

| Tab | What it does |
|---|---|
| Today | Bullish 🐂 / Bearish 🐻 / Sideways ↔️ / No clear call ⚖️ for your list, with reasons. Has a Simple ↔ Technical switch and filters (name, index or stock, NSE/BSE, call). |
| Ask | Any NSE/BSE index or stock and any move size (e.g. "Reliance ₹2", "Tata Motors 1%"): get a forecast now, or run the 10-year test for it. |
| 10-yr test | Each tested instrument: how often the tool was right vs. a simple guess, since-2023 check, placebo, and the full report. |
| Track record | Every saved forecast, scored ✅/❌ after the close. |
| Settings | Your list, forecast time, and the morning message. |

**Morning message: just Bullish or Bearish, on WhatsApp or email (free)**

Open Settings → Morning message, fill in one or more channels, then Save and press "Send a test
message". Example:

```
*Market Brain* - next session after 2026-12-18
• Nifty 50: BULLISH 🐂 - up 5 points+: 62% · down 5 points+: 35%
• BSE Sensex: NO CLEAR CALL ⚖️ - up 5 points+: 58% · down 5 points+: 41%
• Tata Motors PV (TMPV): SIDEWAYS ↔️ - up 1%+: 33% · down 1%+: 21%
Forecast, not a promise. Research & paper testing only - not advice.
```

| Channel | Free setup |
|---|---|
| WhatsApp | CallMeBot (free for personal use). Get the bot's current number from callmebot.com/blog/free-api-whatsapp-messages (it changes from time to time) and save it in your contacts. Send it `I allow callmebot to send me messages` on WhatsApp; it replies with your API key. Enter your own number with country code (+91…) and the key. If no key arrives, try again after 24 hours. |
| Email | Gmail: turn on 2-step verification, create an *App password* (Google Account → Security → App passwords), then use smtp.gmail.com, port 587, your Gmail address, and the 16-letter app password. |
| Telegram | Message @BotFather → /newbot to get a token. Send your bot "hi", then open `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your chat id. |
| ntfy | Install the ntfy app and subscribe to a hard-to-guess topic name. Enter the same name here. |
| Android app | The APK shows its own notification; nothing to set up. |

Keys are saved only in `state/settings.json` on your computer and are shown masked in the app.
Official WhatsApp Business API messages cost money, so they are not used.

**Android APK.** See `deployment/android/README.md`. Run `deployment\android\build_apk.bat`
on the PC; it reuses the Android tools from your Personal AI OS build
(`%USERPROFILE%\pai-android-tools`). Copy `Downloads\MarketBrain.apk` to the phone. The app can
(a) run the whole engine on the phone, (b) open the app on your PC, or (c) open the free online
copy. Long-press Back to switch.

**Free online copy (GitHub).** See `cloud/README.md`. GitHub Actions runs the forecast at 08:40
IST on weekdays and publishes a read-only copy to GitHub Pages. Notification keys go in the
repository's Secrets. It is free on a *public* repository.

**Cost:** everything is free. The only optional paid part is the chat analyst (`python -m brain
agent chat`), which needs a Claude API key. The app does not use it.

---

## 1. Quick start

Requires Python 3.10+.

```bash
pip install -r requirements.txt          # numpy, pandas, scikit-learn, scipy, matplotlib
python -m brain demo                     # SYNTHETIC data -> full walk-forward test + HTML report
python -m unittest discover -s tests -v  # leakage tests (run these before trusting anything)
```

Open `reports/report_<run>.html` in a browser. The demo takes about 4 minutes on a laptop.

Optional extras: `pip install lightgbm yfinance`. LightGBM replaces sklearn's gradient
boosting automatically, and yfinance enables `python -m brain fetch`.

## 2. Using real data

Put CSV files in `data/`. Column names are matched loosely, so NSE downloads work as they are.
Both ISO dates (`2024-01-31`) and NSE dates (`31-Jan-2024`) are read correctly.

| File | Columns | Source | Lag applied |
|---|---|---|---|
| `nifty50.csv` (required) | date, open, high, low, close, [volume] | NSE Indices historical data | 0 |
| `india_vix.csv` | date, close | NSE | 0 |
| `sp500.csv`, `us10y.csv`, `dxy.csv`, `crude.csv` | date, close | FRED / Yahoo | 1 day (US closes after India) |
| `usdinr.csv` | date, close | RBI reference rate | 0 |
| `fii_dii.csv` | date, fii_net, dii_net | NSE FII/DII reports | 1 day (published late evening) |

Any file you leave out simply drops its features. The lags are set in `brain/config.py`
(`extra_series`). If you are unsure when a value is published, choose the larger lag.

```bash
python -m brain fetch --start 2015-01-01   # optional: Yahoo daily data (cross-check against NSE)
python -m brain run                        # research run, final holdout LOCKED
python -m brain live                       # train on everything, predict after the latest close
```

## 2a. Pre-open mode (best result so far)

Set `"prediction_time": "pre_open"` (see `config_real_preopen.json`) and run the agent at about
08:45 IST, after updating the data, instead of after the close. The forecast can then use the
previous night's US close, bond yields, crude and the dollar.

On real Nifty 50 data, next-session direction (today's close vs yesterday's close) was:
- **60.4%** in the development period (2017–2022) and **58.1%** in the untouched
  confirmation period (2023–2026), against 53–54% for "always up" (p = 0.002)
- **66.8%** on the 30% most confident days

**Important:** almost all of this edge is in the opening gap. Direction from the *open* to the
close is only 48.9%, so you can't trade it by buying at the open. Use it as a pre-market
forecast and risk input. See `experiments/improve_direction.py` for the full protocol.

## 2b. Geopolitics, government decisions and economic events (tested)

Two optional feature groups, `"events"` and `"geopolitics"`:
- **events:** RBI MPC decisions, the Union Budget, election results, the first session after exit
  polls and US Fed (FOMC) decisions. All are scheduled in advance, so there is no look-ahead. In
  pre-open mode, an FOMC decision from the previous night is treated as known.
- **geopolitics:** the Caldara–Iacoviello daily Geopolitical Risk index (`data/gpr_daily.csv`). It
  is published weekly on Mondays, so each forecast sees only values that were already released.

Result on real Nifty data: neither group improved direction accuracy significantly. Events took
the development period from 60.4% to 61.1% (p = 0.34) and confirmation from 58.1% to 58.2%.
Geopolitics took confirmation from 58.1% to 58.2% (p = 1.0). The overnight US close and global
prices already reflect most of this news. The events still matter for risk: event sessions moved
about 25% more than other sessions. The daily briefing therefore lists the scheduled events
coming up in the next 10 days.

## 2c. Prediction Lab: any NSE/BSE index or stock, X-point or X-% forecasts with reasons

For research and paper testing only. Run it on your own PC; it downloads Yahoo Finance data itself.

```bash
# 1. get data (index or stock + its benchmark + global markets)
python -m brain lab fetch "nifty 50" sensex "tata motors"
python -m brain lab fetch "tata motors" --exchange BSE

# 2. how well does it work? 10-year walk-forward test, no look-ahead, with a placebo check
python -m brain lab backtest "nifty 50" --points 5
python -m brain lab backtest sensex --exchange BSE --points 5
python -m brain lab backtest "tata motors" --points 5          # NSE (TMPV.NS)
python -m brain lab backtest "nifty 50" --pct 2                # +/-2% instead of points

# 3. every trading day, ~08:45 IST (before the open): forecast + reasons, and score yesterday's forecast
python -m brain lab daily "nifty 50" sensex "tata motors" --points 5
#    -> reports_lab/review.html : today's forecasts with reasons + every past forecast vs the actual close
```

Each forecast gives **P(up >= X)**, **P(down >= X)** and **P(within ±X)**, an expected move and 80%
range in points, and the reasoning:
- the main drivers, with their actual values (for example "S&P 500 last session −1.2%, pushes DOWN")
- the market regime
- the most similar past days and what happened next
- how often the tool was right at this confidence level, counting only earlier days
- upcoming RBI, Fed and Budget events
- caveats

**Two versions of every forecast:**
- **Simple version, for anyone.** For example: "Nifty 50 - BULLISH 🐂, more likely to go UP.
  Chance it goes up by 5 points or more: 62 in 100. Why: the US stock market went up 1.4% last
  night, which usually helps prices go up." Stocks are shown in ₹, for example "Reliance down by
  ₹2 or more". Confidence (low, medium or high) is based on how often the tool was right before
  at the same confidence. A warning appears when a symbol did not pass its 10-year test.
- **Technical version.** Probabilities, the model's main drivers with their values, the regime,
  similar past days, reliability statistics and caveats.

**Filters on the review page:**
- search by name or symbol
- indices or stocks
- NSE or BSE
- bullish, bearish or uncertain calls
- Simple, Technical or both versions

Filters can be set from the link, for example `review.html?name=tata&view=simple`.
**Per-symbol thresholds:** `python -m brain lab daily "nifty 50" sensex "tata motors:5" "reliance:2" --points 5`

The **review page** stays in sync with the real market. Each day it scores the previous forecasts
against the actual close. The forecasts are kept in a hash-chained journal, so they can't be edited
after the fact.

Symbols: `nifty 50`, `sensex`, `bank nifty`, `tata motors` (TMPV; it carries the old TATAMOTORS
history, adjusted for the Oct 2025 demerger), `tata motors cv` (TMCV, listed Nov 2025), or any NSE
symbol (`RELIANCE`, `INFY`...). Add `--exchange BSE` for the BSE listing; the benchmark switches to
Sensex. Note that Yahoo's BSE history for many single stocks only starts in late 2026.
Corporate actions (splits, demergers) are adjusted. Unexplained overnight gaps over 20% are flagged.

In the chat analyst (`python -m brain agent chat`) you can ask things like "Forecast Tata Motors
for tomorrow with 5-point threshold and explain why". It calls `lab_predict` and
`lab_backtest_summary`.

## 2d. Bigger moves, strong calls, 80/90% ranges, world markets and news (Dec 2026)

Every forecast now also shows:

- **How big could the move be?** Chances of moving up or down by 5–10, 10–20, 20–50, 50–100, 100–200,
  200–300 and 300+ points (steps scale with each instrument: Sensex goes to 1,000+, shares in ₹ or %).
  The size pattern is learnt on 2017–22 and was checked on 2023–26: predicted and actual frequencies
  match within about 1 point at every step.
- **⭐ Strong calls.** The tool marks only its most confident days. The confidence cut-off is fixed on
  2017–22 (where those days were right 75%+) and then checked untouched on 2023–26:

  | | Strong-call days since 2023 | Right since 2023 | All days since 2023 |
  |---|---|---|---|
  | Nifty 50 (±5 pts) | 37 (~9 a year) | 68% | 58% |
  | Sensex (±5 pts) | 63 (~16 a year) | 73% | 58% |
  | Tata Motors, Reliance | none: no level reached 75% in 2017–22 | – | – |

  Honest limit: no confidence level gives 80–90% direction accuracy on enough days. The very top
  (about 2% of days) reached ~80% in 2017–22 but 68–75% afterwards.
- **Where it should close (the 80–90% part).** "8 days in 10 it closes between A and B" and "9 days in
  10 between C and D". Checked since 2023: right on 80% and 90–91% of days for every instrument.
- **🌍 World markets.** Japan, Hong Kong, China, Korea, UK, Germany, Nasdaq, Dow, S&P 500, US VIX, gold,
  silver, copper, crude, dollar, rupee and US yields, each with what it did before the forecast and what
  Nifty/Sensex/the share usually did the next session after similar moves (last 10 years). As *model
  inputs* they were tested with a pre-registered rule (`experiments/WORLD_PROTOCOL.md`): +0.5 to +1.4
  points, consistent but below the bar, so they are shown as reasoning and not used in the percentages
  (`experiments/WORLD_RESULTS.md`).
- **📰 News & emotion.** Free feeds (Google News, Economic Times, Moneycontrol) read each morning; each
  headline is tagged (layoffs, acquisition/merger, new product launch, results, beat/miss, outlook,
  rating up/down, big order, probe/penalty, fraud, management change, stake sale, buyback/dividend,
  plant shutdown/strike, RBI/government policy, war/tariffs, foreign flows) and scored for tone. Big-event
  days get a warning that moves may be bigger than usual. News is **not** in the percentages (no free
  10-year dated news to test it); it is saved with every call so its value can be measured after a few
  months. Switch it off in Settings → "Read today's news".
- The morning message adds ⭐ strong calls, the likely size and the 9-in-10 range.

## 2e. Prediction-only web version: live prices, alerts, compare, your own guesses, weekly report, access from anywhere

The app now looks like a broker app (Kite / Angel One) but has **no buy/sell features**: an index bar, a
watchlist with price and change, each stock or index with a candlestick chart (1D–5Y), Overview
(open/high/low, volume, 52-week range, returns), Technicals (20/50/200-day averages, RSI, trend),
Reliability (robustness grade A–D with four checks), World and News tabs.

**Default list (20):** Nifty 50, Sensex, Bank Nifty; Nifty IT, Pharma, Auto, FMCG, Metal, PSU Bank (±0.5%);
Reliance, HDFC Bank, ICICI Bank, Infosys, TCS, Bharti Airtel, SBI, L&T, ITC, HUL, Tata Motors (±1%).
The first `schedule_daily.bat` / `web daily --ensure-tests` run downloads their data and runs each 10-year
test once (several minutes each, so allow an hour or two the first time).

**Live prices: several sources, so prices keep coming when one source fails** (`brain/web/feeds.py`).
Order: Angel One SmartAPI (real time, your own account) → Yahoo Finance (free) → the last close. The
safeguards:

| Problem | What the app does |
|---|---|
| A source is down or blocked | Uses the next source in the order. After 3 failures in a row that source is rested for 5 minutes and retried automatically |
| Rate limits | Angel quotes are fetched up to 50 symbols per call, about one call a second. Results are cached for 20 s |
| A frozen price during market hours | A quote older than 10 minutes is marked "stale" and the next source is tried |
| Two sources disagree | Indices are cross-checked with Yahoo every few minutes. A gap over 0.5% is shown on screen |
| Angel login | Client code + MPIN + a TOTP code the app works out itself. At most 3 logins a day (avoids lock-out). Only the login and market-data calls are used, never orders |
| Where your keys are kept | Only in `state/settings.json` on this PC. They are masked in the app and never exported |
| Forecast integrity | Live prices are display-only. The models always use daily closes, so the 10-year tests stay free of look-ahead |

Each price shows where it came from: "Angel One · live", "Yahoo · 2 min old" or "Closing price · 18 Dec".
Set it up under Settings → Live prices → Angel One SmartAPI. You need an API key (create an app at
smartapi.angelone.in), your client code, your MPIN and the TOTP secret (smartapi.angelone.in/enable-totp).

**Alerts** (Alerts page): ⭐ a strong call appears, 🔄 a call flips between bullish and bearish, 📰 big
news, 🔔 a price crosses a level you set (checked every minute while prices are live). Each alert fires
at most once a day and is sent by WhatsApp, email, Telegram or ntfy.

**Compare two:** two charts starting at 100, plus returns, 52-week position, trend, the next-session
call and the robustness grade side by side.

**Trade (paper test)** (was "My guesses"): give your own Up/Down for any item before 09:15 (it locks then). After the
close it is scored against the market, next to the tool and the "always up" guess.

**Weekly report:** every Saturday at 09:05 (`schedule_daily.bat`, or the GitHub cloud job). It covers
the calls checked, how many were right, strong calls, your guesses, accuracy since the start and next
week's scheduled events. It is sent on your channels and shown on the Weekly page. Run it by hand
with `python -m brain web weekly`.

**Access from anywhere**
1. *Always on:* the free GitHub copy (`cloud/README.md`) updates every weekday at 08:40 and on Saturday,
   even when the PC is off. It is read-only.
2. *The full app from your phone:* on the PC, open Settings → Access from anywhere → set a PIN (6+
   digits), then run `start_anywhere.bat`. It starts a free Cloudflare quick tunnel and prints a
   `https://….trycloudflare.com` address. Visitors from the internet must enter the PIN; five wrong
   tries lock it for 10 minutes. With no PIN set, remote access is blocked. For a fixed address use a
   named Cloudflare tunnel on your own domain.
3. *Private:* install Tailscale (free) on the PC and your phone, then open `http://<pc-name>:8790`.

## 2f. Web, Android and iPhone versions (Dec 2026)

- **Web:** the same app as a hosted web page (a read-only snapshot), plus the free GitHub Pages copy
  that refreshes every weekday morning (`cloud/README.md`).
- **Android APK:** `deployment\android\build_apk.bat` on the PC, or free in the cloud with
  `.github/workflows/android.yml` (Actions → Build Android APK). It uses Python 3.10 on the phone.
- **iPhone/iPad:** add the web address to the Home Screen from Safari (it works today), or build the
  native app in `deployment/ios` free on GitHub's macOS machines (`.github/workflows/ios.yml`) and
  install it from Windows with Sideloadly or AltStore using a free Apple ID (reinstall every 7 days).
  See `deployment/ios/README.md`.
- **Logo:** `deployment/logo.svg` / `logo-1024.png`: rising bars with a trend line on deep navy. The
  app's icons are clean line icons instead of emoji.

## 2g. Learn the basics (Dec 2026)

A plain-words page (side menu "Learn the basics", ctrl+6, or the link on the summary page) for people new to markets:
reading a forecast, how bullish and bearish days usually look, why charges can eat a correct forecast
(STT 0.05% futures / 0.15% option premium from 1 Apr 2026), a cost and break-even calculator, lot sizes and money
needed per lot (Nifty 65, Bank Nifty 30, Fin Nifty 60, Sensex 20 → 25 from Jan 2027), market hours and rules,
and a glossary. Index forecasts also show a one-line "real-money check": the charges for one futures lot,
in points, next to the most likely move. Education only; the app never places orders.

## 2h. Trade (paper test), 10-year strategy test, self-learning, trends & geopolitics (Dec 2026)

- **Trade (paper test)** (was "My guesses"): the page now opens with a 10-year paper-trade replay of the tool's own
  calls, after all Indian charges (`brain/lab/strategy.py`). Morning (08:45) calls are traded 09:15 open -> close;
  evening (after_close) calls close -> next close. Size: 1 futures lot (Nifty 65, Sensex 20, Bank Nifty 30) or
  Rs 2 lakh of shares. Rules: every call, confident (55%+), strong only, self-learning filter, self-learning pick,
  always buy. "Worked" needs net profit in BOTH 2017-22 and 2023+ and beating always-buy on 2023+.
  Runs after every 10-year test and every Saturday (`python -m brain web strategy`).
- **Self-learning** (`brain/learn.py`): after each daily run it re-scores its own record by market condition,
  India VIX, geopolitical risk (GPR index) and confidence, writes plain-words lessons (only real gaps: 60+ days
  and > 2 standard errors) to `state/learning.json` and a dated log, and gives today's call a trust note
  (normal / good / caution). Models already retrain on schedule and on drift. Lessons adjust trust, not the
  tested percentages.
- **Trends & geopolitics** (`brain/geo.py`): each morning scans free Google News feeds for geopolitics, government
  and RBI/SEBI, global macro, trade and tariffs, FII flows and market trends; tags sector themes; reads the daily
  GPR index; gives a risk level. Shown on the forecast and News tab; saved in the journal for later measurement.

Findings (Dec 2026): morning calls are ~59% right close-to-close but ~50% open-to-close, so they did not pay as
intraday trades after charges. Evening calls held overnight: Nifty "confident calls" +Rs 3.4 lakh over 10 years
and +Rs 1.16 lakh on 2023+ (1 lot, after charges); Sensex mixed. The self-learning filter changed accuracy by
only a point or two either way, so it is used as a trust note, not to change calls.

## 2i. Before the bell: markets that trade before the Indian open (Dec 2026)

`brain/premarket.py`, shown on the summary page, on each forecast (short version) and at the top of the
World tab (full timeline, IST): last night's Europe and US closes (FTSE, DAX, S&P 500, Nasdaq, Dow, US VIX),
round-the-clock prices (Brent, gold, silver, copper, dollar index, US 10-year, rupee), live US index futures,
and this morning's Asian opens (Australia 04:30, Japan and Korea 05:30, Hong Kong and China 07:00 IST).
For each: latest move, how often the Indian index closed up in the next session after a similar move over
10 years, the link strength, and whether it is one of the model's inputs. Tiny moves and Asian markets not
yet open are left out of the overall lean. On the PC/cloud run, live quotes fill in Asia's opening gap.
Finding: the Asian opening gaps (known by 07:00 IST) track Nifty's next session closely (Hang Seng +0.37,
KOSPI +0.29, Nikkei +0.28 vs S&P 500 +0.26) and are not yet model inputs: a candidate for a pre-registered test.

## 2j. World markets page, market moods, going against the market (Dec 2026)

- **World markets** (side menu, ctrl+7, "Markets" on the phone bar): every market the tool watches, filterable by
  India / Asia / Europe / US / commodities / currencies & rates. Each card: last price, day move, 1W/1M/3M/1Y,
  60-day sparkline, trend (bullish / bearish / sideways; rising / falling for VIX, dollar, yields and the rupee,
  with what that usually means for Indian shares), link to Nifty and the tool's call for Indian indices.
  The full "Before the bell" timeline is at the bottom. Trend rule: bullish = above the 50-day average and
  (above the 20-day average or up over the month); bearish = the opposite (`brain/web/boards.py`).
- **Main page:** "Market moods" lists markets under Bullish / Bearish / Sideways, and "Going against the market"
  lists shares moving opposite to their index (Nifty 50, or Sensex for BSE shares) over a day, week, month or
  3 months, or whose call disagrees with the index call. Tapping one opens the share's new **Vs market** tab:
  six-month chart of share vs index (both rebased to 100), beta, correlation, share of days it went the other
  way in the last 60, share vs index by period, the last 10 sessions, and news events as possible reasons.
- API: `/api/board`, `/api/vsmarket?key=`; the online copy has `data/board.json`, `data/vsmarket_<KEY>.json`.

## 2k. Asian openings adopted as a model input; 14 instruments re-tested (20 Dec 2026)

Pre-registered test (`experiments/ASIA_PROTOCOL.md`, results in `ASIA_RESULTS.md`): adding the opening gap of
Nikkei, KOSPI, Hang Seng and Shanghai on the forecast morning (all open by 07:00 IST) raised 2017-22 accuracy
from 60.2% to 66.9% (Nifty) and 59.5% to 67.3% (Sensex); 2023+ from 58.0% to 60.1% and 59.7%; log loss better;
a placebo with yesterday's gaps showed no gain. Adopted for every pre-open forecast (`brain/lab/asia.py`,
`USE_ASIA` in backtest.py). The live morning run needs that morning's Asian bars (fetch after ~07:00 IST);
if they are missing the input is 0 and the forecast falls back toward the old model.

10-year direction accuracy now (all days / 2023+): Nifty 64.2 / 60.1, Sensex 64.2 / 59.7, Nifty Bank 61.7 / 59.7,
Tata Motors 59.1 / 57.3, ICICI Bank 58.7 / 55.1, Infosys 58.4 / 58.4, Reliance 57.3 / 55.0, HDFC Bank 56.3 / 54.9,
L&T 56.3 / 52.4, SBI 54.8 / 53.6, Bharti Airtel 53.9 / 52.6, ITC 53.9 / 51.6, TCS 53.3 / 50.1, HUL 52.4 / 50.3.
Open-to-close accuracy is still ~48-53%, so the edge remains in the opening gap, not intraday.
Share data for the 9 Nifty top-10 stocks, the six sector indices and Australia's ASX 200 was fetched via the
browser on the PC (`market_brain_shares_bundle.txt`, imported with `lab import-bundle`).

## 2l. Over-the-air (OTA) updates (Dec 2026)

Every change pushed to your GitHub repository reaches every device without reinstalling:
- `.github/workflows/release.yml` (on each code push): stamps the version, runs the tests, builds
  `market_brain_code.zip` + `manifest.json` (version, SHA-256 fingerprint, notes) into the release named **ota**.
- **PC:** Settings -> App updates -> Update now (checks the fingerprint, keeps a backup in `.ota_backup/`,
  "Undo last update" restores it). The app also checks at start and shows an "Update available" banner.
- **Android (on-phone mode):** `mb_boot.py` downloads and verifies the update in the background and uses it from
  the next start. A version that fails to start (twice) is rolled back automatically to the last good one and
  never retried. Native shell changes (rare) build a new APK (`android.yml`, release **apk-latest** with
  `apk.json`); the app offers to download it.
- **Websites:** `daily.yml` also runs on every code push: GitHub Pages and the `site` branch (for Cloudflare
  Pages: connect the repo, production branch `site`, no build command, output `/`). Open pages show a
  "new version - reload" banner (`version.json`). The iPhone app shows the website, so it is always current.
- Update source = `owner/repo`: set in Settings -> App updates, or baked into the package (`brain/UPDATE_SOURCE`),
  or `deployment/update_repo.txt` for APK builds. Only HTTPS downloads from that GitHub repository are accepted.
  The repository must be public for phones to download updates without a login (no secrets are stored in it).

## 3. Commands

| Command | What it does |
|---|---|
| `demo` | Generates synthetic data (with a small planted edge) and runs a full test |
| `run` | Walk-forward research test. The last ~12 months stay locked as a holdout |
| `final` | Evaluates on the holdout. **Permanently logged.** Do this rarely |
| `live` | Prediction for the next sessions after the latest close |
| `replay --date 2020-03-23` | What the Brain knew, predicted, why, what happened and how it adapted |
| `ablate --group psychology` | Tests whether a feature group adds real information (Diebold-Mariano) |
| `compare --champion A --challenger B` | Governance test: promote only if significantly better |
| `verify` | Recomputes the ledger hash chain to detect edited history |
| `runs`, `events` | List logged runs and show the market-structure calendar |

Global options: `--config my.json` (overrides any `BrainConfig` field), `--data-dir`, `--ledger`.

## 3a. The AI agent: historical and future predictions

The agent layer (`brain/agent/`) runs the Brain for you and explains the results.

**Autopilot agent.** Run it once a day after the close:

```bash
python -m brain agent daily        # validate on history + forecast next sessions + score old forecasts
python -m brain agent forecast     # latest future forecast (JSON)
python -m brain agent history      # historical validation vs baselines (JSON)
python -m brain agent track        # forward track record of real forecasts
```

Each cycle:
1. Checks the data and warns if it is stale.
2. **Scores earlier forecasts** whose outcomes have now arrived.
3. Makes **one causal pass over all the data**. That single pass gives both
   - the **historical validation**, scored only on days before the locked holdout, and
   - the **future forecast** after the latest close.

   Each horizon is marked `VALIDATED` only when it beats the base rate significantly on history.
4. Writes the forecast to the **Forward Journal**. It is hash-chained and the first write wins,
   so a forecast can never be changed once the outcome is known.
5. Writes `briefings/briefing_<date>.md` and `reports/agent_report_<date>.html`.

If the data hasn't changed, the cycle reuses the previous result. Use `--force` to re-run.

The Forward Journal is the only fully clean test. Backtests can be tuned, but forecasts written
before the outcome can't. Expect about 60 or more scored forecasts per horizon before reading
anything into them.

**Schedule it** (any time after about 19:30 IST, once data is updated):
- Linux/macOS cron: `0 20 * * 1-5 cd /path/market_brain && python -m brain agent daily >> agent.log 2>&1`
- Windows Task Scheduler: action `python`, arguments `-m brain agent daily`, start in the project folder.

**Conversational analyst** (optional, uses the Claude API):

```bash
pip install anthropic
set ANTHROPIC_API_KEY=...            # Windows (use export on macOS/Linux)
python -m brain agent chat           # interactive
python -m brain agent ask "What did you predict on 2020-03-23 and what happened?"
```

The analyst decides which Brain tool to call: forecast, validation, replay, track record,
ablation, champion/challenger, integrity check or data status. It then explains the result in
plain language. It **never predicts markets itself and never states a number that isn't in a
tool result.** A language model trained on later data already "knows" how past events turned
out, so letting it predict would leak the future into the tests. The default model is
`claude-sonnet-5-5`. Change it with `--model` or the `MARKET_BRAIN_MODEL` environment variable.

## 4. How the Brain thinks, every day and for every horizon

```
           ┌─────────────────────────── BRAIN (brain/brain.py) ───────────────────────────┐
 data ──►  │ 1 LearningAgent   mature predictions whose horizon expired → update weights,   │
           │                   calibration, range; Page-Hinkley + CUSUM drift detection    │
           │ 2 Retrain         on schedule (21d) or on drift; purged + embargoed training   │
           │ 3 RegimeAgent     Gaussian HMM, FILTERED probabilities only (no smoothing)    │
           │ 4 Experts         logistic · gradient boosting · random forest · analogue kNN │
           │                   + base-rate "I don't know" expert                           │
           │ 5 EnsembleRouter  dynamic Mixture of Experts: regime-conditional exponential  │
           │                   weights, shrunk to equal until evidence builds, quarantine  │
           │ 6 RiskAgent       temperature calibration, adaptive 80% range, abstain rule   │
           │ 7 LedgerAgent     hash-chained record written BEFORE the outcome exists       │
           │   GovernanceAgent holdout lock, trial counting, champion/challenger tests     │
           └──────────────────────────────────────────────────────────────────────────────┘
```

Each prediction stores direction probabilities (up, sideways, down), expected return, an 80%
range, volatility, regime, expert weights, top linear factors, the 5 closest historical
analogues and a plain-language **trace** from each agent.

## 5. Safeguards built in (from the review)

- **No look-ahead:** feature rows never change when future data is removed or altered
  (`tests/test_no_lookahead.py`). The full pipeline is tested the same way.
- **Purging and embargo:** a training label must be fully known at prediction time, plus a 2-day gap.
- **Filtered HMM:** regime probabilities use only past observations.
- **Volatility-scaled sideways band:** |return| < 0.25·σ·√h, so class balance doesn't shift with the VIX.
- **Rolling holdout:** the last ~12 months are excluded from validation scores. As new data
  arrives, the window moves forward, so the Forward Journal is the long-run clean test.
- **Locked holdout and trial counting:** every run is logged, and the Deflated Sharpe Ratio uses that count.
- **Benchmarks are always reported:** random, climatology (base rate), persistence and logistic regression.
- **Abstention:** the Brain says `UNCERTAIN` when its edge is small or drift was just detected.
- **Market-structure calendar:** SEBI F&O changes (20 Nov 2024) and the NSE move to Tuesday expiry
  (1 Sep 2025) are verified. Other entries are marked *verify*. Expiry features follow the calendar.
  Era flags are opt-in (`"structure"` group) because they behave like time dummies.

## 6. Reading the report

1. **Does it beat simple baselines?** Look at log loss against climatology and the
   Diebold-Mariano p-value. A higher accuracy number alone means little.
2. **Skill over time and by regime.** A real edge should hold in more than one regime.
3. **Calibration.** Points should sit near the diagonal.
4. **Accuracy vs coverage.** This shows whether the most confident days are actually better.
5. **Economic test.** Results are after costs. A Deflated Sharpe probability below 0.95 means
   the result can't be told apart from luck.

**About the demo:** the synthetic data has a small planted edge. The demo shows what an honest
result looks like: the ensemble beats the persistence baseline but is *not significantly* better
than the base rate on log loss, even though the simulated Sharpe looks attractive. That gap is
exactly what the governance checks are there to expose.

## 7. Roadmap (not built yet)

| Phase from the architecture | Status |
|---|---|
| Historical data foundation, point-in-time features | Built (daily) |
| Regime + change detection | Built (HMM, Page-Hinkley, CUSUM) |
| Dynamic ensemble, calibration, abstention | Built |
| Walk-forward simulation, replay, governance | Built |
| GARCH/EGARCH volatility expert | Next: `pip install arch`, add as a volatility input |
| News/NLP sentiment | Planned. Must use models with a training cutoff *before* each test period |
| TFT / LSTM experts | Planned as challengers via `compare`, only if they beat the core |
| Intraday 5/15/60-min engines | Needs licensed intraday history |
| Web app (PC + phone), Android APK, free GitHub cloud, WhatsApp/email summary | Built (APK not yet compiled on a real PC) |
| AI agent: autopilot, forward journal, conversational analyst | Built |

## 8. Project layout

```
brain/
  config.py        all knobs (logged with every run)
  data.py          loaders, as-of alignment, publication lags, synthetic generator
  events.py        market-structure calendar (SEBI / NSE changes)
  features.py      technical, volatility, global, flows, psychology index, calendar
  brain.py         the orchestrator
  agents/          regime, experts, router, risk, learning, ledger, governance
  evaluation.py    log loss, Brier, ECE, DM test, deflated Sharpe, coverage curves
  report.py        self-contained HTML report
  cli.py           command line
  agent/
    journal.py     Forward Journal of real forecasts (hash-chained, scored automatically)
    tools.py       the tools every agent uses (forecast, validation, replay, track record ...)
    autopilot.py   the daily cycle and briefing
    chat.py        conversational analyst (Claude API tool use)
  lab/             Prediction Lab: any NSE/BSE symbol, 10-year tests, daily forecast + reasons
  notify.py        free Bullish/Bearish summary: WhatsApp (CallMeBot), email, Telegram, ntfy
  alerts.py        strong call / flip / big news / price-level alerts
  weekly.py        Saturday weekly report
  web/feeds.py     multi-source live prices (Angel One SmartAPI, Yahoo, last close) with safeguards
  web/market.py    quotes, 52-week figures, returns, technicals, candles
  web/             the app: server.py (JSON API), export.py (online copy), static/ (pages)
deployment/android/ APK project (WebView + Python, Personal AI OS recipe), build_apk.bat
.github/workflows/daily.yml, cloud/   free GitHub cloud forecast + online copy
setup_windows.bat, start_market_brain.bat, schedule_daily.bat, start_anywhere.bat
tests/test_no_lookahead.py, tests/test_agent.py
```
