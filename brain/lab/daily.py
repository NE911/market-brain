"""Daily sync with the real market (paper testing only).

Run each trading day, after updating data:
  * before the open (~08:45 IST) for pre_open forecasts, or after the close for after_close forecasts
It (1) scores earlier forecasts against the actual closes, (2) makes the forecast for the next session with
full reasoning, (3) writes it to a tamper-evident forward journal BEFORE the outcome exists, and
(4) updates reports_lab/review.html so you can check every prediction against the market yourself.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..agent.journal import ForwardJournal
from ..brain import Brain
from ..events import upcoming_events
from . import html as H
from .backtest import make_config, predictions_frame, threshold_text
from .data import GLOBAL, fetch, prepare
from .explain import build_reasoning, mood_of
from . import calibrate as CAL
from .extras import extras_markdown
from ..world import world_panel
from ..news import news_check
from .. import geo as GEO
from .. import learn as LEARN
from .. import premarket as PRE
from .symbols import resolve


FILTER_BAR = """
<div id='filters' style='position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #e4e7eb;z-index:5;
 display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:13px'>
 <b>Filter:</b>
 <input id='f-name' placeholder='Search name or symbol, e.g. tata, nifty, RELIANCE' style='padding:5px 8px;min-width:260px'>
 <select id='f-kind'><option value=''>Index + stock</option><option value='index'>Indices only</option><option value='stock'>Stocks only</option></select>
 <select id='f-ex'><option value=''>NSE + BSE</option><option value='NSE'>NSE only</option><option value='BSE'>BSE only</option></select>
 <select id='f-mood'><option value=''>All calls</option><option value='bullish'>Bullish 🐂 (up)</option>
  <option value='bearish'>Bearish 🐻 (down)</option><option value='uncertain'>Uncertain ⚖️</option></select>
 <select id='f-view'><option value='both'>Simple + technical</option><option value='simple'>Simple only</option>
  <option value='tech'>Technical only</option></select>
 <span id='f-count' class='muted'></span>
</div>"""
FILTER_JS = """
<script>
(function(){
  const $ = id => document.getElementById(id);
  function apply(){
    const q = $('f-name').value.trim().toLowerCase(), k = $('f-kind').value, e = $('f-ex').value,
          m = $('f-mood').value, v = $('f-view').value;
    let shown = 0, all = document.querySelectorAll('section.inst');
    all.forEach(s => {
      const ok = (!q || s.dataset.name.includes(q)) && (!k || s.dataset.kind === k) &&
                 (!e || s.dataset.exchange === e) && (!m || s.dataset.mood === m);
      s.style.display = ok ? '' : 'none'; if (ok) shown++;
    });
    document.querySelectorAll('.simple').forEach(x => { if (!x.closest('section.inst')) return;
      x.style.display = v === 'tech' ? 'none' : ''; });
    document.querySelectorAll('details.tech').forEach(x => { x.style.display = v === 'simple' ? 'none' : ''; });
    $('f-count').textContent = shown + ' of ' + all.length + ' shown';
  }
  ['f-name','f-kind','f-ex','f-mood','f-view'].forEach(id => { $(id).addEventListener('input', apply); $(id).addEventListener('change', apply); });
  const p = new URLSearchParams(location.search);          // e.g. review.html?name=tata&view=simple
  if (p.get('name')) $('f-name').value = p.get('name'); if (p.get('kind')) $('f-kind').value = p.get('kind');
  if (p.get('exchange')) $('f-ex').value = p.get('exchange'); if (p.get('mood')) $('f-mood').value = p.get('mood');
  if (p.get('view')) $('f-view').value = p.get('view');
  apply();
})();
</script>"""


def _validated(inst, thr_tag, timing, out_dir) -> tuple[bool, str]:
    p = Path(out_dir) / f"lab_{inst.key}_{thr_tag}_{timing}_summary.json"
    if not p.exists():
        return False, "no 10-year backtest yet - run `lab backtest` first"
    s = json.loads(p.read_text())["confirm_2023_on"]
    ok = s["direction_accuracy"] > s["always_up"] + 0.02
    return ok, f"2023+ backtest: {s['direction_accuracy']:.1%} vs always-up {s['always_up']:.1%}"


def run_daily(symbols: list[str], exchange="NSE", points=None, pct=None, timing="pre_open", fetch_latest=True,
              out_dir="reports_lab", verbose=True, notify_cfg: dict | None = None, progress=None, news: bool = True,
              record: bool = True) -> dict:
    """record=False: retrain on the newest data and score earlier forecasts, but don't lock a new forecast
    (used after the close, so the next morning's pre-open forecast, with Asian openings, is the one locked)."""
    sections, summary, details, skipped = [], {}, [], []
    geo_scan = None
    for q in symbols:
        # optional per-symbol threshold: "reliance:2" = 2 points for Reliance
        q, _, override = q.partition(":")
        q, _, ex_override = q.partition("@")            # "tata motors@BSE"
        sym_exchange = ex_override.upper() or exchange
        if override.endswith("%"):
            sym_points, sym_pct = None, float(override[:-1]) / 100
        else:
            sym_points, sym_pct = (float(override), None) if override else (points, pct)
        thr = threshold_text(sym_points, sym_pct)
        thr_tag = thr.replace(" ", "").replace("%", "pct")
        inst = resolve(q, sym_exchange)
        if progress:
            progress(f"{inst.name}: {'updating data, ' if fetch_latest else ''}running the 10-year model ...")
        if fetch_latest:
            tickers = [inst.ticker] + ([inst.benchmark] if inst.benchmark else []) + list(GLOBAL.values())
            if verbose:
                print(f"[Lab daily] updating data for {inst.name} ...")
            fetch(tickers, verbose=False)
        try:
            data_dir, notes = prepare(inst)
        except FileNotFoundError as e:          # no data yet (offline first run): skip, keep the rest
            skipped.append({"name": inst.name, "reason": str(e)})
            if progress:
                progress(f"{inst.name}: no data yet - skipped")
            continue
        if timing == "pre_open":                    # this morning's Asian opening gaps (0 until they exist)
            try:
                from .asia import build_gap_files
                build_gap_files(data_dir)
            except Exception:
                pass
        cfg = make_config(inst, data_dir, sym_points, sym_pct, timing)
        b = Brain(cfg, verbose=False)
        out = b.run(label=f"lab-daily-{inst.key}", mode="live")
        led = b._ledger; led.flush()
        hist = predictions_frame(b, out["results"][1])
        last = b.dates[-1]; close = float(b.market["close"].iloc[-1])
        payload = led.prediction(out["meta"]["run_id"], last.date().isoformat(), 1)
        r = build_reasoning(inst, last, close, payload, b.X.loc[last], thr, hist, b.market["close"], timing,
                            upcoming_events(last, 10))
        b.finish({"lab_daily": inst.key})
        valid, why = _validated(inst, thr_tag, timing, out_dir)
        # --- extras: strong call, move-size ladder, 80/90% ranges, world markets, news ---------------
        stem = f"lab_{inst.key}_{thr_tag}_{timing}"
        cal = CAL.load(out_dir, stem)
        if cal is None:
            cal = CAL.fit_from_files(out_dir, stem, sym_points, sym_pct)
        T_pts = sym_points if sym_points is not None else close * sym_pct
        extras = CAL.apply(cal, p_up=r["p_up"], p_down=r["p_down"], close=close, range80=tuple(r["range_points"]),
                           T_pts=T_pts, unit="pts", pct_mode=sym_points is None, kind=inst.kind)
        try:
            world = world_panel(b.market, b.market["close"], last)
        except Exception as e:                      # never block the forecast
            world = {"markets": [], "lines": [], "regions": {}, "error": str(e)}
        if progress and news:
            progress(f"{inst.name}: reading today's news ...")
        nc = news_check(inst.name, inst.ticker, inst.kind) if news else None
        # --- online trends & geopolitics (once per run) and what the tool has learnt about itself ----------
        if news and geo_scan is None:
            if progress:
                progress("Scanning trends and geopolitics ...")
            try:
                geo_scan = GEO.scan()
            except Exception as e:
                geo_scan = {"error": str(e), "topics": [], "themes": [], "risk": "unknown", "gpr": GEO.gpr_now()}
        regime = str(hist["regime"].iloc[-1]) if "regime" in hist and len(hist) else None
        try:
            vix_s = LEARN._side(None, inst.key, "india_vix", "close")
            vix_now = float(vix_s.iloc[-1]) if vix_s is not None and len(vix_s) else None
        except Exception:
            vix_now = None
        gp = ((geo_scan or {}).get("gpr") or GEO.gpr_now(inst.key) or {}).get("percentile_3y")
        lstem = f"lab_{inst.key}_{thr_tag}_{timing}"
        prof = LEARN.load(lstem)
        if prof is None and (Path(out_dir) / f"{lstem}_predictions.csv").exists():
            try:
                prof = LEARN.profile(lstem, inst.key, out_dir)
            except Exception:
                prof = None
        note = LEARN.today_note(prof, regime, vix_now, gp)
        try:                                # markets that trade before the Indian open, with 10-year links
            premarket = PRE.build(inst.key, last)
        except Exception as e:
            premarket = {"error": str(e), "markets": []}
        learning = ({"note": note, "lessons": prof.get("lessons"), "overall": prof.get("overall"), "last60": prof.get("last60"),
                     "last250": prof.get("last250"), "scored": prof.get("scored"), "live_scored": prof.get("live_scored"),
                     "strategy_now": prof.get("strategy_now")} if prof else None)
        unit_word = "points" if inst.kind == "index" else ""
        base_simple, base_tech = r["simple_markdown"], r["markdown"]      # the app shows the extras as cards
        for key, simple in (("simple_markdown", True), ("markdown", False)):
            add = extras_markdown(extras, world, nc, kind=inst.kind, pct_mode=sym_points is None, close=close,
                                  unit_word=unit_word, simple=simple)
            if add:
                r[key] = r[key] + "\n\n" + add
        if not valid:
            warn_md = ("\n\n> ⚠️ **Careful:** in our 10-year test this forecast was not reliably better than a simple guess "
                       f"for {inst.name}. Treat it as close to a coin flip.\n\n")
            r["simple_markdown"] = r["simple_markdown"].replace("\n", warn_md, 1)
            base_simple = base_simple.replace("\n", warn_md, 1)
        jr = ForwardJournal(f"ledger_lab/{inst.key}_{thr_tag}_{timing}_journal.sqlite")
        row = out["results"][1].iloc[-1]
        lock = record
        if record and timing == "pre_open":     # a pre-open forecast must be locked before the 09:15 open
            from .asia import _next_weekday
            from .data import _ist_now
            now = _ist_now()
            if _next_weekday(pd.Timestamp(last)).date() == now.date() and now.hour * 60 + now.minute >= 9 * 60 + 10:
                lock = False
        wrote = lock and jr.record(last.date().isoformat(), 1, out["meta"]["run_id"], valid,
                          {**payload, "close": close, "threshold": thr, "timing": timing,
                           "base_rate": [float(x) for x in row["p_clim"]], "reasoning_md": r["markdown"],
                           "simple_md": r["simple_markdown"], "symbol_name": inst.name, "exchange": inst.exchange,
                           "kind": inst.kind, "key": inst.key, "query": q,
                           "strong": extras.get("strong"), "range90": extras.get("range90"),
                           "ladder": (extras.get("ladder") or {}).get("bands"),
                           "world_regions": world.get("regions"),
                           "news": ({"mood": nc["mood"], "tone": nc["tone"], "count": nc["count"],
                                     "events": [e["type"] for e in nc["events"]], "big_event": nc["big_event"]} if nc else None),
                           "regime": regime, "vix": vix_now,
                           "geo": ({"risk": geo_scan.get("risk"), "gpr": geo_scan.get("gpr"),
                                    "themes": [t["theme"] for t in geo_scan.get("themes") or []],
                                    "topics": {t["id"]: t["mood"] for t in geo_scan.get("topics") or []}} if geo_scan else None),
                           "learning_trust": (note or {}).get("trust"),
                           "premarket": {m["key"]: m.get("move") for m in premarket.get("markets", []) if m.get("move") is not None}})
        scored = jr.score(b.market["close"], b.labels)
        # review table of every forward forecast so far
        recs = jr.db.execute("SELECT f.asof, f.payload, o.payload FROM forward_forecasts f LEFT JOIN forward_outcomes o "
                             "ON f.asof=o.asof AND f.horizon=o.horizon ORDER BY f.asof DESC").fetchall()
        closes = b.market["close"]
        tab = []
        for asof, fp, op in recs:
            f = json.loads(fp); o = json.loads(op) if op else None
            lean = "UP" if f["p_up"] >= f["p_down"] else "DOWN"
            unit = "pts" if inst.kind == "index" else "₹"
            act = res = simple = ""
            said = f"said {'UP 🐂 (bullish)' if lean == 'UP' else 'DOWN 🐻 (bearish)'}"
            if o:
                pts = closes.shift(-1).get(pd.Timestamp(asof), float("nan")) - closes.get(pd.Timestamp(asof), float("nan"))
                amt = f"{abs(pts):,.1f} points" if inst.kind == "index" else f"₹{abs(pts):,.2f}"
                act = f"{pts:+,.1f} {unit} ({o['return']:+.2%}) on {o['realised_on']}"
                res = "RIGHT" if (pts > 0) == (lean == "UP") else "WRONG"
                simple = f"We {said}; it went {'UP' if pts > 0 else 'DOWN'} {amt} - {'✅ right' if res == 'RIGHT' else '❌ wrong'}"
            else:
                simple = f"We {said}; waiting for the market close"
            tab.append({"forecast for session after": asof, "in simple words": simple,
                        f"P(up {thr}+)": f"{f['p_up']:.0%}", f"P(down {thr}+)": f"{f['p_down']:.0%}",
                        "signal": f["signal"], "actual": act or "pending", "direction": res or "-"})
        tdf = pd.DataFrame(tab).set_index("forecast for session after") if tab else pd.DataFrame()
        done = [t for t in tab if t["direction"] in ("RIGHT", "WRONG")]
        acc = (sum(t["direction"] == "RIGHT" for t in done) / len(done)) if done else None
        summary[inst.name] = {"asof": last.date().isoformat(), "lean": r["lean"], "p_up": r["p_up"], "p_down": r["p_down"],
                              "signal": r["signal"], "journal_written": wrote, "forward_scored": len(done),
                              "forward_accuracy": acc, "validated": valid, "validation_note": why}
        mood = mood_of(r["p_up"], r["p_down"], r["signal"])
        details.append({"name": inst.name, "key": inst.key, "query": q, "exchange": inst.exchange, "kind": inst.kind,
                        "ticker": inst.ticker, "threshold": thr, "timing": timing, "asof": last.date().isoformat(),
                        "close": close, "mood": mood, "lean": r["lean"], "signal": r["signal"], "p_up": r["p_up"],
                        "p_down": r["p_down"], "p_within": r["p_within"], "expected_points": r["expected_points"],
                        "range_points": r["range_points"], "validated": valid, "validation_note": why,
                        "forward_scored": len(done), "forward_accuracy": acc,
                        "extras": extras, "world": world, "news": nc, "regime": regime, "vix": vix_now,
                        "learning": learning, "geo": geo_scan, "premarket": premarket,
                        "simple_html": H.md_to_html(base_simple), "tech_html": H.md_to_html(base_tech),
                        "simple_full_html": H.md_to_html(r["simple_markdown"]),
                        "history": tab[:30]})
        sections.append(
            f"<section class='inst' data-name='{H.html.escape((inst.name + ' ' + inst.ticker + ' ' + q).lower())}' "
            f"data-kind='{inst.kind}' data-exchange='{inst.exchange}' data-mood='{mood}'>"
            f"<h2>{inst.name} ({inst.exchange}) - threshold {thr}</h2>"
            f"<div class='sub'>Model status: {'validated' if valid else 'NOT validated'} - {H.html.escape(why)}. "
            f"Forward record: {len(done)} scored" + (f", direction right {acc:.0%}" if acc is not None else "") +
            " (needs about 60+ before it means much).</div>"
            f"<div class='card'>{H.two_versions(r)}</div>"
            + (H.table(tdf) if not tdf.empty else "") + "</section>")
        if verbose:
            print(f"  {inst.name}: after {last.date()} -> {r['lean']} (up {r['p_up']:.0%} / down {r['p_down']:.0%}, {r['signal']}); "
                  f"forward scored {len(done)}" + (f", right {acc:.0%}" if acc is not None else ""))
    page = H.page("Prediction Lab - daily review",
                  f"<h1>Prediction Lab - daily review</h1><div class='sub'>Forecast {timing.replace('_', ' ')} · "
                  "each forecast is written to a hash-chained journal before the outcome exists · research and paper testing only</div>"
                  "<div class='simple'><b>How to read this page.</b> For each index or share we say whether it is more likely to "
                  "go <b>UP</b> (<i>bullish</i> 🐂) or <b>DOWN</b> (<i>bearish</i> 🐻) on the next trading day, by at least the "
                  "threshold shown (for example, Nifty up by 5 points, or Reliance down by ₹2). The <b>Simple version</b> explains it in "
                  "everyday words; the <b>Technical version</b> shows the full detail. The table under each one checks every past "
                  "forecast against what really happened.</div>"
                  + FILTER_BAR + "".join(sections) + FILTER_JS)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    rp = Path(out_dir) / "review.html"; rp.write_text(page, encoding="utf-8")
    if verbose:
        print(f"Review page: {rp}")
    # latest forecasts for the web app (merged by symbol key)
    st = Path("state"); st.mkdir(exist_ok=True)
    lp = st / "latest.json"
    latest = json.loads(lp.read_text()) if lp.exists() else {}
    for d in details:            # re-insert so today's list keeps the watchlist order
        latest.pop(f"{d['key']}|{d['threshold']}|{d['timing']}", None)
    latest = {**{f"{d['key']}|{d['threshold']}|{d['timing']}": d for d in details}, **latest}
    lp.write_text(json.dumps(latest, indent=1, default=str))
    notified = None
    if notify_cfg is not None and details:
        from ..notify import notify_all
        notified = notify_all(notify_cfg, details)
        if verbose:
            print("Notifications:", {k: v for k, v in notified.items() if not k.startswith("_")})
    try:                                    # self-learning: refresh what the tool knows about its own record
        LEARN.update_all(out_dir)
    except Exception as e:
        if verbose:
            print(f"[Lab daily] learning update skipped: {e}")
    return {"review": str(rp), "summary": summary, "details": details, "notified": notified, "skipped": skipped}
