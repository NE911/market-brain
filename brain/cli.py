"""Command-line interface:  python -m brain <command> [options]"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BrainConfig


def _evaluate_all(brain, out):
    from .evaluation import evaluate
    return {h: evaluate(r, brain.cfg.experts, brain.cfg.cost_bps, out["meta"]["n_trials"])
            for h, r in out["results"].items()}


def _summary(evals):
    s = {}
    for h, ev in evals.items():
        t = ev["table"]
        s[h] = {"n": ev["n"], "ens_log_loss": t.loc["ENSEMBLE", "log_loss"], "clim_log_loss": t.loc["climatology", "log_loss"],
                "ens_dir_acc": t.loc["ENSEMBLE", "dir_acc"], "dm_vs_clim": ev["dm_tests"].get("climatology"),
                "abstain_rate": ev["abstain_rate"], "range_coverage": ev["range_coverage"]}
        if "strategy" in ev:
            s[h]["strategy"] = {k: v for k, v in ev["strategy"].items() if k not in ("equity", "bh_equity")}
    return s


def _print_evals(evals):
    for h, ev in evals.items():
        print(f"\n=== {h}-session horizon: {ev['n']} predictions ===")
        print(ev["table"].round(4).to_string())
        for b, t in ev["dm_tests"].items():
            print(f"  DM vs {b:<12} stat={t['dm_stat']:+.2f}  p={t['p_value']:.3f}")
        if "strategy" in ev:
            s = ev["strategy"]
            print(f"  Signal Sharpe {s['sharpe']:.2f} (buy&hold {s['buyhold_sharpe']:.2f}), "
                  f"deflated-Sharpe prob {s['deflated_sharpe_prob']:.2f} over {s['n_trials']} trials")


def _latest(brain, out):
    from .agents import LedgerAgent
    if out["meta"]["run_id"] == "dry":
        return None
    h = brain.cfg.horizons[0]
    date = out["meta"]["end"].date().isoformat()
    p = LedgerAgent(brain.cfg.ledger_path).prediction(out["meta"]["run_id"], date, h)
    return {"payload": p, "date": date, "h": h} if p else None


def cmd_run(cfg, args, mode):
    from .brain import Brain
    from .report import write_report
    brain = Brain(cfg)
    out = brain.run(label=args.label or mode, mode=mode)
    evals = _evaluate_all(brain, out)
    brain.finish(_summary(evals))
    _print_evals(evals)
    synthetic = (Path(cfg.data_dir) / "SYNTHETIC_DATA_README.txt").exists()
    rp = write_report(Path(args.out) / f"report_{out['meta']['run_id']}.html", brain, out, evals, _latest(brain, out), synthetic)
    print(f"\nReport: {rp}")
    return out, evals


def cmd_live(cfg, args):
    from .brain import Brain
    brain = Brain(cfg)
    out = brain.run(label="live", mode="live")
    brain.finish({"live": True})
    from .agents import LedgerAgent
    led = LedgerAgent(cfg.ledger_path)
    date = out["meta"]["end"].date().isoformat()
    print(f"\nPredictions made after the close of {date} (research only, not advice):")
    for h in cfg.horizons:
        p = led.prediction(out["meta"]["run_id"], date, h)
        lo, hi = p["range"]
        print(f"  {h:>2}-session: up {p['p_up']:.0%}  side {p['p_side']:.0%}  down {p['p_down']:.0%}  -> {p['signal']:<9} "
              f"exp {p['expected_return']:+.2%}  80% range [{lo:+.2%}, {hi:+.2%}]  regime: {p['regime']}")
    print("\nTrace (1-session):")
    for t in led.prediction(out["meta"]["run_id"], date, cfg.horizons[0])["trace"]:
        print("  -", t)


def cmd_replay(cfg, args):
    from .agents import LedgerAgent
    led = LedgerAgent(cfg.ledger_path)
    run = args.run or led.latest_run()
    if not run:
        sys.exit("No completed runs in the ledger yet. Run `python -m brain run` first.")
    h = args.horizon or cfg.horizons[0]
    d = led.nearest_date(run, args.date, h)
    if not d:
        sys.exit(f"No prediction on or before {args.date} in run {run}.")
    p, o = led.prediction(run, d, h), led.outcome(run, d, h)
    print(f"REPLAY  run {run}  ·  as of close {d}  ·  {h}-session horizon")
    print(f"What it knew  : close {p['close']:.2f}, regime {p['regime']}, daily vol {p['volatility_daily']:.2%}")
    print(f"What it said  : up {p['p_up']:.0%} / side {p['p_side']:.0%} / down {p['p_down']:.0%} -> {p['signal']} "
          f"(confidence {p['confidence']:.2f}; {p['reason']})")
    print(f"Expected      : {p['expected_return']:+.2%}, 80% range [{p['range'][0]:+.2%}, {p['range'][1]:+.2%}]")
    print("Why (linear)  : " + ", ".join(f"{f} {v:+.2f}" for f, v in p["top_factors"]))
    if p.get("analogs"):
        print("Analogues     : " + ", ".join(f"{a['date']} ({a['next_return']:+.2%})" for a in p["analogs"]))
    print("Expert weights: " + ", ".join(f"{k} {v:.2f}" for k, v in p["weights"].items()))
    if o:
        names = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}
        print(f"What happened : {names[o['class']]} {o['return']:+.2%} (known on {o['realised_on']}), "
              f"log loss {o['log_loss']:.3f}, inside range: {o['in_range']}, drift flagged: {o['drift_detected']}")
    else:
        print("What happened : not yet known (horizon has not expired inside this run)")
    after = led.db.execute("SELECT asof,payload FROM predictions WHERE run_id=? AND horizon=? AND asof>? ORDER BY asof LIMIT 20",
                           (run, h, d)).fetchall()
    if after:
        w0, w1 = p["weights"], json.loads(after[-1][1])["weights"]
        print(f"How it adapted (next {len(after)} sessions): " + ", ".join(f"{k} {w0[k]:.2f}->{w1[k]:.2f}" for k in w0))
    print("\nTrace:")
    for t in p["trace"]:
        print("  -", t)


def cmd_compare(cfg, args):
    from .agents import GovernanceAgent, LedgerAgent
    led = LedgerAgent(cfg.ledger_path)
    q = "SELECT asof, json_extract(payload,'$.log_loss') FROM outcomes WHERE run_id=? AND horizon=?"
    a = dict(led.db.execute(q, (args.champion, args.horizon)).fetchall())
    b = dict(led.db.execute(q, (args.challenger, args.horizon)).fetchall())
    common = sorted(set(a) & set(b))
    if len(common) < 30:
        sys.exit(f"Only {len(common)} overlapping matured predictions - not enough to compare.")
    res = GovernanceAgent(led).compare(np.array([a[d] for d in common]), np.array([b[d] for d in common]), args.horizon)
    print(f"{len(common)} common predictions · champion {np.mean([a[d] for d in common]):.4f} vs "
          f"challenger {np.mean([b[d] for d in common]):.4f} log loss")
    print(f"DM stat {res['dm_stat']:+.2f}, p={res['p_value']:.3f} -> {res['verdict']}")


def cmd_ablate(cfg, args):
    """Run with and without a feature group; test whether the group adds information."""
    from .brain import Brain
    from .evaluation import diebold_mariano, logloss
    from .agents import LedgerAgent
    groups_without = [g for g in cfg.feature_groups if g != args.group]
    lls = {}
    for name, c in (("with", cfg), ("without", replace(cfg, feature_groups=groups_without))):
        b = Brain(c, verbose=False)
        out = b.run(label=f"ablate-{args.group}-{name}", mode="research")
        b.finish({"ablation": args.group, "variant": name})
        r = out["results"][cfg.horizons[0]]
        r = r[r["y"] >= 0]
        lls[name] = logloss(np.stack(r["p"]), r["y"].to_numpy().astype(int))
        print(f"{name:<8} {args.group}: mean log loss {lls[name].mean():.4f}")
    s, p = diebold_mariano(lls["with"], lls["without"], cfg.horizons[0])
    print(f"DM (with - without) stat {s:+.2f}, p={p:.3f} -> "
          + ("group adds significant information" if s < 0 and p < 0.05 else "no significant evidence the group helps"))
    print(f"Trials now logged: {LedgerAgent(cfg.ledger_path).n_trials()} (counted in Deflated Sharpe)")


def cmd_fetch(cfg, args):
    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        sys.exit("pip install yfinance  (or place NSE CSV downloads in the data folder - see README)")
    tickers = {"nifty50.csv": "^NSEI", "india_vix.csv": "^INDIAVIX", "sp500.csv": "^GSPC", "us10y.csv": "^TNX",
               "crude.csv": "BZ=F", "usdinr.csv": "INR=X", "dxy.csv": "DX-Y.NYB"}
    d = Path(cfg.data_dir); d.mkdir(parents=True, exist_ok=True)
    for f, t in tickers.items():
        df = yf.download(t, start=args.start, auto_adjust=False, progress=False)
        if df is None or df.empty:
            print(f"  {t}: no data"); continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df = df[[c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]]
        df.index.name = "date"
        df.to_csv(d / f)
        print(f"  {t:<10} -> {f} ({len(df)} rows)")
    print("Note: Yahoo data has gaps and revisions; cross-check with NSE downloads. FII/DII flows are not "
          "available from Yahoo - add fii_dii.csv (date,fii_net,dii_net) from NSE reports.")


def cmd_lab(args):
    from .lab.symbols import resolve
    pts = args.points
    pct = args.pct / 100 if args.pct is not None else None
    if pts is None and pct is None:
        pts = 5.0
    if args.action == "fetch-js":
        from .lab.refresh import fetch_js
        print(fetch_js())
        return
    if args.action == "news-js":       # JS per website for a browser to collect headlines (sites blocked here)
        from . import news as NW
        from .web.server import load_settings, watch_items
        nk = []
        try:
            import json as _j
            from pathlib import Path as _P
            L = _j.loads(_P("state/latest.json").read_text())
            nk = [(d["name"], d.get("kind", "index")) for d in L.values()]
        except Exception:
            pass
        print(json.dumps({site: NW.browser_js(urls) for site, urls in NW.browser_plan(nk).items()}))
        return
    if args.action == "news-save":     # save what the browser collected: python -m brain lab news-save items.json
        from . import news as NW
        print(NW.save_browser_items(json.loads(open(args.symbols[0], encoding="utf-8").read())), "feeds saved")
        return
    if args.action == "cycle":
        from .lab import cycle as CY
        phase, bars = args.symbols[0], (args.symbols[1] if len(args.symbols) > 1 else "online")
        print(json.dumps(getattr(CY, phase)(bars), indent=1, default=str))
        return
    if args.action == "import-bundle":
        from .lab.data import import_bundle
        for path in args.symbols:
            print(import_bundle(path))
        return
    if not args.symbols:
        sys.exit("give at least one symbol, e.g.  python -m brain lab backtest \"nifty 50\" --points 5")
    insts = [resolve(q, args.exchange) for q in args.symbols]
    if args.action == "fetch":
        from .lab.data import GLOBAL, fetch
        tick = []
        for i in insts:
            tick += [i.ticker] + ([i.benchmark] if i.benchmark else [])
        fetch(sorted(set(tick + list(GLOBAL.values()))))
    elif args.action == "backtest":
        from .lab.backtest import run_backtest
        for i in insts:
            run_backtest(i, pts, pct, args.timing, placebo=not args.no_placebo)
    elif args.action in ("predict", "daily"):
        from .lab.daily import run_daily
        notify_cfg = None
        if args.notify:
            from .notify import config_from_env
            from .web.server import load_settings
            notify_cfg = {**config_from_env(), **load_settings().get("notify", {})}
        res = run_daily(args.symbols, args.exchange, pts, pct, args.timing, fetch_latest=not args.offline,
                        notify_cfg=notify_cfg)
        print(json.dumps(res["summary"], indent=1, default=str))


def cmd_web(args):
    if args.action == "serve":
        from .web.server import main as serve
        serve(port=args.port, lan=args.lan, open_browser=args.open)
    elif args.action == "prices":    # price history for the website (watchlist, top ticker, world markets)
        from .lab.data import GLOBAL, fetch
        from .lab.symbols import resolve
        from .web.market import STRIP
        from .web.server import load_settings, watch_items
        tick = []
        for q in watch_items(load_settings()):
            try:
                sym, _, ex = q.partition("@")
                i = resolve(sym, (ex.split(":")[0] or "NSE"))
                tick += [i.ticker] + ([i.benchmark] if i.benchmark else [])
            except Exception as e:
                print("skip", q, e)
        fetch(sorted(set(tick + [t for t, _, _ in STRIP] + list(GLOBAL.values()))))
    elif args.action == "export":
        from .web.export import export_static
        print("Exported read-only site to", export_static(args.out))
    elif args.action == "daily":     # scheduled use: watchlist from the app's settings + notifications
        from .lab.daily import run_daily
        from .notify import config_from_env
        from pathlib import Path
        from .web.server import load_settings, watch_items
        st = load_settings()
        if args.ensure_tests:
            from pathlib import Path

            from .lab.backtest import run_backtest, threshold_text
            from .lab.data import GLOBAL, fetch
            from .lab.symbols import resolve
            for w in st["watchlist"]:
                inst = resolve(w["symbol"], w.get("exchange", "NSE"))
                pts, pct = (None, w["pct"] / 100) if w.get("pct") else (float(w.get("points", 5)), None)
                tag = threshold_text(pts, pct).replace(" ", "").replace("%", "pct")
                if not (Path("reports_lab") / f"lab_{inst.key}_{tag}_{st['timing']}_summary.json").exists():
                    if not args.offline:
                        fetch([inst.ticker] + ([inst.benchmark] if inst.benchmark else []) + list(GLOBAL.values()), verbose=False)
                    run_backtest(inst, pts, pct, st["timing"], placebo=True)
        cfg = {**config_from_env(), **st.get("notify", {})} if st.get("notify_after_daily", True) else None
        lp = Path("state/latest.json")
        prev = json.loads(lp.read_text()) if lp.exists() else {}
        res = run_daily(watch_items(st), "NSE", None, None, st["timing"], fetch_latest=not args.offline, notify_cfg=cfg,
                        news=bool(st.get("news_check", True)) and not args.offline)
        from .alerts import check_forecasts
        from .notify import send_message
        fired = check_forecasts(res["details"], prev, st.get("alerts"))
        if fired:
            send_message({**config_from_env(), **st.get("notify", {})}, "Market Brain alert", "\n".join(f["text"] for f in fired))
            print("Alerts:", [f["text"] for f in fired])
        if res.get("skipped"):
            print("Skipped (no data yet):", [x["name"] for x in res["skipped"]])
        print(json.dumps(res["summary"], indent=1, default=str))
    elif args.action == "weekly":
        from .web.server import run_weekly
        r = run_weekly({"send": not args.offline}, lambda m: None)
        print(r["text"])
    elif args.action == "strategy":
        from .web.server import run_strategy_job
        run_strategy_job({}, print)
        from .lab import strategy as ST
        for x in ST.index():
            print(f"{x['stem']}: {x['verdict']['level']} - {x['verdict']['text']}")


def cmd_agent(cfg, args):
    from .agent import tools
    if args.action == "daily":
        from .agent.autopilot import run_daily
        run_daily(cfg, force=args.force)
    elif args.action == "forecast":
        print(json.dumps(tools.latest_forecast(cfg), indent=2))
    elif args.action == "history":
        print(json.dumps(tools.historical_validation(cfg), indent=2))
    elif args.action == "track":
        print(json.dumps(tools.forward_track_record(cfg, 20), indent=2))
    else:
        from .agent.chat import DEFAULT_MODEL, ChatAgent, repl
        model = args.model or DEFAULT_MODEL
        if args.action == "chat":
            repl(cfg, model)
        else:
            if not args.question:
                sys.exit('usage: python -m brain agent ask "your question"')
            print(ChatAgent(cfg, model=model).ask(args.question))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m brain", description="Market Brain - point-in-time AI prediction tests")
    ap.add_argument("--config", help="JSON file overriding BrainConfig fields")
    ap.add_argument("--data-dir"); ap.add_argument("--ledger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("demo", help="generate SYNTHETIC data and run a full research test")
    s.add_argument("--out", default="reports"); s.add_argument("--label", default="demo")
    s = sub.add_parser("run", help="walk-forward research test (holdout locked)")
    s.add_argument("--out", default="reports"); s.add_argument("--label")
    s = sub.add_parser("final", help="evaluate on the locked holdout (logged permanently - do this rarely)")
    s.add_argument("--out", default="reports"); s.add_argument("--label")
    sub.add_parser("live", help="train on everything and predict after the latest close")
    s = sub.add_parser("replay", help="what did the Brain know/predict on a date")
    s.add_argument("--date", required=True); s.add_argument("--horizon", type=int); s.add_argument("--run")
    s = sub.add_parser("compare", help="champion vs challenger significance test")
    s.add_argument("--champion", required=True); s.add_argument("--challenger", required=True)
    s.add_argument("--horizon", type=int, default=1)
    s = sub.add_parser("ablate", help="test whether a feature group adds information")
    s.add_argument("--group", required=True)
    s = sub.add_parser("fetch", help="download daily data with yfinance (optional dependency)")
    s.add_argument("--start", default="2015-01-01")
    s = sub.add_parser("agent", help="AI agent: daily autopilot, forecasts, track record, chat")
    s.add_argument("action", choices=["daily", "forecast", "history", "track", "chat", "ask"])
    s.add_argument("question", nargs="?", help="question for `agent ask`")
    s.add_argument("--force", action="store_true"); s.add_argument("--model")
    s = sub.add_parser("lab", help="Prediction Lab: any NSE/BSE index or stock, X-point/X-%% forecasts with reasoning")
    s.add_argument("action", choices=["fetch", "import-bundle", "backtest", "predict", "daily", "cycle", "fetch-js", "news-js", "news-save"])
    s.add_argument("symbols", nargs="*", help='e.g. "nifty 50" sensex "tata motors" RELIANCE (or a bundle path)')
    s.add_argument("--exchange", default="NSE", choices=["NSE", "BSE"])
    s.add_argument("--points", type=float, help="threshold in index/price points, e.g. 5")
    s.add_argument("--pct", type=float, help="threshold in percent, e.g. 2 for 2%%")
    s.add_argument("--timing", default="pre_open", choices=["pre_open", "after_close"])
    s.add_argument("--no-placebo", action="store_true"); s.add_argument("--offline", action="store_true")
    s.add_argument("--notify", action="store_true", help="send the bullish/bearish summary (WhatsApp/email/Telegram/ntfy)")
    s = sub.add_parser("web", help="start the Market Brain web app (or export a read-only copy)")
    s.add_argument("action", nargs="?", default="serve", choices=["serve", "export", "daily", "weekly", "strategy", "prices"])
    s.add_argument("--lan", action="store_true", help="allow phones on the same Wi-Fi to connect")
    s.add_argument("--port", type=int, default=8790); s.add_argument("--open", action="store_true")
    s.add_argument("--out", default="site"); s.add_argument("--offline", action="store_true")
    s.add_argument("--ensure-tests", action="store_true", help="run any missing 10-year tests for the watchlist first")
    sub.add_parser("verify", help="verify the ledger hash chain")
    sub.add_parser("events", help="show the market-structure event calendar")
    sub.add_parser("runs", help="list runs in the ledger")
    args = ap.parse_args(argv)

    cfg = BrainConfig.load(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.ledger:
        cfg.ledger_path = args.ledger

    if args.cmd == "demo":
        from .data import make_synthetic
        cfg.data_dir = args.data_dir or "data_demo"
        cfg.ledger_path = args.ledger or "ledger/demo_ledger.sqlite"
        make_synthetic(cfg.data_dir)
        print(f"Synthetic data written to {cfg.data_dir}/ (demo only)")
        cmd_run(cfg, args, "research")
    elif args.cmd == "run":
        cmd_run(cfg, args, "research")
    elif args.cmd == "final":
        cmd_run(cfg, args, "final")
    elif args.cmd == "live":
        cmd_live(cfg, args)
    elif args.cmd == "replay":
        cmd_replay(cfg, args)
    elif args.cmd == "compare":
        cmd_compare(cfg, args)
    elif args.cmd == "ablate":
        cmd_ablate(cfg, args)
    elif args.cmd == "fetch":
        cmd_fetch(cfg, args)
    elif args.cmd == "lab":
        cmd_lab(args)
    elif args.cmd == "web":
        cmd_web(args)
    elif args.cmd == "agent":
        cmd_agent(cfg, args)
    elif args.cmd == "verify":
        from .agent import tools
        print(json.dumps(tools.verify_integrity(cfg), indent=2))
    elif args.cmd == "events":
        from .events import events_table
        print(events_table().to_string(index=False))
    elif args.cmd == "runs":
        from .agents import LedgerAgent
        for r in LedgerAgent(cfg.ledger_path).runs():
            print(r)


if __name__ == "__main__":
    main()
