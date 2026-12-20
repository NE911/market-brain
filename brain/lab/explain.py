"""Plain-language reasoning for a prediction.

Every statement comes from data the model had at forecast time:
  * the forecast itself (probabilities, expected move, range)
  * the main drivers (linear attribution from the logistic expert, with the actual input values)
  * regime, closest historical analogues and what happened after them (in points)
  * the tool's own track record at this confidence level, measured only on EARLIER predictions
  * scheduled events and caveats
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# feature -> (plain description, how to show the value)
DESC = {
    "w_asia_ret_1": ("Asian markets (Japan, HK, China, Korea), last session avg", "pct"),
    "asiagap": ("Asian markets' opening move this morning (Japan, Korea, HK, China avg)", "pct"),
    "asiagaphsi": ("Hong Kong (Hang Seng) opening move this morning", "pct"),
    "w_asia_ret_5": ("Asian markets, 5-session avg move", "pct"),
    "w_europe_ret_1": ("European markets (UK, Germany), last session avg", "pct"),
    "w_europe_ret_5": ("European markets, 5-session avg move", "pct"),
    "w_us_ret_1": ("US markets (S&P, Nasdaq, Dow), last session avg", "pct"),
    "w_us_ret_5": ("US markets, 5-session avg move", "pct"),
    "w_usvix_chg_1": ("US fear gauge (VIX), last change", "pct"), "w_usvix_level": ("US fear gauge (VIX) level", "num"),
    "w_gold_ret_1": ("Gold, last session", "pct"), "w_copper_ret_1": ("Copper, last session", "pct"),
    "w_copper_gold_20": ("Copper vs gold over 20 sessions (growth mood)", "pct"),
    "spx_ret_1": ("S&P 500 in its last session", "pct"), "spx_ret_5": ("S&P 500 over 5 sessions", "pct"),
    "us10y_chg_1": ("US 10-year yield, last change", "bp"), "us10y_chg_5": ("US 10-year yield, 5-session change", "bp"),
    "crude_ret_1": ("Brent crude, last session", "pct"), "crude_ret_5": ("Brent crude over 5 sessions", "pct"),
    "usdinr_ret_1": ("USD/INR, last session (up = weaker rupee)", "pct"), "usdinr_ret_5": ("USD/INR over 5 sessions", "pct"),
    "dxy_ret_1": ("US dollar index, last session", "pct"), "dxy_ret_5": ("US dollar index over 5 sessions", "pct"),
    "corr_spx_60": ("60-day correlation with the S&P 500", "num"),
    "vix": ("India VIX level", "vix"), "vix_chg_1": ("India VIX, 1-day change", "pct"), "vix_chg_5": ("India VIX, 5-day change", "pct"),
    "vix_z_60": ("India VIX vs its 60-day average", "z"), "vix_minus_rv": ("India VIX minus realised volatility", "pctpt"),
    "ret_1": ("Yesterday's move", "pct"), "ret_5": ("Move over the last 5 sessions", "pct"),
    "ret_10": ("Move over the last 10 sessions", "pct"), "ret_20": ("Move over the last 20 sessions", "pct"),
    "ret_60": ("Move over the last 60 sessions", "pct"),
    "p_ret_1": ("Yesterday's move", "pct"), "p_ret_5": ("Move over the last 5 sessions", "pct"),
    "p_ret_20": ("Move over the last 20 sessions", "pct"), "p_dist_sma_50": ("Distance from the 50-day average", "pct"),
    "p_rv_20": ("20-day realised volatility (annualised)", "pct"),
    "dist_sma_20": ("Distance from the 20-day average", "pct"), "dist_sma_50": ("Distance from the 50-day average", "pct"),
    "dist_sma_200": ("Distance from the 200-day average", "pct"), "rsi_14": ("RSI (14)", "rsi"),
    "macd_hist": ("MACD histogram (as % of price)", "pct"), "boll_pctb": ("Position in Bollinger band (0 = lower, 1 = upper)", "num"),
    "gap": ("Yesterday's opening gap", "pct"), "intraday": ("Yesterday's open-to-close move", "pct"),
    "drawdown_252": ("Distance below the 1-year high", "pct"), "up_days_20": ("Share of up days in the last 20", "share"),
    "volume_z": ("Volume vs its 60-day average", "z"), "atr_pct": ("Average true range (14)", "pct"),
    "rv_10": ("10-day realised volatility", "pct"), "rv_20": ("20-day realised volatility", "pct"), "rv_60": ("60-day realised volatility", "pct"),
    "rv_ratio": ("Short vs medium-term volatility", "num"), "vol_of_vol": ("Volatility of volatility", "num"),
    "range_pct": ("Yesterday's high-low range", "pct"),
    "mkt_ret_1": ("Benchmark index yesterday", "pct"), "mkt_ret_5": ("Benchmark index over 5 sessions", "pct"),
    "mkt_dist_sma_50": ("Benchmark vs its 50-day average", "pct"),
    "rel_strength_20": ("Stock vs benchmark over 20 sessions", "pct"), "rel_strength_60": ("Stock vs benchmark over 60 sessions", "pct"),
    "beta_60": ("Beta to the benchmark (60 days)", "num"), "corr_mkt_60": ("Correlation with the benchmark (60 days)", "num"),
    "days_to_weekly_expiry": ("Days to weekly F&O expiry", "int"), "is_expiry_day": ("Weekly expiry day", "int"),
    "dow": ("Day of week (0 = Mon)", "int"),
}


# feature -> plain words used in the Simple version (what it is, in everyday language)
SIMPLE = {
    "asiagap": "how Asian markets opened this morning", "asiagaphsi": "how Hong Kong opened this morning",
    "w_asia_ret_1": "Asian stock markets (Japan, Hong Kong, China, Korea)", "w_asia_ret_5": "Asian stock markets over the past week",
    "w_europe_ret_1": "European stock markets (UK, Germany)", "w_europe_ret_5": "European stock markets over the past week",
    "w_us_ret_1": "US stock markets overnight", "w_us_ret_5": "US stock markets over the past week",
    "w_usvix_chg_1": "fear in the US market (VIX)", "w_usvix_level": "the level of fear in the US market (VIX)",
    "w_gold_ret_1": "gold prices", "w_copper_ret_1": "copper prices (a sign of world growth)",
    "w_copper_gold_20": "copper compared with gold (a world-growth mood signal)",
    "spx_ret_1": "the US stock market (S&P 500) in its last session", "spx_ret_5": "the US stock market over the past week",
    "us10y_chg_1": "US interest rates (10-year bond yield)", "us10y_chg_5": "US interest rates over the past week",
    "crude_ret_1": "crude oil prices", "crude_ret_5": "crude oil prices over the past week",
    "usdinr_ret_1": "the US dollar against the rupee", "usdinr_ret_5": "the US dollar against the rupee over the past week",
    "dxy_ret_1": "the US dollar worldwide", "dxy_ret_5": "the US dollar worldwide over the past week",
    "vix": "the 'fear gauge' (India VIX)", "vix_chg_1": "the 'fear gauge' (India VIX) yesterday",
    "vix_chg_5": "the 'fear gauge' (India VIX) over the past week", "vix_z_60": "the 'fear gauge' compared with normal",
    "ret_1": "yesterday's price", "p_ret_1": "yesterday's price", "ret_5": "the price over the past week",
    "p_ret_5": "the price over the past week", "ret_20": "the price over the past month", "p_ret_20": "the price over the past month",
    "dist_sma_50": "the price compared with its 50-day average", "p_dist_sma_50": "the price compared with its 50-day average",
    "dist_sma_200": "the price compared with its 200-day average", "rsi_14": "how stretched recent buying/selling is (RSI)",
    "macd_hist": "short-term momentum (MACD)", "boll_pctb": "the price",
    "drawdown_252": "how far the price is below its 1-year high", "volume_z": "trading activity compared with normal",
    "mkt_ret_1": "the overall market yesterday", "mkt_ret_5": "the overall market over the past week",
    "rel_strength_20": "this stock compared with the overall market over the past month",
    "rel_strength_60": "this stock compared with the overall market over the past 3 months",
    "days_to_weekly_expiry": "days left to the weekly F&O expiry", "dow": "the day of the week",
    "gap": "yesterday's opening jump", "intraday": "yesterday's move during trading hours",
}


def _simple_value(name: str, v: float) -> str:  # noqa: C901
    if v is None or not np.isfinite(v):
        return ""
    kind = DESC.get(name, (name, "num"))[1]
    if kind == "pct":
        return f"went {'up' if v > 0 else 'down'} {abs(v):.1%}"
    if kind == "bp":
        return f"{'rose' if v > 0 else 'fell'} by {abs(100 * v):.0f} basis points"
    if kind == "vix":
        return f"is at {100 * v:.1f}"
    if kind == "rsi":
        r = 100 * v
        return f"is {r:.0f} ({'very high - a lot of recent buying' if r >= 70 else 'very low - a lot of recent selling' if r <= 30 else 'normal'})"
    if name == "boll_pctb":
        return ("is near the bottom of its recent range" if v < 0.2 else "is near the top of its recent range" if v > 0.8
                else "is in the middle of its recent range")
    if kind == "z":
        return f"is {'higher' if v > 0 else 'lower'} than usual"
    if kind == "int":
        return f"is {v:.0f}"
    return f"is {v:+.2f}"


def mood_of(p_up: float, p_down: float, signal: str = "") -> str:
    """One rule everywhere: bullish / bearish only when the engine itself makes a call and the edge is >= 8 points."""
    edge = p_up - p_down
    if signal == "SIDEWAYS":
        return "sideways"
    if signal == "UNCERTAIN" or abs(edge) < 0.08:
        return "uncertain"
    return "bullish" if edge > 0 else "bearish"


def fmt_value(name: str, v: float) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    kind = DESC.get(name, (name, "num"))[1]
    return {"pct": f"{v:+.2%}", "bp": f"{100 * v:+.0f} bp", "vix": f"{100 * v:.1f}", "z": f"{v:+.1f} sd",
            "rsi": f"{100 * v:.0f}", "share": f"{v:.0%}", "int": f"{v:.0f}", "pctpt": f"{100 * v:+.1f} pts"}.get(kind, f"{v:+.2f}")


def strength(c: float) -> str:
    a = abs(c)
    return "strong" if a >= 0.25 else "moderate" if a >= 0.10 else "mild"


def reliability_table(hist: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of past direction calls by confidence bucket. `hist` must contain only matured, EARLIER predictions."""
    if hist.empty:
        return pd.DataFrame()
    edge = (hist["p_up"] - hist["p_down"]).abs()
    bins = [0, 0.05, 0.10, 0.20, 0.30, 1.01]
    lab = pd.cut(edge, bins, right=False, labels=["<5%", "5-10%", "10-20%", "20-30%", ">=30%"])
    return hist.assign(bucket=lab).groupby("bucket", observed=False).agg(days=("correct", "size"), accuracy=("correct", "mean"))


def bucket_of(edge: float) -> str:
    return "<5%" if edge < .05 else "5-10%" if edge < .10 else "10-20%" if edge < .20 else "20-30%" if edge < .30 else ">=30%"


def build_reasoning(inst, asof: pd.Timestamp, close: float, payload: dict, xrow: pd.Series, threshold_text: str,
                    hist: pd.DataFrame, closes: pd.Series, timing: str, upcoming: list | None = None) -> dict:
    """Return a structured explanation + a Markdown rendering."""
    pu, pdn, ps = payload["p_up"], payload["p_down"], payload["p_side"]
    edge = pu - pdn
    lean = "UP" if edge > 0 else "DOWN"
    sig = payload["signal"]
    exp_pts = close * (np.exp(payload["expected_return"]) - 1)
    lo_pts = close * (np.exp(payload["range"][0]) - 1); hi_pts = close * (np.exp(payload["range"][1]) - 1)
    when = "before the open (uses the overnight US/global session)" if timing == "pre_open" else "after the close"
    drivers = []
    for f, c in payload.get("top_factors", []):
        desc = DESC.get(f, (f.replace("_", " "), "num"))[0]
        v = xrow.get(f, np.nan)
        drivers.append({"feature": f, "description": desc, "value": fmt_value(f, v), "push": "UP" if c > 0 else "DOWN",
                        "strength": strength(c), "contribution": round(float(c), 3)})
    analogs = []
    for a in payload.get("analogs", []):
        d = pd.Timestamp(a["date"])
        if d in closes.index:
            i = closes.index.get_loc(d)
            if i + 1 < len(closes) and closes.index[i + 1] <= asof:
                pts = closes.iloc[i + 1] - closes.iloc[i]
                analogs.append({"date": a["date"], "next_session_points": round(float(pts), 1),
                                "next_session_pct": round(float(closes.iloc[i + 1] / closes.iloc[i] - 1), 4)})
    rel = reliability_table(hist)
    b = bucket_of(abs(edge))
    rel_line = None
    if not rel.empty and b in rel.index and rel.loc[b, "days"] >= 20:
        rel_line = (f"When the tool was this confident before ({b} edge), it called the direction right "
                    f"{rel.loc[b, 'accuracy']:.0%} of the time over {int(rel.loc[b, 'days'])} earlier sessions.")
    overall = None
    if len(hist) >= 60:
        recent = hist.tail(60)
        naive = max(hist['actual_up'].mean(), 1 - hist['actual_up'].mean())
        overall = (f"Track record before this date: {hist['correct'].mean():.1%} direction accuracy over {len(hist)} sessions "
                   f"(simply always guessing the more common direction would have scored {naive:.1%}); "
                   f"last 60 sessions {recent['correct'].mean():.0%}.")
    caveats = []
    if timing == "pre_open":
        caveats.append("Most of this edge is in the opening gap; open-to-close direction was close to a coin flip in testing.")
    if sig == "UNCERTAIN" or abs(edge) < 0.08:
        caveats.append("The up and down probabilities are close: treat this as uncertain.")
    if payload["regime"].startswith("Crisis") or "High-vol" in payload["regime"]:
        caveats.append("High-volatility regime: moves are larger and less predictable.")
    if inst.note:
        caveats.append(inst.note)
    caveats.append("Research and paper testing only - not investment advice.")

    md = [f"### {inst.name} ({inst.exchange}) - next session after {asof.date()}",
          f"Forecast made {when}. Last close {close:,.2f}.",
          "",
          f"| Outcome | Probability |", "|---|---|",
          f"| Up {threshold_text} or more | **{pu:.0%}** |",
          f"| Down {threshold_text} or more | **{pdn:.0%}** |",
          f"| Within ±{threshold_text} | {ps:.0%} |",
          "",
          f"**Leaning {lean}** (signal: {sig}). Expected move {exp_pts:+,.1f} points; 80% range {lo_pts:+,.0f} to {hi_pts:+,.0f} points.",
          f"**Market regime:** {payload['regime']}.", ""]
    if drivers:
        md.append("**Main reasons (largest pushes in the model's linear view):**")
        md.append("")
        for d in drivers:
            md.append(f"- {d['description']}: {d['value']} - pushes **{d['push']}** ({d['strength']})")
        md.append("")
    if analogs:
        md.append("**Most similar past situations and what happened next:** " +
                  "; ".join(f"{a['date']}: {a['next_session_points']:+,.0f} pts ({a['next_session_pct']:+.1%})" for a in analogs))
        ups = sum(a["next_session_points"] > 0 for a in analogs)
        md.append(f"({ups} of {len(analogs)} went up.)")
        md.append("")
    if rel_line or overall:
        md.append("**How reliable is this?** " + " ".join(x for x in (rel_line, overall) if x))
        md.append("")
    if upcoming:
        md.append("**Scheduled events in the next 10 days:** " + "; ".join(f"{d} {n}" for d, n in upcoming))
        md.append("")
    md.append("**Caveats:** " + " ".join(caveats))

    # ---------------- Simple version (for anyone) ----------------
    unit = "points" if inst.kind == "index" else "₹"
    thr_simple = threshold_text
    if threshold_text.endswith("points") and inst.kind == "stock":
        thr_simple = "₹" + threshold_text.split()[0]
    elif threshold_text.endswith("points"):
        thr_simple = threshold_text.split()[0] + " points"
    m = mood_of(pu, pdn, sig)
    mood = {"bullish": "BULLISH 🐂 - more likely to go UP", "bearish": "BEARISH 🐻 - more likely to go DOWN",
            "uncertain": "NO CLEAR CALL ⚖️ - could go either way",
            "sideways": f"SIDEWAYS ↔️ - most likely only a small move (within {thr_simple})"}[m]
    conf_word = "high" if abs(edge) >= 0.20 else "medium" if abs(edge) >= 0.08 else "low"
    if not rel.empty and b in rel.index and rel.loc[b, "days"] >= 20:
        acc_b = rel.loc[b, "accuracy"]          # how often calls this confident were right before
        conf_word = "high" if acc_b >= 0.62 else "medium" if acc_b >= 0.56 else "low"
    exp_txt = (f"about {abs(exp_pts):,.0f} points {'up' if exp_pts > 0 else 'down'}" if inst.kind == "index"
               else f"about ₹{abs(exp_pts):,.2f} {'up' if exp_pts > 0 else 'down'}")
    def _amt(x):
        return f"{abs(x):,.0f} points" if inst.kind == "index" else f"₹{abs(x):,.0f}"
    rng_txt = (f"{_amt(lo_pts)} {'down' if lo_pts < 0 else 'up'} and {_amt(hi_pts)} {'up' if hi_pts > 0 else 'down'}")
    sm = [f"### {inst.name} - next trading day after {asof.date():%d %b %Y}",
          f"**Our view: {mood}.** Confidence: {conf_word}.", "",
          *([f"_The numbers lean {'up' if edge > 0 else 'down'}, but the tool noticed its own recent forecasts getting worse, "
             "so it is holding back today._", ""] if ("drift" in payload.get("reason", "") and abs(edge) >= 0.08) else []),
          f"- Chance it goes **UP by {thr_simple} or more**: **{round(100 * pu)} in 100**",
          f"- Chance it goes **DOWN by {thr_simple} or more**: **{round(100 * pdn)} in 100**",
          f"- Chance it stays **within {thr_simple}**: {round(100 * ps)} in 100", "",
          f"Most likely move: {exp_txt}. Most days it should land between {rng_txt}.", ""]
    if drivers:
        sm.append("**Why we think so:**")
        sm.append("")
        for f, c in payload.get("top_factors", [])[:4]:
            what = SIMPLE.get(f)
            if not what:
                continue
            val = _simple_value(f, xrow.get(f, np.nan))
            push = "helps the price go UP 🐂" if c > 0 else "pulls the price DOWN 🐻"
            sm.append(f"- {what[0].upper() + what[1:]} {val} - this usually {push}.")
        sm.append("")
    if analogs:
        ups = sum(a["next_session_points"] > 0 for a in analogs)
        _t = lambda n: f"{n} time" + ("" if n == 1 else "s")
        sm.append(f"**In the past:** on the {len(analogs)} days that looked most like today, the price went up the next day "
                  f"{_t(ups)} and down {_t(len(analogs) - ups)}.")
        sm.append("")
    if not rel.empty and b in rel.index and rel.loc[b, "days"] >= 20:
        right = rel.loc[b, "accuracy"]
        sm.append(f"**How often has this been right?** When we were this sure before, we were right about "
                  f"{round(10 * right)} times out of 10.")
        sm.append("")
    if upcoming:
        sm.append("**Big events coming up** (can cause bigger moves): " + "; ".join(f"{n} on {d}" for d, n in upcoming[:3]) + ".")
        sm.append("")
    sm.append("**Words used:** *Bullish* = expected to rise. *Bearish* = expected to fall. "
              + ("*Points* = the index number, e.g. Nifty going from 25,700 to 25,705 is up 5 points."
                 if inst.kind == "index" else "*₹ move* = change in the share price per share."))
    sm.append("")
    sm.append("**Remember:** this is a forecast, not a promise. Even a good forecast is wrong about 4 times in 10. "
              "For learning and paper testing only - not advice to buy or sell.")
    return {"symbol": inst.name, "exchange": inst.exchange, "asof": asof.date().isoformat(), "close": close,
            "p_up": pu, "p_down": pdn, "p_within": ps, "lean": lean, "signal": sig, "expected_points": exp_pts,
            "range_points": [lo_pts, hi_pts], "regime": payload["regime"], "drivers": drivers, "analogs": analogs,
            "reliability": rel_line, "track_record": overall, "caveats": caveats, "markdown": "\n".join(md), "simple_markdown": "\n".join(sm)}
