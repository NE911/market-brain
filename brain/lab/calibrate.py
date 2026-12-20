"""Turn a 10-year backtest into three honest extras for every daily forecast.

1. Strong calls   - days the tool is confident enough that, in the 2017-2022 development years, its
                    direction was right at least 75% (or 80%) of the time. The confidence cut-off is
                    fixed on those years only and then checked, untouched, on 2023 onwards.
2. Move-size ladder - chances of moving up or down by 1x, 2x, 4x, 10x, 20x the threshold
                    (Nifty: 5, 10, 20, 50, 100 points), shown as bands (5-10, 10-20, ...).
                    The shape of big vs small moves is learnt on 2017-2022 and checked on 2023+.
3. 80% and 90% ranges - "it should close between A and B": the 80% range is the model's own;
                    the 90% range widens it by a factor fitted on 2017-2022; both checked on 2023+.

Everything here uses only the backtest's out-of-sample predictions, so no future data leaks in.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEV_END = "2022-12-31"
Z80 = 1.2816
LADDER_MULT = [1, 2, 4, 10, 20]          # points mode: 5 -> 5, 10, 20, 50, 100
LADDER_MULT_PCT = [1, 2, 3, 5]           # % mode: 1% -> 1, 2, 3, 5 %
ZGRID = np.round(np.arange(0, 8.01, 0.05), 2)


def _scale_pts(df: pd.DataFrame) -> pd.Series:
    """Model's own volatility for each day, in points (from its 80% range)."""
    lo = df["close"] * (np.exp(df["lo"]) - 1)
    hi = df["close"] * (np.exp(df["hi"]) - 1)
    return ((hi - lo) / 2 / Z80).clip(lower=1e-9)


def _ladder_levels(T_pts: float, close: float, mode: str) -> list[float]:
    mult = LADDER_MULT if mode == "points" else LADDER_MULT_PCT
    return [T_pts * m for m in mult]


def fit(pred: pd.DataFrame, T_points: float | None, T_pct: float | None) -> dict:
    """Fit on 2017-2022, check on 2023+. `pred` is the backtest predictions frame."""
    d = pred.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["conf"] = np.maximum(d["p_up"], d["p_down"])
    d["s"] = _scale_pts(d)
    dev, conf = d[d["date"] <= DEV_END], d[d["date"] > DEV_END]
    out: dict = {"fitted_on": "2017-2022", "checked_on": "2023 onwards"}

    # ---- 1. strong-call cut-offs (fixed on dev, then checked) -------------------------------
    tiers = []
    for name, target, min_n in (("strong", 0.75, 60), ("very_strong", 0.80, 30)):
        cut = None
        for c in np.arange(0.50, 0.95, 0.005):
            sub = dev[dev["conf"] >= c]
            if len(sub) < min_n:
                break
            if sub["correct"].mean() >= target:
                cut = float(round(c, 3)); break
        if cut is None:
            tiers.append({"tier": name, "target": target, "cutoff": None,
                          "note": f"no confidence level reached {target:.0%} on at least {min_n} development days"})
            continue
        dsub, csub = dev[dev["conf"] >= cut], conf[conf["conf"] >= cut]
        years = max((conf["date"].max() - conf["date"].min()).days / 365.25, 1e-9)
        tiers.append({"tier": name, "target": target, "cutoff": cut,
                      "dev_days": int(len(dsub)), "dev_accuracy": float(dsub["correct"].mean()),
                      "check_days": int(len(csub)),
                      "check_accuracy": float(csub["correct"].mean()) if len(csub) else None,
                      "days_per_year": float(len(csub) / years),
                      "share_of_days": float(len(csub) / max(len(conf), 1))})
    out["strong"] = tiers
    out["all_days_check_accuracy"] = float(conf["correct"].mean()) if len(conf) else None

    # ---- 2. move-size ladder: survival of |move| / model volatility -------------------------
    z_dev = (dev["actual_points"].abs() / dev["s"]).to_numpy()
    surv = [float((z_dev >= z).mean()) for z in ZGRID]
    # ladder steps scaled to how much this instrument really moves: keep adding steps (1x, 2x, 4x, 10x ...
    # the threshold) while a move that big still happens on at least ~3% of days
    s_med = float(dev["s"].median()); T_typ = T_points if T_points is not None else float(dev["close"].median()) * T_pct
    cands = [1, 2, 4, 10, 20, 40, 60, 100, 150, 200] if T_points is not None else [1, 2, 3, 4, 5, 7, 10]
    def S0(z):
        return float((z_dev >= z).mean())
    mult = []
    for m in cands:
        mult.append(m)
        if len(mult) >= 3 and S0(m * T_typ / s_med) < 0.03:
            break
    out["ladder"] = {"zgrid_step": 0.05, "survival": [round(x, 5) for x in surv],
                     "mode": "points" if T_points is not None else "pct", "mult": mult}
    # check: predicted vs actual frequency of 'up >= level' on 2023+
    rows = []
    for m in out["ladder"]["mult"]:
        pr, ac = [], []
        for _, r in conf.iterrows():
            T = T_points if T_points is not None else r["close"] * T_pct
            lad = ladder_probs(out["ladder"], r["p_up"], r["p_down"], r["s"], T)
            k = out["ladder"]["mult"].index(m)
            pr += [lad["up"][k], lad["down"][k]]
            ac += [float(r["actual_points"] >= T * m), float(r["actual_points"] <= -T * m)]
        pr, ac = np.array(pr), np.array(ac)
        base = float(np.mean(ac))
        brier = float(np.mean((pr - ac) ** 2)); brier0 = float(np.mean((base - ac) ** 2))
        rows.append({"level_x": m, "predicted": float(pr.mean()), "actual": base,
                     "brier": brier, "brier_base": brier0, "skill": float(1 - brier / brier0) if brier0 else 0.0})
    out["ladder_check"] = rows

    # ---- 3. 80% / 90% ranges ----------------------------------------------------------------
    def cover(df, k):
        mid = df["close"] * (np.exp((df["lo"] + df["hi"]) / 2) - 1)
        half = df["s"] * Z80 * k
        return float(((df["actual_points"] >= mid - half) & (df["actual_points"] <= mid + half)).mean())
    k90 = 1.0
    for k in np.arange(1.0, 3.0, 0.01):
        if cover(dev, k) >= 0.90:
            k90 = float(round(k, 2)); break
    out["health"] = health(d, k90)
    out["ranges"] = {"k90": k90, "cover80_dev": cover(dev, 1.0), "cover80_check": cover(conf, 1.0),
                     "cover90_dev": cover(dev, k90), "cover90_check": cover(conf, k90)}
    return out


def ladder_probs(lad: dict, p_up: float, p_down: float, s_pts: float, T_pts: float) -> dict:
    """P(up >= m*T) and P(down >= m*T) for each multiple m.

    The model gives P(up >= T) directly. Beyond T we scale it by how often moves that already
    reached T went on to reach m*T, given today's volatility (fitted on 2017-2022).
    """
    surv = np.asarray(lad["survival"]); step = lad["zgrid_step"]

    def S(z):
        i = min(int(round(z / step)), len(surv) - 1)
        return max(float(surv[i]), 1e-6)
    base = S(T_pts / s_pts)
    up, dn = [], []
    for m in lad["mult"]:
        f = min(1.0, S(m * T_pts / s_pts) / base)
        up.append(float(p_up * f)); dn.append(float(p_down * f))
    return {"up": up, "down": dn}


def apply(cal: dict | None, *, p_up: float, p_down: float, close: float, range80: tuple[float, float],
          T_pts: float, unit: str, pct_mode: bool, kind: str) -> dict:
    """Extras for today's forecast: strong-call flag, band ladder, 80/90% ranges."""
    lo, hi = range80
    s = max((hi - lo) / 2 / Z80, 1e-9); mid = (lo + hi) / 2
    out: dict = {"range80": [lo, hi]}
    if not cal:
        return out
    out["health"] = cal.get("health")
    k90 = cal["ranges"]["k90"]
    out["range90"] = [mid - s * Z80 * k90, mid + s * Z80 * k90]
    out["range_cover"] = {"80": cal["ranges"]["cover80_check"], "90": cal["ranges"]["cover90_check"]}
    conf = max(p_up, p_down); direction = "UP" if p_up >= p_down else "DOWN"
    tier = None
    for t in cal["strong"]:
        if t.get("cutoff") is not None and conf >= t["cutoff"]:
            tier = t
    out["strong"] = ({"tier": tier["tier"], "direction": direction, "cutoff": tier["cutoff"],
                      "dev_accuracy": tier["dev_accuracy"], "check_accuracy": tier["check_accuracy"],
                      "check_days": tier["check_days"], "days_per_year": tier["days_per_year"]} if tier else None)
    best = [t for t in cal["strong"] if t.get("cutoff") is not None]
    out["strong_available"] = bool(best)
    if best:
        b = best[0]
        out["strong_rule"] = {"cutoff": b["cutoff"], "check_accuracy": b["check_accuracy"], "days_per_year": b["days_per_year"]}
    lad = ladder_probs(cal["ladder"], p_up, p_down, s, T_pts)
    mult = cal["ladder"]["mult"]
    levels = [T_pts * m for m in mult]

    def lab(x):
        if pct_mode:
            return f"{100 * x / close:g}%"
        return f"₹{x:,.4g}" if kind == "stock" else f"{x:,.4g}"
    bands = []
    for i, lv in enumerate(levels):
        nxt = levels[i + 1] if i + 1 < len(levels) else None
        pu = lad["up"][i] - (lad["up"][i + 1] if nxt else 0.0)
        pd_ = lad["down"][i] - (lad["down"][i + 1] if nxt else 0.0)
        name = f"{lab(lv)}–{lab(nxt)}" if nxt else f"{lab(lv)}+"
        bands.append({"band": name, "up": max(pu, 0.0), "down": max(pd_, 0.0)})
    out["ladder"] = {"levels": [lab(x) for x in levels], "up": lad["up"], "down": lad["down"], "bands": bands,
                     "within": max(0.0, 1 - p_up - p_down), "within_label": f"±{lab(T_pts)}"}
    # typical size: the band that holds the middle (median) of the move, on the side the tool leans to
    side = "up" if p_up >= p_down else "down"
    tot = lad[side][0]
    typical = bands[-1]["band"]
    if tot > 0:
        cum = 0.0
        for b in bands:
            cum += b[side]
            if cum >= tot / 2:
                typical = b["band"]; break
    out["ladder"]["most_likely"] = {"side": side, "band": typical, "p": tot}
    return out


def fit_from_files(out_dir: str | Path, stem: str, T_points: float | None, T_pct: float | None) -> dict | None:
    """Fit from an existing backtest's predictions CSV and store it in its summary JSON."""
    out_dir = Path(out_dir)
    pp, sp = out_dir / f"{stem}_predictions.csv", out_dir / f"{stem}_summary.json"
    if not pp.exists() or not sp.exists():
        return None
    cal = fit(pd.read_csv(pp), T_points, T_pct)
    s = json.loads(sp.read_text()); s["calibration"] = cal
    sp.write_text(json.dumps(s, indent=1, default=str))
    return cal


def load(out_dir: str | Path, stem: str) -> dict | None:
    sp = Path(out_dir) / f"{stem}_summary.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text()).get("calibration")


def health(d: pd.DataFrame, k90: float) -> dict:
    """Robustness checklist: does the edge hold year by year, recently, and with honest error bars?"""
    d = d.copy()
    d["year"] = d["date"].dt.year
    base_up = d["actual_up"].astype(float)
    years = []
    for y, g in d.groupby("year"):
        guess = max(g["actual_up"].mean(), 1 - g["actual_up"].mean())   # best fixed guess that year (hindsight)
        years.append({"year": int(y), "n": int(len(g)), "acc": float(g["correct"].mean()), "guess": float(guess)})
    beat = sum(1 for y in years if y["acc"] > y["guess"])
    # rolling 120-session accuracy vs rolling 'always up' guess
    roll = d["correct"].rolling(120).mean(); roll_g = base_up.rolling(120).mean()
    roll_g = np.maximum(roll_g, 1 - roll_g)
    step = max(1, len(d) // 120)
    curve = [{"date": d["date"].iloc[i].date().isoformat(), "acc": float(roll.iloc[i]), "guess": float(roll_g.iloc[i])}
             for i in range(119, len(d), step)]
    recent = d.tail(60)
    rec_acc = float(recent["correct"].mean()); rec_guess = float(max(recent["actual_up"].mean(), 1 - recent["actual_up"].mean()))
    # block bootstrap (20-day blocks) of the 2023+ edge over the best fixed guess
    chk = d[d["date"] > DEV_END].reset_index(drop=True)
    rng = np.random.default_rng(7); edges = []
    if len(chk) > 100:
        c = chk["correct"].to_numpy(float); u = chk["actual_up"].to_numpy(float); n = len(chk); B = 20
        for _ in range(1000):
            idx = np.concatenate([np.arange(s, min(s + B, n)) for s in rng.integers(0, n - B, n // B + 1)])[:n]
            g = u[idx].mean()
            edges.append(c[idx].mean() - max(g, 1 - g))
    ci = [float(np.percentile(edges, 2.5)), float(np.percentile(edges, 97.5))] if edges else None
    # rolling coverage of the 90% range over the last 250 sessions
    mid = d["close"] * (np.exp((d["lo"] + d["hi"]) / 2) - 1); half = d["s"] * Z80 * k90
    inside = ((d["actual_points"] >= mid - half) & (d["actual_points"] <= mid + half)).astype(float)
    cov250 = float(inside.tail(250).mean())
    checks = [
        {"name": "Beats the simple guess in most years", "ok": beat >= 0.6 * len(years), "detail": f"{beat} of {len(years)} years"},
        {"name": "Edge since 2023 is above zero (95% range)", "ok": bool(ci and ci[0] > 0),
         "detail": (f"{100 * ci[0]:+.1f} to {100 * ci[1]:+.1f} points" if ci else "too few days")},
        {"name": "Recent form (last 60 sessions) beats the guess", "ok": rec_acc > rec_guess, "detail": f"{rec_acc:.0%} vs {rec_guess:.0%}"},
        {"name": "9-in-10 range still right ~90% (last 250 sessions)", "ok": abs(cov250 - 0.90) <= 0.05, "detail": f"{cov250:.0%}"},
    ]
    score = sum(c["ok"] for c in checks)
    grade = {4: "A", 3: "B", 2: "C"}.get(score, "D")
    return {"years": years, "years_beaten": beat, "rolling": curve, "recent60": {"acc": rec_acc, "guess": rec_guess},
            "edge_ci_2023": ci, "cover90_last250": cov250, "checks": checks, "grade": grade}
