"""Self-contained HTML research report (opens in any browser, no server needed)."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e7eb"
SERIES = ["#2f6fdb", "#e0782a", "#2a9d6f", "#9b59b6", "#9aa5b1", "#c0392b"]
REGIME_COL = ["#e8f3ec", "#fdf3e1", "#fbe4e4"]


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def _img(b64, alt):
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}"/>'


def chart_price_regimes(market, res1):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    d = res1["date"]
    close = market["close"].reindex(d)
    reg = res1["regime"].to_numpy()
    for k in range(int(reg.max()) + 1):
        m = reg == k
        ax.fill_between(d, close.min() * 0.97, close.max() * 1.03, where=m, color=REGIME_COL[min(k, 2)], step="mid", lw=0)
    ax.plot(d, close, color=INK, lw=1)
    _style(ax, "Index with filtered regime (green = low vol, amber = normal, red = high vol)")
    return _fig_to_b64(fig)


def chart_skill(res_by_h):
    fig, ax = plt.subplots(figsize=(10, 3))
    for k, (h, r) in enumerate(res_by_h.items()):
        r = r[r["y"] >= 0]
        y = r["y"].to_numpy().astype(int)
        P, C = np.stack(r["p"]), np.stack(r["p_clim"])
        ll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))
        lc = -np.log(np.clip(C[np.arange(len(y)), y], 1e-6, 1))
        skill = 1 - pd.Series(ll).rolling(250, min_periods=60).mean() / pd.Series(lc).rolling(250, min_periods=60).mean()
        ax.plot(r["date"], 100 * skill, color=SERIES[k], lw=1.4, label=f"{h}-day")
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("% better than climatology", fontsize=8, color=MUTED)
    _style(ax, "Rolling 250-day log-loss skill (above 0 = beating the base rate)")
    return _fig_to_b64(fig)


def chart_weights(r, experts):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    W = np.stack([r[f"w_{e}"].to_numpy() for e in experts])
    W = pd.DataFrame(W.T, index=r["date"]).rolling(10, min_periods=1).mean().T.to_numpy()
    ax.stackplot(r["date"], W, labels=experts, colors=SERIES[:len(experts)], alpha=0.85)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=len(experts), loc="upper left", bbox_to_anchor=(0, 1.18))
    _style(ax, "")
    return _fig_to_b64(fig)


def chart_calibration(r):
    r = r[r["y"] >= 0]
    P = np.stack(r["p"]); y = r["y"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for k, (cls, name) in enumerate([(2, "up"), (0, "down")]):
        p = P[:, cls]; hit = (y == cls).astype(float)
        bins = np.quantile(p, np.linspace(0, 1, 9))
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 7)
        xs = [p[idx == b].mean() for b in range(8) if (idx == b).any()]
        ys = [hit[idx == b].mean() for b in range(8) if (idx == b).any()]
        ax.plot(xs, ys, "o-", color=SERIES[k], ms=4, lw=1.2, label=f"P({name})")
    lo, hi = P[:, [0, 2]].min(), P[:, [0, 2]].max()
    ax.plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel("predicted", fontsize=8, color=MUTED); ax.set_ylabel("observed", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Calibration (1-day)")
    return _fig_to_b64(fig)


def chart_coverage(ev):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cc = ev["coverage_curve"]
    ax.plot([100 * f for f, _, _ in cc], [100 * a for _, a, _ in cc], "o-", color=SERIES[0], ms=4)
    ax.axhline(50, color=MUTED, ls="--", lw=0.8)
    ax.invert_xaxis()
    ax.set_xlabel("% of days kept (most confident)", fontsize=8, color=MUTED)
    ax.set_ylabel("directional accuracy %", fontsize=8, color=MUTED)
    _style(ax, "Accuracy vs coverage (1-day)")
    return _fig_to_b64(fig)


def chart_equity(r, ev, cost_bps):
    s = ev["strategy"]
    rr = r[r["y"] >= 0]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(rr["date"], 100 * np.array(s["bh_equity"]), color=MUTED, lw=1, label="buy & hold")
    ax.plot(rr["date"], 100 * np.array(s["equity"]), color=SERIES[0], lw=1.4, label=f"signal long/short/flat ({cost_bps:g} bps costs)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("cumulative log return %", fontsize=8, color=MUTED)
    _style(ax, "Simulated 1-day signal (research only - not a trading recommendation)")
    return _fig_to_b64(fig)


def _table(df: pd.DataFrame, fmt="{:.4f}") -> str:
    def f(v):
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else fmt.format(v)
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    body = "".join("<tr><td>" + html.escape(str(i)) + "</td>" + "".join(f"<td>{f(v)}</td>" for v in row) + "</tr>"
                   for i, row in zip(df.index, df.itertuples(index=False)))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def latest_card(payload: dict, date: str, h: int) -> str:
    sig = payload["signal"]
    col = {"BULLISH": "#2a9d6f", "BEARISH": "#c0392b"}.get(sig, "#6b7785")
    facs = "".join(f"<li><code>{html.escape(f)}</code> {v:+.2f}</li>" for f, v in payload["top_factors"])
    analogs = "".join(f"<li>{a['date']}: next day {a['next_return']:+.2%}</li>" for a in payload.get("analogs", []))
    trace = "".join(f"<li>{html.escape(t)}</li>" for t in payload["trace"])
    lo, hi = payload["range"]
    return f"""
<div class="card">
  <div class="kicker">Latest prediction · {date} close · {h}-session horizon</div>
  <div class="probs">
    <div><span>Up</span><b>{payload['p_up']:.0%}</b></div>
    <div><span>Sideways</span><b>{payload['p_side']:.0%}</b></div>
    <div><span>Down</span><b>{payload['p_down']:.0%}</b></div>
    <div><span>Signal</span><b style="color:{col}">{sig}</b></div>
  </div>
  <p><b>Regime:</b> {html.escape(payload['regime'])} · <b>Expected return:</b> {payload['expected_return']:+.2%}
     · <b>80% range:</b> {lo:+.2%} to {hi:+.2%} · <b>Confidence:</b> {payload['confidence']:.2f}</p>
  <div class="cols"><div><h4>Top linear factors (+ = bullish)</h4><ul>{facs}</ul></div>
  <div><h4>Closest historical analogues</h4><ul>{analogs or '<li>n/a</li>'}</ul></div></div>
  <h4>Brain trace</h4><ol class="trace">{trace}</ol>
</div>"""


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#1f2933;max-width:1080px;margin:32px auto;padding:0 20px;line-height:1.45}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 8px;border-bottom:1px solid #e4e7eb;padding-bottom:4px}
h4{margin:12px 0 4px;font-size:13px;color:#52606d}
.sub{color:#6b7785;font-size:13px} img{max-width:100%;display:block;margin:8px 0}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0}
th,td{padding:4px 10px;border-bottom:1px solid #eef0f3;text-align:right} th:first-child,td:first-child{text-align:left}
th{color:#52606d;font-weight:600}
.banner{background:#fff4e5;border:1px solid #f0c27b;padding:10px 14px;border-radius:6px;margin:14px 0;font-size:13px}
.ok{background:#eaf6ef;border-color:#9fd3b5}
.card{border:1px solid #e4e7eb;border-radius:8px;padding:16px 18px;margin:14px 0}
.kicker{font-size:12px;color:#6b7785;text-transform:uppercase;letter-spacing:.04em}
.probs{display:flex;gap:28px;margin:10px 0}.probs span{display:block;font-size:12px;color:#6b7785}.probs b{font-size:26px}
.cols{display:flex;gap:40px;flex-wrap:wrap} ul,ol{margin:4px 0;padding-left:20px;font-size:13px}
.trace li{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;margin:2px 0}
.grid2{display:flex;gap:16px;flex-wrap:wrap} .grid2 img{max-width:48%}
code{background:#f3f4f6;padding:0 4px;border-radius:3px}
"""


def write_report(path, brain, out: dict, evals: dict, latest: dict | None, synthetic: bool) -> Path:
    meta, res = out["meta"], out["results"]
    cfg = brain.cfg
    h1 = cfg.horizons[0]
    r1 = res[h1]
    parts = [f"<h1>Market Brain · walk-forward prediction test</h1>",
             f"<div class='sub'>Run <code>{meta['run_id']}</code> · mode <b>{meta['mode']}</b> · "
             f"{meta['start'].date()} → {meta['end'].date()} · horizons {cfg.horizons} · trials logged so far: {meta['n_trials']}</div>"]
    if synthetic:
        parts.append("<div class='banner'><b>SYNTHETIC DATA.</b> This run uses generated demo data to show how the system "
                     "works. None of these numbers say anything about the real market.</div>")
    for g in meta["governance"]:
        parts.append(f"<div class='banner {'ok' if 'locked' in g else ''}'>Governance: {html.escape(g)}</div>")
    if latest:
        parts.append(latest_card(latest["payload"], latest["date"], latest["h"]))
    parts.append("<h2>1 · Does it beat simple baselines?</h2>")
    for h, ev in evals.items():
        parts.append(f"<h4>{h}-session horizon · {ev['n']} evaluated predictions · abstained on {ev['abstain_rate']:.0%} of days · "
                     f"80% range covered {ev['range_coverage']:.0%} of outcomes</h4>")
        parts.append(_table(ev["table"]))
        dm = pd.DataFrame(ev["dm_tests"]).T
        dm.index.name = "Ensemble vs"
        parts.append("<div class='sub'>Diebold-Mariano test on log loss (negative stat = ensemble better; "
                     "p &lt; 0.05 needed to claim an edge)</div>" + _table(dm, "{:.3f}"))
    parts.append("<h2>2 · Skill over time and regimes</h2>")
    parts.append(_img(chart_price_regimes(brain.market, r1), "price and regimes"))
    parts.append(_img(chart_skill(res), "rolling skill"))
    for h, ev in evals.items():
        br = ev["by_regime"].copy(); br.index.name = f"{h}-day regime"
        parts.append(_table(br))
    by = pd.concat({f"{h}d": ev["by_year"] for h, ev in evals.items()}, axis=1)
    by.columns = [f"{a} {b} log-loss" for a, b in by.columns]; by.index.name = "year"
    parts.append(_table(by))
    parts.append("<h2>3 · How the Brain weighted its experts (1-day)</h2>")
    parts.append(_img(chart_weights(r1, cfg.experts + ["base_rate"]), "expert weights"))
    parts.append("<h2>4 · Calibration and abstention</h2>")
    parts.append("<div class='grid2'>" + _img(chart_calibration(r1), "calibration") + _img(chart_coverage(evals[h1]), "coverage") + "</div>")
    if "strategy" in evals[h1]:
        s = evals[h1]["strategy"]
        parts.append("<h2>5 · Economic test (after costs)</h2>")
        parts.append(_img(chart_equity(r1, evals[h1], cfg.cost_bps), "equity"))
        st = pd.DataFrame({"signal strategy": [s["sharpe"], s["max_dd"], s["turnover_per_yr"], s["exposure"]],
                           "buy & hold": [s["buyhold_sharpe"], s["buyhold_max_dd"], np.nan, 1.0]},
                          index=["Sharpe", "Max drawdown (log)", "Turnover / yr", "Exposure"])
        st.index.name = "metric"
        parts.append(_table(st, "{:.3f}"))
        parts.append(f"<div class='sub'>Deflated Sharpe probability (corrects for {s['n_trials']} logged trials): "
                     f"<b>{s['deflated_sharpe_prob']:.2f}</b> - below 0.95 means the result is not distinguishable from luck.</div>")
    parts.append("<h2>6 · Learning events</h2>")
    for h in cfg.horizons:
        rt = meta["retrains"][h]
        n_drift = sum(1 for x in rt if x[1] == "drift")
        dr = meta["drift_events"][h]
        parts.append(f"<p><b>{h}-day:</b> {len(rt)} retrains ({n_drift} triggered by drift). "
                     f"Drift detections: {', '.join(d for d, _ in dr[:12]) or 'none'}{' …' if len(dr) > 12 else ''}</p>")
    parts.append("<h2>7 · Data used</h2><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in meta["data_notes"]) + "</ul>")
    parts.append("<p class='sub'>Research and simulation output only. Not investment advice and not a guarantee of future results.</p>")
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Market Brain report {meta['run_id']}</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>"
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(doc, encoding="utf-8")
    return p
