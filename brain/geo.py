"""Online trends and geopolitics scan (free Google News RSS + market feeds), run with each morning forecast.

Topics scanned (India-focused): geopolitics and conflict, government / RBI / SEBI / Budget, global macro
(US Fed, crude oil, dollar, bond yields), trade and tariffs, foreign investor flows, and market trends.
For each topic it keeps the last ~36 hours of headlines, tags them, scores their tone, and lists which
sector themes are trending. It also reads the Caldara-Iacoviello daily Geopolitical Risk (GPR) index,
which the models already use as an input and which has 10+ years of history, so its effect is tested.

Headlines are context: they are shown with the call and stored in the journal so their value can be
measured on live data later. They do not change the tested percentages.
"""
from __future__ import annotations

import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .news import _get, parse_rss, tag, tone

GN = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
TOPICS = [
    ("geopolitics", "Geopolitics & conflict", "India (war OR border OR sanctions OR conflict OR missile OR geopolitical) when:2d"),
    ("government", "Government, RBI & SEBI", "(RBI policy OR repo rate OR Union Budget OR SEBI OR GST council OR government reform) India when:2d"),
    ("global", "Global macro", "(US Fed rate OR crude oil prices OR dollar index OR US bond yields OR global markets) when:2d"),
    ("trade", "Trade & tariffs", "(tariff OR trade deal OR export duty OR import duty) India when:2d"),
    ("flows", "Foreign investor flows", "(FII OR FPI) (selling OR buying OR outflow OR inflow) India stocks when:2d"),
    ("trend", "Market trends", "(Nifty OR Sensex) (outlook OR rally OR selloff OR sector) when:2d"),
]
THEMES = {
    "AI & tech": r"\bai\b|artificial intelligence|semiconductor|chip|data cent(er|re)|\bit stocks|software",
    "Defence": r"defen[cs]e|\bhal\b|bharat electronics|\bbel\b|missile",
    "Banks & finance": r"\bbank(s|ing)?\b|nbfc|lender|credit growth|\bpsu bank",
    "Oil & gas": r"crude|oil (price|marketing)|\bongc\b|\bgas\b|\bopec",
    "Autos & EV": r"\bauto(s|mobile)?\b|\bev\b|electric vehicle|two-wheeler|car sales",
    "Pharma & health": r"pharma|drug|\busfda\b|hospital",
    "Metals": r"\bsteel\b|metal|aluminium|copper|iron ore",
    "Power & energy": r"\bpower\b|renewable|solar|electricity|energy",
    "Infra & realty": r"infra(structure)?|real estate|realty|cement|construction",
    "Consumer & FMCG": r"\bfmcg\b|consumer|rural demand|retail",
    "Gold & silver": r"\bgold\b|\bsilver\b|bullion",
    "Rupee & rates": r"rupee|\binr\b|bond yield|repo|inflation|\bcpi\b",
}


def gpr_now(key: str = "NIFTY50") -> dict | None:
    """Latest daily Geopolitical Risk index and where it sits against the last 3 years."""
    p = Path("data_lab") / key / "gpr_daily.csv"
    if not p.exists():
        p = next(Path("data_lab").glob("*/gpr_daily.csv"), None)
    if not p:
        return None
    s = pd.read_csv(p, parse_dates=["date"]).set_index("date")["gprd"].astype(float).dropna().sort_index()
    if s.empty:
        return None
    last = s.iloc[-1]
    w = s[s.index > s.index[-1] - pd.Timedelta(days=1095)]
    pct = float((w < last).mean())
    level = "low" if pct < 0.5 else "normal" if pct < 0.75 else "high" if pct < 0.9 else "very high"
    return {"value": float(last), "asof": s.index[-1].date().isoformat(), "percentile_3y": pct, "level": level,
            "avg_7d": float(s.tail(7).mean())}


def scan(asof_utc: datetime | None = None, hours: int = 36, fetch=_get, per_topic: int = 6) -> dict:
    now = asof_utc or datetime.now(timezone.utc)
    since = now - timedelta(hours=hours)
    topics, errors, seen = [], [], set()
    all_heads = []
    for tid, name, q in TOPICS:
        url = GN.format(q=urllib.parse.quote(q))
        try:
            items = parse_rss(fetch(url), "Google News")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
            items = []
        heads = []
        for it in items:
            t = it.get("title", "")
            k = re.sub(r"\W+", " ", t.lower()).strip()[:90]
            if not t or k in seen:
                continue
            when = it.get("_dt")
            if when and when < since:
                continue
            seen.add(k)
            h = {"title": t, "source": it.get("source"), "link": it.get("link"), "when": when.isoformat() if when else None,
                 "tone": tone(t), "tags": tag(t)}
            heads.append(h)
        heads = heads[:per_topic]
        all_heads += heads
        sc = sum(h["tone"] for h in heads)
        topics.append({"id": tid, "name": name, "count": len(heads), "tone": sc,
                       "mood": "positive" if sc > 1 else "negative" if sc < -1 else "mixed" if heads else "quiet",
                       "headlines": heads})
    text = " ".join(h["title"].lower() for h in all_heads)
    themes = sorted(((n, len(re.findall(rx, text))) for n, rx in THEMES.items()), key=lambda x: -x[1])
    themes = [{"theme": n, "mentions": c} for n, c in themes if c > 0][:6]
    g = gpr_now()
    geo = next(t for t in topics if t["id"] == "geopolitics")
    hot = sum(1 for h in geo["headlines"] if h["tone"] < 0 or "geopolitics" in h["tags"])
    gl = (g or {}).get("level")
    risk = ("high" if hot >= 3 or gl == "very high" else "medium" if hot >= 1 or gl == "high" else "low")
    if not all_heads and errors:             # feeds unreachable: judge on the GPR index alone, and say so
        risk = {"very high": "high", "high": "medium"}.get(gl, "low") if gl else "unknown"
    return {"asof": now.isoformat(timespec="minutes"), "topics": topics, "themes": themes, "gpr": g,
            "risk": risk, "headline_count": len(all_heads), "errors": errors,
            "ok": bool(all_heads) or not errors}


def summary_line(sc: dict) -> str:
    g = sc.get("gpr") or {}
    parts = [f"geopolitical risk {sc['risk']}"]
    if g:
        parts.append(f"GPR index {g['value']:.0f} ({g['level']} vs last 3 years)")
    if sc.get("themes"):
        parts.append("trending: " + ", ".join(t["theme"] for t in sc["themes"][:3]))
    return "; ".join(parts)
