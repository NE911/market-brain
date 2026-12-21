"""Live news and emotion check (free RSS feeds), run with each morning forecast.

What it does
- Reads recent headlines (last ~36 hours) about the share or the market from free feeds:
  Google News search, Economic Times Markets and Moneycontrol.
- Tags each headline with an event type: layoffs, acquisition or merger, new product launch, results,
  guidance, rating change, big order, probe or penalty, fraud, management change, stake sale, buyback or
  dividend, plant shutdown or strike, policy or RBI, war or tariffs ...
- Scores the tone of each headline (positive / negative words) and sums it up as the news emotion.
- Flags "big event" days (results, acquisitions, probes, fraud, large layoffs), when moves are usually
  bigger than normal, so the usual range may be too narrow.

What it does NOT do
- It does not change the model's percentages. Free feeds do not keep 10 years of dated headlines, so
  the effect of news cannot be tested on history. Instead every news check is saved with the forecast
  in the locked journal, so after a few months we can measure whether the news tone helped.
"""
from __future__ import annotations

import email.utils
import html
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

UA = {"User-Agent": "Mozilla/5.0 (MarketBrain research; +local)"}
def _gn(q: str) -> str:
    return "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})


# Indian market news. Moneycontrol's own RSS stopped updating in 2024, so each site's latest market stories
# come through Google News' site search (one source, always current); the direct feeds stay as a backup.
MARKET_FEEDS = [
    ("Moneycontrol", _gn("site:moneycontrol.com (Sensex OR Nifty OR stocks) when:1d")),
    ("Economic Times", _gn("site:economictimes.indiatimes.com markets when:1d")),
    ("Mint", _gn("site:livemint.com market when:1d")),
    ("Business Standard", _gn("site:business-standard.com markets when:1d")),
    ("CNBC-TV18", _gn("site:cnbctv18.com market when:1d")),
    ("NDTV Profit", _gn("site:ndtvprofit.com market when:1d")),
    ("Economic Times Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Mint", "https://www.livemint.com/rss/markets"),
]
CACHE_DIR = "news_cache"      # feeds saved by a browser where this computer can't reach the sites directly

# event type -> (emoji, plain name, usual direction: +1 good, -1 bad, 0 depends, big-move risk)
EVENTS = {
    "layoffs": ("✂️", "Layoffs / job cuts", -1, True, r"\blay-?offs?\b|job cuts?|retrench|downsiz|fires? \d|cut(s|ting)? \d[\d,]* jobs"),
    "acquisition": ("🤝", "Acquisition / merger", 0, True, r"acqui(re|res|red|sition)|merger|\bmerge\b|takeover|buy(s|ing)? (a )?stake|amalgamat|open offer"),
    "launch": ("🚀", "New product launch", 1, False, r"\blaunch(es|ed)?\b|unveil|rolls? out|introduc(es|ed) new|new model|debut"),
    "results": ("📊", "Results / earnings", 0, True, r"\bq[1-4]\b|quarter(ly)? (results|earnings|profit)|net profit|earnings|revenue (rises|falls|jumps|drops)|\bpat\b"),
    "beat": ("📈", "Beat / profit up", 1, False, r"beats? (estimates|expectations)|profit (rises|jumps|surges|up)|record (profit|sales|revenue)|strong (growth|demand)"),
    "miss": ("📉", "Miss / profit down", -1, False, r"miss(es|ed)? (estimates|expectations)|profit (falls|drops|declines|down|slumps)|loss widens|weak (demand|sales)"),
    "guidance": ("🧭", "Outlook change", 0, False, r"guidance|outlook|forecast (cut|raise)|lowers? (its )?forecast|raises? (its )?forecast"),
    "upgrade": ("⬆️", "Rating upgrade / target raised", 1, False, r"upgrade[sd]?|target (price )?(raised|hiked)|raises? target|initiates? .*buy|overweight"),
    "downgrade": ("⬇️", "Rating downgrade / target cut", -1, False, r"downgrade[sd]?|target (price )?cut|cuts? target|underweight|\bsell rating"),
    "order": ("📦", "Big order / contract", 1, False, r"\border(s)? (worth|win|from)|bags? (order|contract)|wins? (order|contract|deal)|secures? (order|contract)"),
    "probe": ("⚖️", "Probe / penalty / regulator", -1, True, r"\bprobe\b|penalt|\bfine[sd]?\b|\bsebi\b.*(order|notice|ban)|show.?cause|\braid|\bED\b|enforcement directorate|investigation|lawsuit|\bban(s|ned)?\b"),
    "fraud": ("🚨", "Fraud / governance issue", -1, True, r"fraud|scam|forensic|accounting (issue|irregular)|whistle-?blower|default(s|ed)?\b"),
    "management": ("👔", "Top management change", -1, False, r"\bresign|steps down|quits|\bceo\b.*(exit|leaves|appointed)|appoints? .*(ceo|md|chairman)"),
    "stake_sale": ("💼", "Stake sale / block deal", -1, False, r"stake sale|block deal|bulk deal|offload|promoters? (sell|pledge)|\bofs\b|offer for sale|pledge"),
    "payout": ("💰", "Buyback / dividend / bonus", 1, False, r"buy-?back|dividend|bonus (issue|shares)|stock split"),
    "disruption": ("🏭", "Plant shutdown / strike / fire", -1, False, r"shut ?down|\bstrike\b|lockout|\bfire\b|outage|recall"),
    "policy": ("🏛️", "Government / RBI policy", 0, True, r"\brbi\b|repo rate|budget|\bgst\b|policy|government (approves|clears)|cabinet|subsid|\bpli\b"),
    "geopolitics": ("🌍", "War / tariffs / global tension", -1, True, r"\bwar\b|missile|attack|tariff|sanction|border tension|conflict|geopolitic"),
    "fii": ("🌐", "Foreign investor flows", 0, False, r"\bfii|\bfpi|foreign (investors|funds) (sell|buy|pull|pour)"),
}
POS = set("""gain gains rise rises rising rose jump jumps jumped surge surges surged rally rallies rallied soar soars soared
high record strong robust beat beats upbeat optimism optimistic upgrade upgraded boost boosts boosted growth grows grew
profit profits win wins won bullish recovery recovers recovered positive buy outperform expands expansion approval approved
launch launches launched order orders breakthrough upgrades raises raised hikes hiked beats tops""".split())
NEG = set("""fall falls falling fell drop drops dropped slump slumps slumped plunge plunges plunged crash crashes crashed
low weak weaker miss misses missed loss losses decline declines declined cut cuts cutting downgrade downgraded fear fears
bearish selloff sell-off concern concerns worry worries risk risks probe penalty fraud scam default layoffs layoff
resigns resignation strike shutdown war downgrades cuts lowers slashes tariff tariffs sanctions slowdown recession pressure negative warning warns""".split())


_CACHE: dict[str, tuple[float, bytes]] = {}


def _get(url: str, timeout: float = 8.0) -> bytes:
    import time
    hit = _CACHE.get(url)
    if hit and time.time() - hit[0] < 600:          # same feed reused for every symbol in one run
        return hit[1]
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except Exception:
        data = _from_cache_file(url)
        if data is None:
            raise
    _CACHE[url] = (time.time(), data)
    return data


def _cache_path(url: str):
    import hashlib
    from pathlib import Path
    return Path(CACHE_DIR) / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".xml")


def _from_cache_file(url: str, max_age_h: float = 12) -> bytes | None:
    import time
    p = _cache_path(url)
    if p.exists() and time.time() - p.stat().st_mtime < max_age_h * 3600:
        return p.read_bytes()
    return None


def save_browser_items(by_url: dict) -> int:
    """by_url: {feed url: [{"t": title, "d": pubDate, "l": link}]} gathered by a browser. Written as small RSS files."""
    from pathlib import Path
    from xml.sax.saxutils import escape
    Path(CACHE_DIR).mkdir(exist_ok=True)
    n = 0
    for url, items in by_url.items():
        if not isinstance(items, list):
            continue
        body = "".join(f"<item><title>{escape(i.get('t', ''))}</title><pubDate>{escape(i.get('d', ''))}</pubDate>"
                       f"<link>{escape(i.get('l', ''))}</link></item>" for i in items)
        _cache_path(url).write_text(f"<?xml version='1.0'?><rss><channel>{body}</channel></rss>", encoding="utf-8")
        n += 1
    return n


def browser_plan(names_kinds: list[tuple[str, str]] | None = None) -> dict:
    """Feed URLs grouped by website, for a browser to collect when the sites are blocked here.
    names_kinds: (name, kind) of each watchlist item for its Google News search."""
    from urllib.parse import urlparse
    urls = [u for _, u in MARKET_FEEDS]
    for name, kind in names_kinds or []:
        q = re.sub(r"\(.*?\)", "", name).strip()
        query = f'"{q}" stock' if kind == "stock" else f"{q} stock market"
        urls.append("https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": f"{query} when:2d", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}))
    try:
        from .geo import TOPICS, GN
        for t in TOPICS:
            q = t[1] if isinstance(t, (list, tuple)) else t.get("q")
            if q:
                urls.append(GN.format(q=urllib.parse.quote(q)))
    except Exception:
        pass
    plan = {}
    for u in urls:
        o = urlparse(u)
        plan.setdefault(f"{o.scheme}://{o.netloc}", []).append(u)
    return plan


JS_TAIL = 'const C=x=>x?x[1].replace(/<!\\[CDATA\\[|\\]\\]>/g,\'\').replace(/&amp;/g,\'&\').replace(/&#39;|&apos;/g,"\'").replace(/&quot;/g,\'"\').trim():\'\';await Promise.all(U.map(async u=>{try{const txt=await (await fetch(u)).text();out[u]=txt.split(/<item[ >]/).slice(1).map(it=>({t:C(it.match(/<title[^>]*>([\\s\\S]*?)<\\/title>/)).slice(0,150),d:C(it.match(/<pubDate[^>]*>([\\s\\S]*?)<\\/pubDate>/))})).filter(i=>!i.d||Date.parse(i.d)>lim).slice(0,PER)}catch(e){out[u]=\'err \'+e}}));return JSON.stringify(out)})()'


def browser_js(urls: list[str], per_feed: int = 6) -> str:
    """JavaScript for a page on the same website: fetch each feed and return only recent headlines (small)."""
    import json as _j
    return ("(async()=>{const U=" + _j.dumps(urls) + ";const out={};const lim=Date.now()-48*3600e3;" + JS_TAIL.replace("PER", str(per_feed)))


def parse_rss(xml_bytes: bytes, source: str) -> list[dict]:
    out = []
    root = ET.fromstring(xml_bytes)
    for it in root.iter("item"):
        title = html.unescape((it.findtext("title") or "").strip())
        if not title:
            continue
        link = (it.findtext("link") or "").strip()
        src = it.find("source")
        pub = it.findtext("pubDate")
        try:
            when = email.utils.parsedate_to_datetime(pub) if pub else None
            if when and when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
        except Exception:
            when = None
        out.append({"title": title, "link": link, "source": (src.text.strip() if src is not None and src.text else source),
                    "time": when.isoformat() if when else None, "_dt": when})
    return out


def tone(text: str) -> float:
    words = re.findall(r"[a-z][a-z\-]+", text.lower())
    p = sum(w in POS for w in words); n = sum(w in NEG for w in words)
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def tag(text: str) -> list[str]:
    t = text.lower()
    return [k for k, (_e, _n, _d, _b, rx) in EVENTS.items() if re.search(rx, t, flags=re.I)]


def _keywords(name: str, ticker: str, kind: str) -> list[str]:
    base = re.sub(r"\(.*?\)", "", name).strip()
    kws = {base.lower(), ticker.split(".")[0].lower().lstrip("^")}
    first = base.split()[0].lower()
    if kind == "stock" and len(first) > 3:
        kws.add(first)
    if kind == "index":
        kws |= {"nifty", "sensex", "dalal street", "stock market", "markets", "indian shares", "bse", "nse"}
    return [k for k in kws if k]


def news_check(name: str, ticker: str, kind: str, asof_utc: datetime | None = None, hours: int = 36,
               max_items: int = 12, fetch=_get) -> dict:
    """Return headlines with event tags, the news emotion and a big-event flag. Never raises."""
    now = asof_utc or datetime.now(timezone.utc)
    since = now - timedelta(hours=hours)
    q = re.sub(r"\(.*?\)", "", name).strip()
    query = f'"{q}" stock' if kind == "stock" else f"{q} stock market"
    feeds = [("Google News", "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{query} when:2d", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}))] + MARKET_FEEDS
    items, errors, ok = [], [], 0
    for src, url in feeds:
        try:
            items += parse_rss(fetch(url), src); ok += 1
        except Exception as e:      # offline, blocked or feed changed: keep going
            errors.append(f"{src}: {type(e).__name__}")
    kws = _keywords(name, ticker, kind)
    seen, picked = set(), []
    for it in sorted(items, key=lambda x: x["_dt"] or now, reverse=True):
        if it["_dt"] and not (since <= it["_dt"] <= now + timedelta(hours=1)):
            continue
        key = re.sub(r"\W+", " ", it["title"].lower()).strip()[:80]
        if key in seen:
            continue
        low = it["title"].lower()
        if it["source"] not in ("Google News",) and not any(k in low for k in kws):
            # market-wide feeds: keep only headlines that mention the share/index
            if not (kind == "index" and tag(it["title"])):
                continue
        seen.add(key)
        tags = tag(it["title"]); sc = tone(it["title"])
        picked.append({"title": it["title"], "link": it["link"], "source": it["source"], "time": it["time"],
                       "tags": tags, "tone": sc})
        if len(picked) >= max_items:
            break
    n = len(picked)
    avg = sum(p["tone"] for p in picked) / n if n else 0.0
    counts: dict[str, int] = {}
    for p in picked:
        for t in p["tags"]:
            counts[t] = counts.get(t, 0) + 1
    big = [t for t in counts if EVENTS[t][3]]
    if not ok:
        mood, label = "unknown", "News could not be read (offline or feeds unavailable)"
    elif n == 0:
        mood, label = "quiet", "Quiet: no fresh headlines"
    elif avg > 0.2:
        mood, label = "positive", "Mostly positive news"
    elif avg < -0.2:
        mood, label = "negative", "Mostly negative news"
    else:
        mood, label = "mixed", "Mixed news"
    events = [{"type": t, "emoji": EVENTS[t][0], "name": EVENTS[t][1], "count": c,
               "usually": {1: "good for the price", -1: "bad for the price", 0: "can go either way"}[EVENTS[t][2]],
               "big_move_risk": EVENTS[t][3]} for t, c in sorted(counts.items(), key=lambda x: -x[1])]
    note = ""
    if big:
        note = ("Big-event news (" + ", ".join(EVENTS[t][1].lower() for t in big) + "): moves on such days are often "
                "bigger than usual, so the usual range may be too narrow. The percentages do not include news.")
    return {"fetched_feeds": ok, "errors": errors, "headlines": picked, "count": n, "tone": avg, "mood": mood,
            "label": label, "events": events, "big_event": bool(big), "note": note,
            "checked_at": now.isoformat(timespec="minutes")}


def news_markdown(nc: dict, simple: bool = True) -> str:
    if not nc:
        return ""
    lines = [f"**News & emotion:** {nc['label']}" + (f" (tone {nc['tone']:+.2f}, {nc['count']} headlines)" if nc["count"] else "") + "."]
    for e in nc["events"][:5]:
        lines.append(f"- {e['emoji']} **{e['name']}** ×{e['count']} - {e['usually']}" + (" · bigger moves likely" if e["big_move_risk"] else ""))
    if nc["note"]:
        lines.append(f"\n> ⚠️ {nc['note']}")
    for h in nc["headlines"][:5]:
        lines.append(f"- [{h['title']}]({h['link']}) - *{h['source']}*")
    lines.append("\n*News is shown as context; it is not part of the tested percentages.*")
    return "\n".join(lines)
