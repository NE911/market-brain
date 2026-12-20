"""Free notifications: a one-glance "bullish / bearish" summary after each daily forecast.

Channels (all free, all optional - configure in the web app's Settings or settings.json):
  * WhatsApp  - CallMeBot (free for personal use; messages go to your own number)
  * Email     - any SMTP account, e.g. Gmail with an "app password"
  * Telegram  - your own bot (free)
  * ntfy      - free push notifications to the ntfy app (pick a hard-to-guess topic name)
  * Android   - the Market Brain app shows a phone notification itself (no setup)
Secrets are stored only on your own PC/phone (settings.json) or as GitHub Actions secrets.
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import urllib.parse
import urllib.request
from email.mime.text import MIMEText

MOOD = {"bullish": "BULLISH 🐂", "bearish": "BEARISH 🐻", "uncertain": "NO CLEAR CALL ⚖️", "sideways": "SIDEWAYS ↔️"}


def summary_text(details: list[dict], asof_label: str = "") -> tuple[str, str]:
    """Short title + body. Example line: 'Nifty 50: BULLISH 🐂 - 62% chance up 5 points+'."""
    if not details:
        return "Market Brain", "No forecasts were produced."
    title_bits = [f"{d['name']}: {MOOD[d['mood']].split()[0].title()}" for d in details[:3]]
    title = "Market Brain - " + " | ".join(title_bits)
    lines = [f"*Market Brain* - next session after {details[0]['asof']}{(' ' + asof_label) if asof_label else ''}"]
    for d in details:
        thr = d["threshold"]
        if d.get("kind") == "stock" and thr.endswith("points"):
            thr = "₹" + thr.split()[0]
        what = f"up {thr}+: {d['p_up']:.0%} · down {thr}+: {d['p_down']:.0%}"
        warn = "" if d.get("validated") else " (low reliability)"
        ex = d.get("extras") or {}
        star = " ⭐STRONG" if ex.get("strong") else ""
        lines.append(f"• {d['name']}: {MOOD[d['mood']]}{star} - {what}{warn}")
        extra = []
        ml = (ex.get("ladder") or {}).get("most_likely")
        if ml:
            unit = " pts" if d.get("kind") == "index" and not ml["band"].endswith("%") else ""
            extra.append(f"if {ml['side']}: about {ml['band']}{unit}")
        if ex.get("range90"):
            lo, hi = ex["range90"]
            u = "₹" if d.get("kind") == "stock" else ""
            extra.append(f"9-in-10 range {'+' if lo >= 0 else '−'}{u}{abs(lo):,.0f} to {'+' if hi >= 0 else '−'}{u}{abs(hi):,.0f}")
        nc = d.get("news") or {}
        if nc.get("big_event"):
            extra.append("big news: " + ", ".join(e["name"].lower() for e in nc["events"] if e["big_move_risk"])[:60])
        if extra:
            lines.append("   " + " · ".join(extra))
    lines.append("Forecast, not a promise. Research & paper testing only - not advice.")
    return title, "\n".join(lines)


def _http_get(url: str, timeout=20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "MarketBrain/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(500).decode("utf-8", "replace")


def send_whatsapp(cfg: dict, title: str, body: str) -> str:
    phone, key = cfg.get("whatsapp_phone", "").strip(), cfg.get("whatsapp_apikey", "").strip()
    if not (phone and key):
        return "skipped (not set up)"
    url = ("https://api.callmebot.com/whatsapp.php?phone=" + urllib.parse.quote(phone) +
           "&apikey=" + urllib.parse.quote(key) + "&text=" + urllib.parse.quote(body))
    resp = _http_get(url)
    return "sent" if ("queued" in resp.lower() or "sent" in resp.lower() or "message" in resp.lower()) else f"check: {resp[:120]}"


def send_email(cfg: dict, title: str, body: str) -> str:
    host, user, pw, to = (cfg.get(k, "").strip() for k in ("email_smtp_host", "email_user", "email_password", "email_to"))
    if not (host and user and pw and to):
        return "skipped (not set up)"
    port = int(cfg.get("email_smtp_port") or 587)
    msg = MIMEText(body.replace("*", ""), "plain", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = title, user, to
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=30) as s:
            s.login(user, pw); s.sendmail(user, [x.strip() for x in to.split(",")], msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=30) as s:
            s.starttls(context=ssl.create_default_context()); s.login(user, pw)
            s.sendmail(user, [x.strip() for x in to.split(",")], msg.as_string())
    return "sent"


def send_telegram(cfg: dict, title: str, body: str) -> str:
    tok, chat = cfg.get("telegram_token", "").strip(), cfg.get("telegram_chat_id", "").strip()
    if not (tok and chat):
        return "skipped (not set up)"
    data = urllib.parse.urlencode({"chat_id": chat, "text": body.replace("*", "")}).encode()
    with urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data=data, timeout=20) as r:
        return "sent" if json.load(r).get("ok") else "failed"


def send_ntfy(cfg: dict, title: str, body: str) -> str:
    topic = cfg.get("ntfy_topic", "").strip()
    if not topic:
        return "skipped (not set up)"
    server = (cfg.get("ntfy_server") or "https://ntfy.sh").rstrip("/")
    req = urllib.request.Request(f"{server}/{urllib.parse.quote(topic)}", data=body.replace("*", "").encode("utf-8"),
                                 headers={"Title": title.encode("ascii", "ignore").decode() or "Market Brain"})
    with urllib.request.urlopen(req, timeout=20):
        return "sent"


CHANNELS = {"whatsapp": send_whatsapp, "email": send_email, "telegram": send_telegram, "ntfy": send_ntfy}


def config_from_env() -> dict:
    """GitHub Actions / server use: MB_WHATSAPP_PHONE, MB_WHATSAPP_APIKEY, MB_EMAIL_*, MB_TELEGRAM_*, MB_NTFY_TOPIC."""
    m = {"whatsapp_phone": "MB_WHATSAPP_PHONE", "whatsapp_apikey": "MB_WHATSAPP_APIKEY",
         "email_smtp_host": "MB_EMAIL_SMTP_HOST", "email_smtp_port": "MB_EMAIL_SMTP_PORT", "email_user": "MB_EMAIL_USER",
         "email_password": "MB_EMAIL_PASSWORD", "email_to": "MB_EMAIL_TO", "telegram_token": "MB_TELEGRAM_TOKEN",
         "telegram_chat_id": "MB_TELEGRAM_CHAT_ID", "ntfy_topic": "MB_NTFY_TOPIC"}
    return {k: os.environ.get(v, "") for k, v in m.items() if os.environ.get(v)}


def notify_all(cfg: dict, details: list[dict], asof_label: str = "") -> dict:
    title, body = summary_text(details, asof_label)
    out = {}
    for name, fn in CHANNELS.items():
        try:
            out[name] = fn(cfg, title, body)
        except Exception as e:   # never let a notification failure break the forecast
            out[name] = f"failed: {type(e).__name__}: {e}"
    out["_title"], out["_body"] = title, body
    return out


def send_message(cfg: dict, title: str, body: str) -> dict:
    """Send any short text (alerts, weekly report) over every channel that is set up."""
    out = {}
    for name, fn in CHANNELS.items():
        try:
            out[name] = fn(cfg, title, body)
        except Exception as e:
            out[name] = f"failed: {type(e).__name__}: {e}"
    return out
