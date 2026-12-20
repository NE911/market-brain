"""Markdown for the new forecast extras: strong call, move-size ladder, 80/90% ranges, world markets, news."""
from __future__ import annotations

from ..news import news_markdown


def _amt(x: float, kind: str, pct_mode: bool, close: float) -> str:
    if pct_mode:
        return f"{100 * x / close:+.2f}%"
    return (f"{'+' if x >= 0 else '−'}₹{abs(x):,.2f}" if kind == "stock" else f"{'+' if x >= 0 else '−'}{abs(x):,.0f}")


def extras_markdown(ex: dict, world: dict | None, news: dict | None, *, kind: str, pct_mode: bool, close: float,
                    unit_word: str, simple: bool) -> str:
    out = []
    # ---- strong call
    st = ex.get("strong")
    if st:
        ca = st.get("check_accuracy")
        out.append(f"### ⭐ Strong call: {'UP' if st['direction'] == 'UP' else 'DOWN'}\n\n"
                   + (f"Today is one of the tool's most confident days. On days this confident it was right "
                      f"**{st['dev_accuracy']:.0%}** of the time in 2017–2022, and **{ca:.0%}** since 2023 "
                      f"({st['check_days']} days). It makes a call like this on about {st['days_per_year']:.0f} days a year."
                      if simple else
                      f"Confidence ≥ {st['cutoff']:.3f} ({st['tier'].replace('_', ' ')}). Dev 2017–22 accuracy "
                      f"{st['dev_accuracy']:.1%}; 2023+ check {ca:.1%} on n={st['check_days']} (~{st['days_per_year']:.1f}/yr)."))
    elif ex.get("strong_available"):
        rule = ex["strong_rule"]
        out.append(f"**Strong call:** not today. The tool marks a ⭐ strong call only on its most confident days "
                   f"(about {rule['days_per_year']:.0f} a year), when it was right about {rule['check_accuracy']:.0%} since 2023.")
    elif "strong_available" in ex:
        out.append("**Strong call:** not available for this one: in the 10-year test no confidence level was right "
                   "75% of the time on enough days.")
    # ---- ladder
    lad = ex.get("ladder")
    if lad:
        rows = ["| Move next session | Up 🔵 | Down 🔴 |", "|---|---|---|"]
        for b in lad["bands"]:
            rows.append(f"| {b['band']} {unit_word if not pct_mode else ''} | {100 * b['up']:.0f} in 100 | {100 * b['down']:.0f} in 100 |")
        rows.append(f"| Stays within {lad['within_label']} | {100 * lad['within']:.0f} in 100 | |")
        ml = lad["most_likely"]
        title = "### How big could the move be?" if simple else "### Move-size ladder (calibrated on 2017–22)"
        out.append(f"{title}\n\n" + "\n".join(rows) +
                   f"\n\nIf it goes **{ml['side']}**, the move is most likely about **{ml['band']}** {unit_word} "
                   f"(the middle of the expected sizes).")
    # ---- ranges
    if ex.get("range90"):
        r8, r9, cv = ex["range80"], ex["range90"], ex.get("range_cover", {})
        out.append("### Where it should close\n\n"
                   f"- **8 days in 10:** between {_amt(r8[0], kind, pct_mode, close)} and {_amt(r8[1], kind, pct_mode, close)}"
                   + (f" (checked since 2023: right {cv.get('80', 0):.0%} of days)" if cv else "") + "\n"
                   f"- **9 days in 10:** between {_amt(r9[0], kind, pct_mode, close)} and {_amt(r9[1], kind, pct_mode, close)}"
                   + (f" (checked since 2023: right {cv.get('90', 0):.0%} of days)" if cv else ""))
    # ---- world
    if world and world.get("markets"):
        lines = ["### World markets (known before the forecast)"]
        reg = world.get("regions", {})
        if reg:
            lines.append(" · ".join(f"**{k}** {'🔵' if v > 0 else '🔴'} {100 * v:+.2f}%" for k, v in reg.items()))
        for l in world.get("lines", []):
            lines.append(f"- {l}")
        if not simple:
            lines.append("\n| Market | Move | 10-yr link to next session |\n|---|---|---|")
            for m in world["markets"]:
                lines.append(f"| {m['label']} | {m['move_text']} | {m['corr']:+.2f} |")
        lines.append("\n*Source: Yahoo Finance daily closes; links measured over the last 10 years up to today.*")
        out.append("\n".join(lines))
    # ---- news
    if news:
        out.append(news_markdown(news, simple))
    return "\n\n".join(out)
