"""Small HTML helpers for Lab reports (no server, no extra installs)."""
from __future__ import annotations

import base64
import html
import io
import re

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
except Exception:   # charts are skipped where matplotlib is unavailable
    plt = None
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#1f2933;max-width:1100px;margin:28px auto;padding:0 20px;line-height:1.45}
h1{font-size:23px;margin:0 0 4px}h2{font-size:18px;margin:30px 0 8px;border-bottom:1px solid #e4e7eb;padding-bottom:4px}
h3{font-size:15px;margin:6px 0}.sub{color:#6b7785;font-size:13px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0}th,td{padding:4px 10px;border-bottom:1px solid #eef0f3;text-align:right}
th:first-child,td:first-child{text-align:left}th{color:#52606d}
.simple{background:#f3f8ff;border:1px solid #cfe0fb;border-radius:8px;padding:10px 14px;margin:6px 0 10px}
.tech{border-top:1px dashed #d5dae1;margin-top:8px;padding-top:4px}
.tag{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#52606d;margin-bottom:2px}
.card{border:1px solid #e4e7eb;border-radius:8px;padding:12px 16px;margin:12px 0;font-size:13.5px}
.ok{color:#2a9d6f;font-weight:600}.bad{color:#c0392b;font-weight:600}.muted{color:#6b7785}
.banner{background:#fff4e5;border:1px solid #f0c27b;padding:8px 12px;border-radius:6px;font-size:13px;margin:10px 0}
img{max-width:100%}ul{margin:4px 0;padding-left:20px}
"""


def _bold(s: str) -> str:
    return re.sub(r"[*][*](.+?)[*][*]", r"<b>\1</b>", s)


def md_to_html(md: str) -> str:
    try:
        import markdown  # type: ignore
        return markdown.markdown(md, extensions=["tables"])
    except Exception:
        out, in_table, in_list = [], False, False
        for line in md.splitlines():
            esc = html.escape(line)
            esc = _bold(esc)
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if set("".join(cells)) <= set("-: "):
                    continue
                if not in_table:
                    out.append("<table>"); in_table = True
                out.append("<tr>" + "".join("<td>" + _bold(html.escape(c)) + "</td>" for c in cells) + "</tr>")
                continue
            if in_table:
                out.append("</table>"); in_table = False
            if line.startswith("- "):
                if not in_list:
                    out.append("<ul>"); in_list = True
                out.append(f"<li>{esc[2:]}</li>"); continue
            if in_list:
                out.append("</ul>"); in_list = False
            if line.startswith("### "):
                out.append(f"<h3>{esc[4:]}</h3>")
            elif line.strip():
                out.append(f"<p>{esc}</p>")
        if in_table:
            out.append("</table>")
        if in_list:
            out.append("</ul>")
        return "\n".join(out)


def fig_b64(fig) -> str:
    if fig is None:
        return ""
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    rows = []
    for idx, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            if f and isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
                s = f.format(v)
            elif isinstance(v, float) and not np.isfinite(v):
                s = ""
            else:
                s = html.escape(str(v))
            cells.append(f"<td>{s}</td>")
        rows.append(f"<tr><td>{html.escape(str(idx))}</td>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def page(title: str, body: str) -> str:
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>"


def two_versions(r: dict) -> str:
    """Simple version (for anyone) first, then the technical version."""
    return (f"<div class='simple'><div class='tag'>Simple version - for anyone</div>{md_to_html(r['simple_markdown'])}</div>"
            f"<details open class='tech'><summary class='tag'>Technical version - detailed</summary>{md_to_html(r['markdown'])}</details>")
