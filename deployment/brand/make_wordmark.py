"""Market Brain logo with name: graph mark + wordmark, text converted to outlines so it looks the same everywhere."""
import re, subprocess
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.boundsPen import BoundsPen

F = "/usr/share/fonts/opentype/inter/"
BOLD, MED = F + "InterDisplay-Bold.otf", F + "InterDisplay-Medium.otf"
_cache = {}


def text_path(text, font, size, x, y, tracking=0.0):
    """Return (svg path d, advance width) for text with baseline at (x, y)."""
    f = _cache.setdefault(font, TTFont(font))
    gs, cmap, upm = f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm
    s = size / upm
    pen = SVGPathPen(gs)
    cx = 0.0
    for ch in text:
        g = cmap[ord(ch)]
        tp = TransformPen(pen, (s, 0, 0, -s, x + cx, y))
        gs[g].draw(tp)
        cx += gs[g].width * s + tracking * size
    return pen.getCommands(), cx - tracking * size


def mark_group(src="graph.svg"):
    """Inner content of the graph mark, viewBox 166 196 692 692."""
    s = open(src).read()
    defs = re.search(r"<defs>.*?</defs>", s, re.S).group(0)
    body = s[s.index("</defs>") + 7:s.rindex("</svg>")]
    return defs, body


def lockup(kind, dark, out):
    defs, body = mark_group()
    ink = "#F3F5F9" if dark else "#0E1626"
    sub = "#9AA3B2" if dark else "#5B6474"
    blue = "#7B96F2" if dark else "#2C4FD6"
    bg = "#1D2027" if dark else "#FFFFFF"
    if kind == "horizontal":
        H = 260; mk = 200; pad = 40
        sc = mk / 692
        m = f'<g transform="translate({pad},{(H-mk)/2}) scale({sc}) translate(-166,-196)">{body}</g>'
        tx = pad + mk + 34
        d1, w1 = text_path("Market", BOLD, 92, tx, 150, -0.02)
        d2, w2 = text_path("Brain", BOLD, 92, tx + w1 + 22, 150, -0.02)
        d3, w3 = text_path("NEXT-SESSION FORECAST LAB", MED, 24, tx + 3, 196, 0.16)
        W = int(tx + max(w1 + 22 + w2, w3) + pad + 10)
    else:  # stacked
        mk = 300; W = 620
        sc = mk / 692
        m = f'<g transform="translate({(W-mk)/2},40) scale({sc}) translate(-166,-196)">{body}</g>'
        _, w1 = text_path("Market", BOLD, 88, 0, 0, -0.02)
        _, w2 = text_path("Brain", BOLD, 88, 0, 0, -0.02)
        _, w3 = text_path("NEXT-SESSION FORECAST LAB", MED, 22, 0, 0, 0.16)
        total = w1 + 20 + w2
        x0 = (W - total) / 2
        d1, _ = text_path("Market", BOLD, 88, x0, 440, -0.02)
        d2, _ = text_path("Brain", BOLD, 88, x0 + w1 + 20, 440, -0.02)
        d3, _ = text_path("NEXT-SESSION FORECAST LAB", MED, 22, (W - w3) / 2, 486, 0.16)
        H = 530
    bgrect = f'<rect width="{W}" height="{H}" fill="{bg}"/>' if out.endswith("_bg.svg") else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{defs}{bgrect}{m}'
           f'<path d="{d1}" fill="{ink}"/><path d="{d2}" fill="{blue}"/><path d="{d3}" fill="{sub}"/></svg>')
    open(out, "w").write(svg)
    png = out.replace(".svg", ".png")
    subprocess.run(["rsvg-convert", "-z", "3", out, "-o", png], check=True)
    return png


if __name__ == "__main__":
    for kind in ("horizontal", "stacked"):
        for dark in (False, True):
            tag = f"wordmark_{kind}_{'dark' if dark else 'light'}"
            lockup(kind, dark, tag + ".svg")       # see-through
            lockup(kind, dark, tag + "_bg.svg")    # with its background, for previews
    print("ok")
