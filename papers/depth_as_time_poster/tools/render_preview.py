"""Full-size local preview of the poster from LAYOUT.json (PIL), approximating Google Slides rendering.

- Arial -> Liberation Sans (metric-compatible). Montserrat (not installed) -> Inter, stretched
  horizontally by MONT_STRETCH so widths are conservative (Montserrat is wider than Inter).
- Text boxes use Slides' default insets (0.1 in left/right, 0.05 in top/bottom); table cells 0.1/0.05.
- ROUND_RECTANGLE uses the OOXML/Slides default corner (16.667% of the shorter side).
- Prints a warning for every text box or table cell whose wrapped text overflows its box, and
  outlines it in red in the preview.

Usage: python3 tools/render_preview.py [dpi]   (writes preview.png at dpi, default 100, and
preview_small.png at 40 dpi)
"""

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
L = json.loads((ROOT / "LAYOUT.json").read_text())
PAL = L["palette"]
DPI = int(sys.argv[1]) if len(sys.argv) > 1 else 100
LIB = "/usr/share/fonts/truetype/liberation/LiberationSans-"
INTER = "/ddn/scratch/nyu/awg4562/tools/fonts/inter/Inter-"
FONTS = {
    ("Arial", False, False): LIB + "Regular.ttf",
    ("Arial", True, False): LIB + "Bold.ttf",
    ("Arial", False, True): LIB + "Italic.ttf",
    ("Arial", True, True): LIB + "BoldItalic.ttf",
    ("Montserrat", False, False): INTER + "Medium.ttf",
    ("Montserrat", True, False): INTER + "Bold.ttf",
    ("Montserrat", False, True): INTER + "Italic.ttf",
    ("Montserrat", True, True): INTER + "Bold.ttf",
    # Inline math ({m|}, {msub|}): Times New Roman in Slides, Liberation Serif here (metric-compatible).
    ("Times New Roman", False, True): "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
    ("Times New Roman", True, True): "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
}
MONT_STRETCH = 1.12
LINE = {"Arial": 1.15, "Montserrat": 1.22, "Times New Roman": 1.15}  # natural line height / font size
ASC = {"Arial": 0.905, "Montserrat": 0.968, "Times New Roman": 0.891}
_cache = {}
WARN = []


def px(inch):
    return int(round(inch * DPI))


def col(c):
    if c is None:
        return None
    return PAL.get(c, c)


def font(name, bold, italic, size_pt):
    key = (name, bold, italic, round(size_pt * DPI / 72))
    if key not in _cache:
        _cache[key] = ImageFont.truetype(FONTS[(name, bold, italic)], max(1, key[3]))
    return _cache[key]


TOK = re.compile(r"\{(b|i|sub|sup|m|msub|c:[#\w]+|bc:[#\w]+|ic:[#\w]+)\|([^{}]*)\}")


def parse(s, base):
    """Markup -> list of paragraphs, each a list of runs (text, style dict)."""
    paras = []
    for para in s.split("\n"):
        runs, pos = [], 0
        for m in TOK.finditer(para):
            if m.start() > pos:
                runs.append((para[pos:m.start()], dict(base)))
            st = dict(base)
            tag = m.group(1)
            if tag == "b":
                st["bold"] = True
            elif tag == "i":
                st["italic"] = True
            elif tag in ("sub", "sup"):
                st["offset"] = tag
            elif tag in ("m", "msub"):
                st["font"], st["italic"] = "Times New Roman", True
                if tag == "msub":
                    st["offset"] = "sub"
            else:
                kind, c = tag.split(":")
                st["color"] = c
                st["bold"] = st["bold"] or kind == "bc"
                st["italic"] = st["italic"] or kind == "ic"
            runs.append((m.group(2), st))
            pos = m.end()
        if pos < len(para):
            runs.append((para[pos:], dict(base)))
        paras.append(runs)
    return paras


def run_font(st):
    size = st["size"] * (0.65 if st.get("offset") else 1.0)
    return font(st["font"], st["bold"], st["italic"], size)


def width(text, st):
    w = run_font(st).getlength(text)
    return w * (MONT_STRETCH if st["font"] == "Montserrat" else 1.0)


def wrap(paras, maxw):
    """Greedy word wrap. A word may span several styled runs. Returns (pieces, para_end, size)."""
    out = []
    for runs in paras:
        words, cur_word, spaces = [], [], []
        for text, st in runs:
            for tok in re.findall(r"\S+|\s+", text):
                if tok.isspace():
                    if cur_word:
                        words.append((cur_word, []))
                        cur_word = []
                    if words:
                        words[-1][1].append((tok, st))
                else:
                    cur_word.append((tok, st))
        if cur_word:
            words.append((cur_word, []))
        lines, line, linew = [], [], 0.0
        for pieces, trail in words:
            ww = sum(width(t, st) for t, st in pieces)
            if line and linew + ww > maxw:
                while line and line[-1][0].isspace():
                    linew -= line.pop()[2]
                lines.append(line)
                line, linew = [], 0.0
            for t, st in pieces:
                line.append((t, st, width(t, st)))
            linew += ww
            for t, st in trail:
                line.append((t, st, width(t, st)))
                linew += line[-1][2]
        while line and line[-1][0].isspace():
            line.pop()
        lines.append(line)
        for k, ln in enumerate(lines):
            size = max([p[1]["size"] for p in ln], default=None)
            out.append((ln, k == len(lines) - 1, size))
    return out


def draw_text_block(img, d, box, s, base, align, valign, spacing, space_after, eid, bullets=False):
    x0, y0, x1, y1 = box
    maxw = x1 - x0
    indent = 0
    paras = parse(s, base)
    if bullets:
        indent = width("•  ", base)
        maxw -= indent
    lines = wrap(paras, maxw)
    # heights
    heights = []
    for pieces, end, size in lines:
        size = size or base["size"]
        lh = LINE[base["font"]] * size * DPI / 72 * spacing / 100
        heights.append(lh + (space_after * DPI / 72 if end else 0))
    total = sum(heights) - (space_after * DPI / 72 if lines else 0)
    over = total > (y1 - y0) + 1
    for pieces, _, _ in lines:
        if sum(p[2] for p in pieces) > maxw + 1:
            over = True
    if over:
        WARN.append(f"OVERFLOW {eid}: text {total / DPI:.2f} in > box {(y1 - y0) / DPI:.2f} in")
    if valign == "MIDDLE":
        y = y0 + ((y1 - y0) - total) / 2
    elif valign == "BOTTOM":
        y = y1 - total
    else:
        y = y0
    first_in_para = True
    for (pieces, end, size), h in zip(lines, heights, strict=True):
        size = size or base["size"]
        lw = sum(p[2] for p in pieces)
        xs = x0 + indent
        if align == "CENTER":
            xs = x0 + indent + (maxw - lw) / 2
        elif align == "END":
            xs = x1 - lw
        lh_line = LINE[base["font"]] * size * DPI / 72 * spacing / 100
        base_y = y + (lh_line - LINE[base["font"]] * size * DPI / 72) / 2 + ASC[base["font"]] * size * DPI / 72
        if bullets and first_in_para:
            d.text((x0, base_y), "•", font=run_font(base), fill=col(base["color"]), anchor="ls")
        for tok, st, w in pieces:
            f = run_font(st)
            by = base_y
            if st.get("offset") == "sub":
                by += 0.18 * st["size"] * DPI / 72
            elif st.get("offset") == "sup":
                by -= 0.35 * st["size"] * DPI / 72
            c = col(st["color"])
            if st["font"] == "Montserrat":
                # draw stretched
                bw = int(f.getlength(tok)) + 4
                bh = int(st["size"] * DPI / 72 * 1.6) + 4
                tmp = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
                ImageDraw.Draw(tmp).text((0, int(st["size"] * DPI / 72 * 1.1)), tok, font=f,
                                         fill=c, anchor="ls")
                tmp = tmp.resize((max(1, int(bw * MONT_STRETCH)), bh))
                img.paste(tmp, (int(xs), int(by - st["size"] * DPI / 72 * 1.1)), tmp)
            else:
                d.text((xs, by), tok, font=f, fill=c, anchor="ls")
            xs += w
        y += h
        first_in_para = end
    return over


def rect_shape(d, box, shape, fill, outline, pt, dash=None):
    x0, y0, x1, y1 = box
    wpx = max(1, int(round(pt * DPI / 72))) if outline and pt else 0
    if shape == "ROUND_RECTANGLE":
        r = 0.16667 * min(x1 - x0, y1 - y0)
        d.rounded_rectangle(box, radius=r, fill=col(fill), outline=col(outline) if wpx else None,
                            width=wpx)
    else:
        if fill:
            d.rectangle(box, fill=col(fill))
        if wpx:
            if dash:
                seg = px(0.15)
                for xa in range(int(x0), int(x1), 2 * seg):
                    d.line([xa, y0, min(xa + seg, x1), y0], fill=col(outline), width=wpx)
                    d.line([xa, y1, min(xa + seg, x1), y1], fill=col(outline), width=wpx)
                for ya in range(int(y0), int(y1), 2 * seg):
                    d.line([x0, ya, x0, min(ya + seg, y1)], fill=col(outline), width=wpx)
                    d.line([x1, ya, x1, min(ya + seg, y1)], fill=col(outline), width=wpx)
            else:
                d.rectangle(box, outline=col(outline), width=wpx)


def cell_fill(fills, r, c):
    for key, v in fills.items():
        rr, cc = key.split(":")
        if int(rr) != r:
            continue
        if cc == "*":
            return v
        if "-" in cc:
            a, b = map(int, cc.split("-"))
            if a <= c <= b:
                return v
        elif int(cc) == c:
            return v
    return None


def draw_table(img, d, e):
    x, y = px(e["x"]), px(e["y"])
    cx = [x]
    for w in e["col_w"]:
        cx.append(cx[-1] + px(w))
    ry = [y]
    for h in e["row_h"]:
        ry.append(ry[-1] + px(h))
    covered = {}
    for r0, c0, rs, cs in e["merges"]:
        for r in range(r0, r0 + rs):
            for c in range(c0, c0 + cs):
                covered[(r, c)] = (r0, c0, rs, cs)
    for r, row in enumerate(e["rows"]):
        for c, s in enumerate(row):
            span = covered.get((r, c))
            if span and (r, c) != span[:2]:
                continue
            rs, cs = (span[2], span[3]) if span else (1, 1)
            box = (cx[c], ry[r], cx[c + cs], ry[r + rs])
            f = cell_fill(e["fills"], r, c)
            if f:
                d.rectangle(box, fill=col(f))
            base = dict(font=e["font"], size=e["size"], bold=r < e["header_rows"],
                        italic=False, color=e["color"])
            inner = (box[0] + px(0.1), box[1] + px(0.05), box[2] - px(0.1), box[3] - px(0.05))
            over = draw_text_block(img, d, inner, s, base, e["align"][c], "MIDDLE", 100, 0,
                                   f"{e['id']}[{r},{c}]")
            if over:
                d.rectangle(box, outline="red", width=3)
    lw = max(1, int(round(1.5 * DPI / 72)))
    d.line([cx[0], ry[0], cx[-1], ry[0]], fill=col("navy"), width=lw * 2)
    d.line([cx[0], ry[-1], cx[-1], ry[-1]], fill=col("navy"), width=lw * 2)
    for r in e["rules"]:
        d.line([cx[0], ry[r], cx[-1], ry[r]], fill=col("navy"), width=lw)


def render():
    W, H = L["page"]["width_in"], L["page"]["height_in"]
    img = Image.new("RGB", (px(W), px(H)), "white")
    d = ImageDraw.Draw(img)
    for e in L["elements"]:
        box = (px(e["x"]), px(e["y"]), px(e["x"] + e["w"]), px(e["y"] + e["h"]))
        t = e["type"]
        if t == "rect":
            rect_shape(d, box, e["shape"], e["fill"], e["outline"], e["outline_pt"], e.get("dash"))
        elif t == "image":
            p = ROOT / e["src"]
            if p.exists():
                im = Image.open(p).convert("RGBA")
                ar_slot, ar_img = e["w"] / e["h"], im.width / im.height
                if abs(ar_slot / ar_img - 1) > 0.01:
                    WARN.append(f"ASPECT {e['id']}: slot {ar_slot:.3f} vs image {ar_img:.3f}")
                im = im.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
                img.paste(im, box[:2], im)
                if im.width / (e["w"]) < 0:  # never
                    pass
            else:
                d.rectangle(box, fill="#EEEEEE", outline="#999999", width=2)
                WARN.append(f"MISSING image {e['src']}")
        elif t == "text":
            if e.get("fill") or e.get("outline"):
                rect_shape(d, box, "RECTANGLE", e.get("fill"), e.get("outline"), e["outline_pt"])
            base = dict(font=e["font"], size=e["size"], bold=e["bold"], italic=False,
                        color=e["color"])
            inner = (box[0] + px(0.1), box[1] + px(0.05), box[2] - px(0.1), box[3] - px(0.05))
            over = draw_text_block(img, d, inner, e["text"], base, e["align"], e["valign"],
                                   e["line_spacing"], e["space_after"], e["id"], e["bullets"])
            if over:
                d.rectangle(box, outline="red", width=4)
        elif t == "table":
            draw_table(img, d, e)
    return img


if __name__ == "__main__":
    img = render()
    img.save(ROOT / "preview.png", optimize=True)
    small = img.resize((px(L["page"]["width_in"]) * 40 // DPI, px(L["page"]["height_in"]) * 40 // DPI),
                       Image.LANCZOS)
    small.save(ROOT / "preview_small.png")
    for w in WARN:
        print(w)
    # Smallest font size used anywhere (pt), for the readability check.
    sizes = [e["size"] for e in L["elements"] if e["type"] in ("text", "table")]
    print(f"preview.png {img.size} at {DPI} dpi; font sizes used: {sorted(set(sizes))}")
