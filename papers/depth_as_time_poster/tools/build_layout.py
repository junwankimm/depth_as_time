"""Write LAYOUT.json: every poster element with position/size in inches (36 x 48 portrait).

LAYOUT.json drives three things: the poster figure sizes (make_poster_figures.py), the local preview
(render_preview.py), and the Google Slides batchUpdate requests (phase 2).

Rich-text markup inside "text" strings (no nesting):
  {b|bold}  {i|italic}  {sub|subscript}  {sup|superscript}
  {c:KEY|colored}  {bc:KEY|bold colored}  {ic:KEY|italic colored}
KEY is a palette key or a #RRGGBB hex. Paragraphs are separated by "\n".

Slides constraints honored here: shapes are RECTANGLE (corner radius of ROUND_RECTANGLE cannot be set
through the API, and the default radius is too large on big cards), so ROUND_RECTANGLE is used only for
small pills; text boxes keep Slides' default insets (0.1 in left/right, 0.05 in top/bottom), which the
preview reproduces.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

PAL = {
    # Reference poster (csfm_poster_v42_slide5.pptx)
    "purple": "#68448B",  # title, kickers, top strip
    "navy": "#1B2A4A",  # subtitle, body text, rules
    "plum": "#36274E",  # section header bars, TL;DR box
    "plum2": "#614782",  # TL;DR pill
    "gold": "#F2C14D",  # highlight on dark backgrounds, section numbers
    "dgold": "#C99412",  # big numbers on light backgrounds
    "goldline": "#D4A52E",  # takeaway box outline
    "palegold": "#FBF3DC",  # takeaway box fill
    "card": "#F5F7FA",  # card fill
    "frame": "#D5DBE5",  # section frame outline
    "slate": "#4A5568",  # secondary body text
    "caption": "#5F6B7E",  # captions, notes
    "light": "#D6DEEB",  # light text on plum
    "white": "#FFFFFF",
    # Paper palette (make_figures.py / paper.tex \definecolor)
    "release": "#2563EB",
    "guided": "#D6246E",
    "two_step": "#F28E2B",
    "four_step": "#9C6644",
    "flm": "#7A8594",
    "private": "#7C3AED",
    "alternating": "#0D9488",
    "short": "#D4A017",
    "hiGuided": "#FCE9F1",
    "hiPrivate": "#F2ECFE",
    "bandLM": "#E3ECFB",
    "bandOWT": "#FCEEDC",
    "bandFid": "#EEE8FC",
    "bandSample": "#E4F3E8",
}

HEAD = "Montserrat"
BODY = "Arial"
EL = []


def add(**kw):
    assert kw["id"] not in {e["id"] for e in EL}, kw["id"]
    for k in ("x", "y", "w", "h"):
        kw[k] = round(kw[k], 3)
    EL.append(kw)
    return kw


def rect(id, x, y, w, h, fill=None, outline=None, pt=0, shape="RECTANGLE", dash=None):
    return add(id=id, type="rect", shape=shape, x=x, y=y, w=w, h=h, fill=fill,
               outline=outline, outline_pt=pt, dash=dash)


def text(id, x, y, w, h, s, size, color="navy", font=BODY, bold=False, align="START",
         valign="TOP", spacing=100, space_after=0, bullets=False, fill=None, shape="TEXT_BOX",
         outline=None, pt=0):
    return add(id=id, type="text", shape=shape, x=x, y=y, w=w, h=h, text=s, size=size, color=color,
               font=font, bold=bold, align=align, valign=valign, line_spacing=spacing,
               space_after=space_after, bullets=bullets, fill=fill, outline=outline, outline_pt=pt)


def image(id, x, y, w, h, src, label):
    return add(id=id, type="image", x=x, y=y, w=w, h=h, src=src, label=label)


def table(id, x, y, w, h, rows, col_w, row_h, size, align, fills=None, merges=None, color="navy",
          header_rows=1, rules=None):
    assert abs(sum(col_w) - w) < 0.02, (id, sum(col_w), w)
    assert abs(sum(row_h) - h) < 0.02, (id, sum(row_h), h)
    return add(id=id, type="table", x=x, y=y, w=w, h=h, rows=rows, col_w=col_w, row_h=row_h,
               size=size, align=align, fills=fills or {}, merges=merges or [], color=color,
               font=BODY, header_rows=header_rows, rules=rules or [])


# ---------------------------------------------------------------------------------------------
W, H, M = 36.0, 48.0, 0.6
CW = W - 2 * M  # 34.8

# Header -------------------------------------------------------------------------------------
rect("top_strip", 0, 0, W, 0.28, fill="purple")
text("title_main", 0.5, 0.42, 23.0, 2.0, "Depthwise Refinement", 112, "purple", HEAD, bold=True)
text("title_sub", 0.5, 2.3, 23.0, 1.15, "in One-Step Language Generation", 62, "navy", HEAD,
     bold=True)
text("authors", 0.5, 3.42, 15.0, 0.68, "Junwan Kim, Hyunkyng Bae", 36, "navy")
text("affiliations", 0.5, 4.1, 15.0, 0.55, "New York University", 28, "slate")
# NYU lockup cropped from the reference deck (aspect 2418/432); right-aligned, centered on the title block.
LOGO_W = 10.5
image("logo_nyu", W - M - LOGO_W, 1.5, LOGO_W, round(LOGO_W * 432 / 2418, 3), "figures/nyu_logo.png",
      "NYU logo")
rect("header_rule", M, 4.75, CW, 0.08, fill="navy")

# Hero band -----------------------------------------------------------------------------------
HY, HH = 5.15, 7.6
rect("hero_card", M, HY, 20.9, HH, fill="card")
text("hero_kicker", M + 0.2, HY + 0.12, 20.5, 0.72,
     "One LM1B sample, read out after every block with the model's own head", 34, "purple",
     bold=True)
image("fig_hero", M + 0.25, HY + 0.9, 20.4, 6.55, "figures/hero_tokens.png",
      "HERO: token readouts across depth")

TX = 21.9
TW = W - M - TX  # 13.5
rect("tldr_box", TX, HY, TW, HH, fill="plum")
text("tldr_hook1", TX + 0.45, HY + 0.35, TW - 0.8, 0.75, "One network evaluation. Twelve blocks.",
     36, "light", HEAD, bold=True)
text("tldr_hook2", TX + 0.45, HY + 1.1, TW - 0.8, 2.05,
     "Does a one-step LM still {c:gold|refine} across depth?", 54, "white", HEAD, bold=True,
     spacing=95)
rect("tldr_pill", TX + 0.55, HY + 3.42, 2.3, 0.78, fill="plum2", shape="ROUND_RECTANGLE")
text("tldr_pill_text", TX + 0.55, HY + 3.42, 2.3, 0.78, "TL;DR", 30, "white", HEAD, bold=True,
     align="CENTER", valign="MIDDLE")
text("tldr_text", TX + 3.1, HY + 3.28, TW - 3.4, 2.75,
     "Yes. Predictions move toward the model's {c:gold|own} output, tokens "
     "{c:gold|commit in cohorts}, and scores keep changing late. Both are {c:gold|usable}.",
     34, "white", BODY, bold=True, spacing=105)
text("tldr_setup", TX + 0.45, HY + 6.15, TW - 0.8, 1.3,
     "FMLM-B: 12 blocks, one step, on LM1B and OpenWebText (OWT), compared with its FLM teacher "
     "(128 Euler steps) from the same Gaussian input.", 24, "light")

# Section helper ------------------------------------------------------------------------------
SEC_H = 1.15


def section(n, title, x, y, w, h_frame):
    rect(f"sec{n}_bar", x, y, w, SEC_H, fill="plum")
    text(f"sec{n}_title", x, y, w, SEC_H, f"{{c:gold|{n}}}   {title}", 50, "white", HEAD,
         bold=True, align="CENTER", valign="MIDDLE")
    rect(f"sec{n}_frame", x, y + SEC_H, w, h_frame, outline="frame", pt=2)


def card(id, x, y, w, h, fill="card"):
    rect(id, x, y, w, h, fill=fill)


# Section 1: analysis (full width) -------------------------------------------------------------
S1Y = 13.15
S1F = 14.0
section(1, "Inside one pass: depthwise refinement", M, S1Y, CW, S1F)
top = S1Y + SEC_H + 0.3  # 14.6
CWD, GAP = 11.13, 0.4
xs = [0.9 + i * (CWD + GAP) for i in range(3)]
CH = 9.6
cards = [
    ("prog", "Progress comes late in depth", "figures/progress.png",
     "Halfway through FMLM, the remaining distance to its own output is {b|0.77} (LM1B) and "
     "{b|0.67} (OWT). Halfway through the FLM solver it is {b|0.24}."),
    ("soft", "Readouts sharpen, then soften", "figures/entropy.png",
     "Full-query entropy is lowest at {b|depth 9}; short queries soften more.\n"
     "{bc:dgold|Caveat:} holds under per-token logit-scale matching on LM1B; on OWT the minimum "
     "moves to depth 11, so the OWT peak depends on readout scale."),
    ("commit", "Tokens commit in cohorts", "figures/commitment.png",
     "The largest cohort settles at {b|depth 7} on LM1B and {b|depth 5} on OWT: "
     "checkpoint-specific, and before the confidence peak."),
]
for (cid, kick, src, body), x in zip(cards, xs, strict=True):
    card(f"c1_{cid}_card", x, top, CWD, CH)
    text(f"c1_{cid}_kicker", x + 0.15, top + 0.12, CWD - 0.3, 0.75, kick, 38, "purple", bold=True)
    image(f"fig_{cid}", x + 0.2, top + 0.92, CWD - 0.4, 5.95, src, kick)
    text(f"c1_{cid}_body", x + 0.15, top + 6.95, CWD - 0.3, CH - 7.0, body, 30, "navy",
         spacing=100, space_after=6)

r2 = top + CH + 0.3  # 24.35
R2H = S1Y + SEC_H + S1F - 0.3 - r2  # to frame bottom - pad
DW = 20.0
card("c1_clock_card", 0.9, r2, DW, R2H)
text("c1_clock_kicker", 1.05, r2 + 0.12, 9.4, 0.75, "Depth is not a solver clock", 38, "purple",
     bold=True)
text("c1_clock_body", 1.05, r2 + 0.92, 9.6, R2H - 1.0,
     "A per-query readout recovers {b|+28 pp} of the teacher's transient words on FLM's own "
     "trajectory, but {b|≈ 0} from FMLM depth. The small depth–time alignment (≈ 0.2 pp) "
     "shrinks to ≈ 0.01 pp under a lexical control.",
     28, "navy")
image("fig_clock", 10.85, r2 + 0.2, DW - 10.15, R2H - 0.4, "figures/solver_clock.png",
      "Query-specific readout gain")
TKX = 0.9 + DW + 0.4
card("c1_take_box", TKX, r2, 35.1 - TKX, R2H, fill="palegold")
rect("c1_take_outline", TKX, r2, 35.1 - TKX, R2H, outline="goldline", pt=3)
text("c1_take_label", TKX + 0.3, r2 + 0.25, 35.1 - TKX - 0.6, 0.7, "TAKEAWAY", 30, "dgold", HEAD,
     bold=True)
text("c1_take_text", TKX + 0.3, r2 + 1.0, 35.1 - TKX - 0.6, R2H - 1.2,
     "Depth tracks progress toward FMLM's {c:purple|own} endpoint, not the teacher's solver "
     "time: lexical controls explain most of the apparent match.",
     36, "navy", bold=True, spacing=105)

# Sections 2 and 3 ------------------------------------------------------------------------------
S2Y = S1Y + SEC_H + S1F + 0.4  # 28.7
S2F = 14.55
LX, RX, SW = M, 18.3, 17.1
section(2, "Use 1: late-reference guidance", LX, S2Y, SW, S2F)
section(3, "Use 2: commitment-guided sharing", RX, S2Y, SW, S2F)
iy = S2Y + SEC_H + 0.25  # 30.1
IW = SW - 0.6  # 16.5
L0, R0 = LX + 0.3, RX + 0.3

# --- Section 2
text("s2_kicker", L0 - 0.1, iy, IW + 0.2, 0.75, "Amplify what the last blocks change", 38,
     "purple", bold=True)
card("s2_eq_card", L0, iy + 0.85, IW, 1.65)
# Display equation: LaTeX-rendered (tools/render_equation.py, natural 194.19 x 24.43 pt at 10 pt).
EQ_H = 1.08
EQ_W = round(EQ_H * 194.19 / 24.43, 3)
image("s2_eq", L0 + (IW - EQ_W) / 2, iy + 0.9, EQ_W, EQ_H, "figures/eq_guide.png",
      "guidance equation (LaTeX)")
text("s2_eq_note", L0, iy + 1.96, IW, 0.52,
     "{m|C}{msub|i}: top-32 final candidates · {m|d} = 9, {m|α} = 0.2 fixed in advance · "
     "still one evaluation", 24, "slate", align="CENTER")
image("fig_guide", L0, iy + 2.65, IW, 5.3, "figures/guidance_sweep.png",
      "GenPPL ratio vs reference depth")
ty = iy + 8.1  # 38.2
Lrow = [
    ["", "", "{b|LM1B}", "", "", "{b|OWT}", "", ""],
    ["Sampler", "NFE", "GenPPL↓", "MMD²↓", "ms↓", "GenPPL↓", "MMD²↓", "ms↓"],
    ["{bc:release|●} Native FMLM", "1", "205.3", ".076", "9.3", "163.2", ".182", "10.5"],
    ["{bc:guided|●} {b|+ guidance}", "{b|1}", "{b|188.9}", "{b|.055}", "{b|10.0}", "{b|154.9}",
     "{b|.142}", "{b|11.8}"],
    ["{bc:two_step|●} 2 steps", "2", "188.4", ".056", "19.6", "136.8", ".139", "21.4"],
    ["{bc:four_step|●} 4 steps", "4", "179.9", ".042", "39.2", "119.3", ".114", "42.1"],
]
table("s2_table", L0, ty, IW, 3.6, Lrow, [4.5, 1.1, 2.05, 1.8, 1.65, 2.05, 1.8, 1.55],
      [0.58, 0.62, 0.6, 0.6, 0.6, 0.6], 26,
      ["START", "CENTER"] + ["CENTER"] * 6,
      fills={"0:2-4": "bandLM", "0:5-7": "bandOWT", "3:*": "hiGuided"},
      merges=[[0, 2, 1, 3], [0, 5, 1, 3]], header_rows=2, rules=[2])
sy = ty + 3.75  # 41.95
stats = [("−8.0%", "GenPPL on LM1B", "guided"), ("−5.1%", "GenPPL on OWT", "guided"),
         ("½", "latency of 2 steps at\ncomparable LM1B quality", "guided")]
STW = 3.55
for k, (num, lab, _) in enumerate(stats):
    sx = L0 + k * (STW + 0.15)
    text(f"s2_stat{k}_num", sx, sy - 0.1, STW, 1.25, num, 60, "dgold", HEAD, bold=True)
    text(f"s2_stat{k}_lab", sx, sy + 1.1, STW, 1.2, lab, 24, "navy", spacing=95)
cvx = L0 + 3 * (STW + 0.15)
text("s2_caveat", cvx, sy + 0.05, L0 + IW - cvx, 2.35,
     "MMD² drops too. {bc:dgold|Caveat:} on OWT, GenPPL stays above 2 steps; the confidence "
     "peak does not pick the best depth in general.",
     24, "slate", spacing=100)

# --- Section 3
text("s3_kicker", R0 - 0.1, iy, IW + 0.2, 0.75, "Keep the commitment block private", 38, "purple",
     bold=True)
image("fig_layouts", R0, iy + 0.85, IW, 2.75, "figures/sharing_layouts.png",
      "Equal-storage layouts (diagram)")
t3y = iy + 3.75  # 33.85
Rrow = [
    ["Layout", "Agree↑", "KL↓", "MMD²↓", "Dist-2↑", "GenPPL"],
    ["{ic:release|Release (139.3M)}", "{i|100}", "{i|0}", "{i|.075}", "{i|.259}", "{i|208.7}"],
    ["Contiguous split", "65.7", "1.19", ".137", ".148", "191.8"],
    ["{bc:alternating|●} Alternating", "68.6", "1.04", ".131", ".162", "199.0"],
    ["{bc:private|●} {b|Private block 6}", "{b|75.0}", "{b|0.65}", "{b|.117}", "{b|.205}", "231.0"],
]
table("s3_table", R0, t3y, IW, 3.0, Rrow, [5.6, 2.1, 1.75, 2.15, 2.3, 2.6], [0.6] * 5, 26,
      ["START"] + ["CENTER"] * 5, fills={"0:*": "bandFid", "4:*": "hiPrivate"}, rules=[1, 2])
text("s3_table_note", R0, t3y + 3.05, IW, 0.95,
     "LM1B, two stored blocks each (62.7M, −55%). Agree / KL: same-noise fidelity to the release. "
     "GenPPL has no arrow: it is lowest for the most repetitive layouts.", 22, "caption")
wy = t3y + 4.05  # 37.9
image("fig_width", R0, wy, 9.3, 4.55, "figures/width_allocation.png",
      "Width allocation: gain per widened block")
text("s3_width_kicker", R0 + 9.4, wy, IW - 9.4, 0.65, "A second recipe agrees", 30,
     "purple", bold=True)
text("s3_width_body", R0 + 9.4, wy + 0.7, IW - 9.4, 3.85,
     "Widen one of 12 MLPs at equal cost: the block nominated by commitment ranks "
     "{b|1st in both corpora}, before any fitting.", 28, "navy")
cvy = wy + 4.7
rect("s3_caveat_box", R0, cvy, IW, S2Y + SEC_H + S2F - 0.3 - cvy, fill="card")
text("s3_caveat", R0 + 0.1, cvy + 0.08, IW - 0.2, S2Y + SEC_H + S2F - 0.4 - cvy - 0.08,
     "{b|Guidance after sharing:} GenPPL ratio {b|.863} (private) vs {b|1.000} (alternating). "
     "{bc:dgold|Caveat:} this link rests on GenPPL alone; MMD² falls at every reference depth.",
     26, "slate")

# Footer ---------------------------------------------------------------------------------------
FY = S2Y + SEC_H + S2F + 0.4  # 44.8
FH = H - M - FY  # 2.6
FW1 = 22.9
rect("foot_take_box", M, FY, FW1, FH, fill="plum")
rect("foot_take_pill", M + 0.35, FY + 0.3, 3.4, 0.75, fill="plum2", shape="ROUND_RECTANGLE")
text("foot_take_pill_text", M + 0.35, FY + 0.3, 3.4, 0.75, "Takeaways", 28, "white", HEAD,
     bold=True, align="CENTER", valign="MIDDLE")
take = [
    "{c:gold|One step ≠ no refinement.} Ordered progress, cohort commitment, late changes.",
    "{c:gold|Late score changes} are a free guidance signal inside one pass.",
    "{c:gold|The commitment transition} says which block to keep when sharing.",
]
TKW = (FW1 - 4.2 - 0.3) / 3
for k, s in enumerate(take):
    text(f"foot_take{k}", M + 4.0 + k * TKW, FY + 0.2, TKW - 0.15, FH - 0.35, s, 26, "white",
         bold=True, spacing=100, valign="MIDDLE")
LX2 = M + FW1 + 0.4
rect("foot_lim_box", LX2, FY, W - M - LX2, FH, fill="card")
text("foot_lim", LX2 + 0.15, FY + 0.1, W - M - LX2 - 0.3, FH - 0.2,
     "{bc:purple|Limitations.} Two checkpoints of one family (FMLM-B); automatic metrics only; "
     "OWT confidence peak is scale-dependent.\n"
     "{c:caption|Builds on FLM/FMLM (Lee et al., 2026), Depth as Time (Asiimwe et al., 2026), "
     "logit lens (nostalgebraist, 2020).}", 24, "navy", space_after=6)

layout = {
    "page": {"width_in": W, "height_in": H, "orientation": "portrait"},
    "fonts": {"head": HEAD, "body": BODY},
    "palette": PAL,
    "notes": [
        "Units: inches; origin top-left. 1 in = 72 pt = 914400 EMU.",
        "Text markup: {b|..} {i|..} {sub|..} {sup|..} {c:KEY|..} {bc:KEY|..} {ic:KEY|..}.",
        "Image elements are placeholders in Slides unless an image URL route is available; "
        "the PNG in 'src' is exported at exactly the element's aspect ratio (300 dpi).",
        "Table fills: 'r:c' or 'r:c0-c1' or 'r:*' -> palette key. merges: [row, col, rowSpan, colSpan]. "
        "rules: rows that get a thin rule on their top edge.",
    ],
    "elements": EL,
}
(HERE / "LAYOUT.json").write_text(json.dumps(layout, indent=1, ensure_ascii=False))
print(f"{len(EL)} elements -> {HERE / 'LAYOUT.json'}")
