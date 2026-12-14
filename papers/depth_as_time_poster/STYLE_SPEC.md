# Style spec (from `reference/csfm_poster_v42_slide5.pptx`)

Reference: 36 x 24 in landscape (`sldSz` 32918400 x 21945600 EMU), one slide, built in Google Slides
(shape names `Google Shape;NN;p4`). Parsed with `tools/parse_pptx.py`; rough raster in
`reference/reference_render.png` (`tools/render_reference.py`). Unzipped copy: `reference/unzipped/`.

## Grid
- Margins 0.56 in left/right; content width 34.9 in.
- Header 0.3–3.7 in: title block left (≈ 24 in wide), logos + conference logo + QR right.
- Navy rule (0.07 in, `#1B2A4A`) under the header at y = 3.83.
- Hero band 4.2–10.1 in: teaser figure (20 in wide) left + dark plum TL;DR box (14.5 in) right.
- Body: **2 columns** (17.4 in and 17.1 in, gap 0.4 in), each = numbered section header bar + outlined frame.
- Purple strip (0.19 in, `#68448B`) across the very top edge.

## Colors
| Role | Hex |
| --- | --- |
| Title line 1, card kickers, top strip | `#68448B` (purple) |
| Subtitle, body text, rules, sub-kickers | `#1B2A4A` (navy) |
| Section header bars, TL;DR box | `#36274E` (plum) |
| TL;DR pill | `#614782` |
| Highlight words on dark, section numbers | `#F2C14D` (gold) |
| Big numbers on light | `#C99412` (dark gold) |
| Highlight box | fill `#FBF3DC`, outline `#D4A52E` 2.2 pt |
| Cards | fill `#F5F7FA`, no outline |
| Section frames | no fill, outline `#D5DBE5` 1.5 pt |
| Secondary text / captions | `#4A5568` / `#5F6B7E` |
| Light text on plum | `#D6DEEB` |
| Method accents | violet `#6A3FC8`, amber `#D49A1C` |

For this poster the data colors stay the **paper palette** (release `#2563EB`, guided `#D6246E`,
2-step `#F28E2B`, 4-step `#9C6644`, FLM `#7A8594`, private `#7C3AED`, alternating `#0D9488`,
short query `#D4A017`); the reference palette is used for the chrome (bars, kickers, boxes).

## Type
- **Montserrat Bold** for title (80 pt purple), subtitle (40 pt navy), section headers (36 pt white,
  number in gold, centered in the bar), TL;DR hook (40 / 58 pt), TL;DR statement (38 pt white + gold),
  big numbers (60 pt dark gold).
- **Arial** for card kickers (26 pt bold purple), sub-kickers (25 pt bold navy), body (22 pt),
  captions (20 pt `#5F6B7E`), table text (16 pt).
- Highlights are done with color (gold on plum, purple/violet on white), not underline/italic.

Scaled for 36 x 48 portrait read at 1–2 m (this poster): title 112 / 62 pt, section headers 50 pt,
kickers 38 pt, body 28–30 pt, tables 26 pt, notes ≥ 22 pt, big numbers 60 pt.

## Boxes and shapes
- Section header bar: plum, square corners (`roundRect` adj 0), 1.06 in tall.
- Cards: `#F5F7FA`, small radius (adj 5000–8000 = 5–8 % of short side); kicker at top-left.
- TL;DR box: plum, radius adj 10182; TL;DR pill radius adj 16667.
- **Slides API cannot set corner radius** (ROUND_RECTANGLE always uses the default 16.7 %), so this
  poster uses square RECTANGLE cards and frames and keeps ROUND_RECTANGLE only for small pills.

## Composition
- ≈ 60–65 % of body area is figures; text is short kickers + 1–2 line explanations.
- Each panel opens with a claim-style kicker ("Learnable source reshapes the coupling").
- Big-number callouts (3.01×, 2.48×) next to the figure that supports them.
- Small verdict labels under figure columns (✓ / ✗ style) instead of long captions.
- Native Slides table for a small results table (header row bold, 3 rows).
- QR code top-right (2.6 in); logos to its left; an extra rounded note box (pale gold) in the header.

## Math (poster adaptation)
- Display equations: rendered with LaTeX (tectonic, newtxmath) by tools/render_equation.py into figures/eq_*.png and placed as images.
- Inline math: markup {m|x} / {msub|x} -> Times New Roman italic (subscript), to match the Times-style display math. Numbers and operators stay in the body font.
- Header: NYU lockup (figures/nyu_logo.png, cropped from the reference deck) right-aligned; no QR, no e-mail, no venue.
