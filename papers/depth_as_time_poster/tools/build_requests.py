"""LAYOUT.json -> Google Slides batchUpdate requests (written to slides_requests/batch_NN.json).

Usage: python3 tools/build_requests.py URLS.tsv [PAGE_ID]
URLS.tsv maps figure paths (as in LAYOUT.json "src") to public direct image URLs (tab separated).
Each batch is self-contained (it only references objects it creates). Object IDs are "e_" + element id.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = json.loads((ROOT / "LAYOUT.json").read_text())
PAL = L["palette"]
URLS = dict(line.split("\t") for line in Path(sys.argv[1]).read_text().strip().splitlines())
PAGE = sys.argv[2] if len(sys.argv) > 2 else "p"
TOK = re.compile(r"\{(b|i|sub|sup|m|msub|c:[#\w]+|bc:[#\w]+|ic:[#\w]+)\|([^{}]*)\}")


def pt(inch):
    return round(inch * 72, 2)


def rgb(c):
    h = PAL.get(c, c).lstrip("#")
    return {"red": round(int(h[0:2], 16) / 255, 3), "green": round(int(h[2:4], 16) / 255, 3),
            "blue": round(int(h[4:6], 16) / 255, 3)}


def solid(c):
    return {"solidFill": {"color": {"rgbColor": rgb(c)}}}


def props(e):
    return {"pageObjectId": PAGE,
            "size": {"width": {"magnitude": pt(e["w"]), "unit": "PT"},
                     "height": {"magnitude": pt(e["h"]), "unit": "PT"}},
            "transform": {"scaleX": 1, "scaleY": 1, "translateX": pt(e["x"]),
                          "translateY": pt(e["y"]), "unit": "PT"}}


def oid(e):
    return "e_" + e["id"]


def plain_and_runs(s):
    """Markup -> (plain text, [(start, end, overrides)]) with UTF-16 indices (all text is BMP)."""
    out, runs, pos = "", [], 0
    for m in TOK.finditer(s):
        out += s[pos:m.start()]
        start = len(out)
        out += m.group(2)
        tag = m.group(1)
        st = {}
        if tag == "b":
            st["bold"] = True
        elif tag == "i":
            st["italic"] = True
        elif tag == "sub":
            st["baselineOffset"] = "SUBSCRIPT"
        elif tag == "sup":
            st["baselineOffset"] = "SUPERSCRIPT"
        elif tag in ("m", "msub"):
            st["fontFamily"] = "Times New Roman"
            st["italic"] = True
            if tag == "msub":
                st["baselineOffset"] = "SUBSCRIPT"
        else:
            kind, c = tag.split(":")
            st["foregroundColor"] = {"opaqueColor": {"rgbColor": rgb(c)}}
            if kind == "bc":
                st["bold"] = True
            if kind == "ic":
                st["italic"] = True
        runs.append((start, len(out), st))
        pos = m.end()
    out += s[pos:]
    return out, runs


def text_requests(obj, s, font, size, color, bold, align, spacing, space_after, cell=None):
    plain, runs = plain_and_runs(s)
    if not plain:
        return []
    if len(runs) == 1 and runs[0][:2] == (0, len(plain)):
        # One run covers the whole text: fold it into the base style.
        st = runs[0][2]
        runs = []
        bold = st.get("bold", bold)
        if "foregroundColor" in st:
            color = None
            fg = st["foregroundColor"]
        if "italic" in st or "baselineOffset" in st or "fontFamily" in st:
            runs = [(0, len(plain), {k: v for k, v in st.items()
                                     if k in ("italic", "baselineOffset", "fontFamily")})]
    loc = {"cellLocation": cell} if cell else {}
    reqs = [{"insertText": {"objectId": obj, **loc, "text": plain, "insertionIndex": 0}}]
    reqs.append({"updateTextStyle": {
        "objectId": obj, **loc, "textRange": {"type": "ALL"},
        "style": {"fontFamily": font, "fontSize": {"magnitude": size, "unit": "PT"},
                  "foregroundColor": fg if color is None else
                  {"opaqueColor": {"rgbColor": rgb(color)}}, "bold": bold},
        "fields": "fontFamily,fontSize,foregroundColor,bold"}})
    pstyle = {}
    if align != "START":
        pstyle["alignment"] = align
    if spacing != 100:
        pstyle["lineSpacing"] = spacing
    if space_after:
        pstyle["spaceBelow"] = {"magnitude": space_after, "unit": "PT"}
    if pstyle:
        reqs.append({"updateParagraphStyle": {
            "objectId": obj, **loc, "textRange": {"type": "ALL"}, "style": pstyle,
            "fields": ",".join(pstyle)}})
    for a, b, st in runs:
        if a == b:
            continue
        reqs.append({"updateTextStyle": {
            "objectId": obj, **loc,
            "textRange": {"type": "FIXED_RANGE", "startIndex": a, "endIndex": b},
            "style": st, "fields": ",".join(st)}})
    return reqs


def shape_fill_outline(obj, fill, outline, weight, dash=None, valign=None):
    sp, fields = {}, []
    if fill:
        sp["shapeBackgroundFill"] = solid(fill)
    else:
        sp["shapeBackgroundFill"] = {"propertyState": "NOT_RENDERED"}
    fields.append("shapeBackgroundFill")
    if outline and weight:
        sp["outline"] = {"outlineFill": solid(outline), "weight": {"magnitude": weight, "unit": "PT"},
                         "dashStyle": dash or "SOLID"}
    else:
        sp["outline"] = {"propertyState": "NOT_RENDERED"}
    fields.append("outline")
    if valign:
        sp["contentAlignment"] = valign
        fields.append("contentAlignment")
    return {"updateShapeProperties": {"objectId": obj, "shapeProperties": sp,
                                      "fields": ",".join(fields)}}


def element_requests(e):
    t, obj = e["type"], oid(e)
    if t == "rect":
        return [{"createShape": {"objectId": obj, "shapeType": e["shape"],
                                 "elementProperties": props(e)}},
                shape_fill_outline(obj, e["fill"], e["outline"], e["outline_pt"], e.get("dash"))]
    if t == "image":
        return [{"createImage": {"objectId": obj, "url": URLS[e["src"]],
                                 "elementProperties": props(e)}}]
    if t == "text":
        reqs = [{"createShape": {"objectId": obj, "shapeType": "TEXT_BOX",
                                 "elementProperties": props(e)}}]
        if e.get("fill") or e.get("outline") or e["valign"] != "TOP":
            reqs.append(shape_fill_outline(obj, e.get("fill"), e.get("outline"), e["outline_pt"],
                                           valign=e["valign"]))
        reqs += text_requests(obj, e["text"], e["font"], e["size"], e["color"], e["bold"],
                              e["align"], e["line_spacing"], e["space_after"])
        return reqs
    if t == "table":
        nr, nc = len(e["rows"]), len(e["col_w"])
        reqs = [{"createTable": {"objectId": obj, "elementProperties": props(e), "rows": nr,
                                 "columns": nc}}]
        for c, w in enumerate(e["col_w"]):
            reqs.append({"updateTableColumnProperties": {
                "objectId": obj, "columnIndices": [c],
                "tableColumnProperties": {"columnWidth": {"magnitude": pt(w), "unit": "PT"}},
                "fields": "columnWidth"}})
        heights = {}
        for r, h in enumerate(e["row_h"]):
            heights.setdefault(pt(h), []).append(r)
        for h, rows in heights.items():
            reqs.append({"updateTableRowProperties": {
                "objectId": obj, "rowIndices": rows,
                "tableRowProperties": {"minRowHeight": {"magnitude": h, "unit": "PT"}},
                "fields": "minRowHeight"}})
        reqs.append({"updateTableCellProperties": {
            "objectId": obj,
            "tableRange": {"location": {"rowIndex": 0, "columnIndex": 0}, "rowSpan": nr,
                           "columnSpan": nc},
            "tableCellProperties": {"tableCellBackgroundFill": {"propertyState": "NOT_RENDERED"},
                                    "contentAlignment": "MIDDLE"},
            "fields": "tableCellBackgroundFill,contentAlignment"}})
        for key, color in e["fills"].items():
            r, cc = key.split(":")
            r = int(r)
            if cc == "*":
                c0, c1 = 0, nc - 1
            elif "-" in cc:
                c0, c1 = map(int, cc.split("-"))
            else:
                c0 = c1 = int(cc)
            reqs.append({"updateTableCellProperties": {
                "objectId": obj,
                "tableRange": {"location": {"rowIndex": r, "columnIndex": c0}, "rowSpan": 1,
                               "columnSpan": c1 - c0 + 1},
                "tableCellProperties": {"tableCellBackgroundFill": solid(color)},
                "fields": "tableCellBackgroundFill"}})
        full = {"location": {"rowIndex": 0, "columnIndex": 0}, "rowSpan": nr, "columnSpan": nc}
        reqs.append({"updateTableBorderProperties": {
            "objectId": obj, "tableRange": full, "borderPosition": "ALL",
            "tableBorderProperties": {"tableBorderFill": {"solidFill": {
                "color": {"rgbColor": rgb("#FFFFFF")}, "alpha": 0}},
                "weight": {"magnitude": 1, "unit": "PT"}},
            "fields": "tableBorderFill,weight"}})

        def rule(r, pos, w):
            return {"updateTableBorderProperties": {
                "objectId": obj,
                "tableRange": {"location": {"rowIndex": r, "columnIndex": 0}, "rowSpan": 1,
                               "columnSpan": nc},
                "borderPosition": pos,
                "tableBorderProperties": {"tableBorderFill": solid("navy"),
                                          "weight": {"magnitude": w, "unit": "PT"},
                                          "dashStyle": "SOLID"},
                "fields": "tableBorderFill,weight,dashStyle"}}
        reqs.append(rule(0, "TOP", 3))
        reqs.append(rule(nr - 1, "BOTTOM", 3))
        for r in e["rules"]:
            reqs.append(rule(r, "TOP", 1.5))
        covered = set()
        for r0, c0, rs, cs in e["merges"]:
            reqs.append({"mergeTableCells": {"objectId": obj, "tableRange": {
                "location": {"rowIndex": r0, "columnIndex": c0}, "rowSpan": rs,
                "columnSpan": cs}}})
            covered |= {(r, c) for r in range(r0, r0 + rs) for c in range(c0, c0 + cs)} - {(r0, c0)}
        for r, row in enumerate(e["rows"]):
            for c, s in enumerate(row):
                if (r, c) in covered or not s:
                    continue
                reqs += text_requests(obj, s, e["font"], e["size"], e["color"],
                                      r < e["header_rows"], e["align"][c], 100, 0,
                                      cell={"rowIndex": r, "columnIndex": c})
        return reqs
    raise ValueError(t)


def main():
    """Optional 3rd arg: element id after which to start (elements up to it already exist)."""
    out = ROOT / "slides_requests"
    out.mkdir(exist_ok=True)
    after = sys.argv[3] if len(sys.argv) > 3 else None
    elements = L["elements"]
    if after:
        idx = [e["id"] for e in elements].index(after)
        elements = elements[idx + 1:]
        prefix = "rest"
        cur = []
    else:
        prefix = "batch"
        cur = [{"deleteObject": {"objectId": "i0"}}, {"deleteObject": {"objectId": "i1"}}]
    for old in out.glob(f"{prefix}_*.json"):
        old.unlink()
    batches = []
    limit = 26000  # characters of compact JSON per batch
    for e in elements:
        reqs = element_requests(e)
        size = len(json.dumps(reqs, separators=(",", ":"), ensure_ascii=False))
        if cur and len(json.dumps(cur, separators=(",", ":"), ensure_ascii=False)) + size > limit:
            batches.append(cur)
            cur = []
        cur += reqs
    batches.append(cur)
    for k, b in enumerate(batches, 1):
        (out / f"{prefix}_{k:02d}.json").write_text(
            json.dumps(b, separators=(",", ":"), ensure_ascii=False))
        print(f"{prefix}_{k:02d}.json: {len(b)} requests, "
              f"{len(json.dumps(b, separators=(',', ':'), ensure_ascii=False))} chars")


if __name__ == "__main__":
    main()
