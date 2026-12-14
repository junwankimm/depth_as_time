"""Follow-ups for the guidance table (review 2, 2026-12-01).

mmd-se:      fixed-reference paired jackknife SE (and normal 95% interval) of
             MMD^2 contrasts between Table 2 arms, from saved GPT-2 Large
             features. Contrasts: every arm vs native, guided vs 2-step, guided
             vs 4-step.
qualitative: paired native vs guided (d=9, alpha=.2) samples on the same noise.
             Fixed selection rule (decided before looking at any text): the
             first 8 inputs of the evaluation seed, plus the 2 inputs with the
             lowest and the 2 with the highest change in per-token GPT-2 Large
             NLL (guided minus native). Display span: the same source-token
             positions for both, the first 48 source positions on LM1B (128-token
             samples) and the first 64 on OWT. Changed positions are marked.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def mmd_se(a):
    from depth_as_time.probe_generation_distribution import squared_distances
    from depth_as_time.probe_real_reference import conditional_contrast_se, independent_mmd

    ref = json.loads((a.reference / "summary.json").read_text())
    with np.load(a.reference / "reference_features.npz") as f:
        real = f["features"]
    gen = dict(np.load(a.features))
    sigma2 = ref["sigma2"]

    def k(x, y):
        return np.exp(-squared_distances(x, y) / (2 * sigma2))

    rr = k(real, real)
    cache = {n: (k(x, x), k(x, real)) for n, x in gen.items()}
    mmd = {n: independent_mmd(aa, rr, ar) for n, (aa, ar) in cache.items()}
    guided = [n for n in gen if n.startswith("d9")] or [n for n in gen if n.startswith("d")]
    pairs = [(n, "native") for n in gen if n != "native"]
    pairs += [(g, s) for g in guided for s in ("step2", "step4") if s in gen]
    out = {"reference": str(a.reference), "sigma2": sigma2, "n_real": len(real),
           "n_generated": len(gen["native"]), "mmd2": mmd, "contrasts": {}}
    for x, y in pairs:
        (aa, ar), (bb, br) = cache[x], cache[y]
        se = conditional_contrast_se(aa, bb, ar.mean(1), br.mean(1))
        d = mmd[x] - mmd[y]
        out["contrasts"][f"{x}_minus_{y}"] = {"delta": d, "se": se, "ci95_normal": [d - 1.96 * se, d + 1.96 * se]}
        print(x, y, round(d, 5), round(se, 5), flush=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")


def latex_escape(s):
    for c, r in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        s = s.replace(c, r)
    # pdflatex-safe: ASCII quotes, replacement char, paragraph breaks as a visible marker.
    s = s.replace("\u2019", "'").replace("\u2018", "`").replace("\u201c", "``").replace("\u201d", "''")
    s = s.replace("\ufffd", "?")
    return re.sub(r"\s*\n\s*", r" $\\vert$ ", s)


def render(tok, ids, other, span, dataset):
    """Decode position by position; return plain text, LaTeX with changed spans bold."""
    special = set(tok.all_special_ids)
    words, latex, prev_changed = [], [], False
    pieces = []
    for i in range(span):
        if int(ids[i]) in special:
            continue
        pieces.append((int(ids[i]), bool(ids[i] != other[i])))
    # Group consecutive tokens with the same changed flag, decode each group.
    groups = []
    for t, c in pieces:
        if groups and groups[-1][1] == c:
            groups[-1][0].append(t)
        else:
            groups.append(([t], c))
    plain, tex = "", ""
    for toks, changed in groups:
        text = tok.decode(toks, clean_up_tokenization_spaces=False)
        if dataset == "LM1B" and plain and not text.startswith(("##", " ")):
            text = " " + text
        plain += f"[{text.strip()}]" if changed else text
        lead = text[: len(text) - len(text.lstrip())]
        body = latex_escape(text.strip())
        tex += lead + (r"\textbf{" + body + "}" if changed else body)
    return plain.strip(), tex.strip()


def qualitative(a):
    from transformers import AutoTokenizer

    out = {}
    for ds, tokens, quality, span, src in (
        ("LM1B", a.lm1b_tokens, a.lm1b_quality, 48, "google-bert/bert-base-uncased"),
        ("OWT", a.owt_tokens, a.owt_quality, 64, "openai-community/gpt2"),
    ):
        tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
        with np.load(tokens) as f:
            nat, gui = f["native"], f["d9_raw"]
        m = json.loads(Path(quality).read_text())["models"]

        def per_token(name):
            p = m[name]["ppl"]
            return np.asarray(p["per_sequence_nll"]) / np.maximum(np.asarray(p["per_sequence_count"]), 1)

        change = per_token("d9_raw") - per_token("native")
        order = np.argsort(change)
        chosen = list(range(8))
        for i in list(order[:2]) + list(order[-2:]):
            if int(i) not in chosen:
                chosen.append(int(i))
        rows, tex = [], []
        for i in chosen:
            pn, tn = render(tok, nat[i], gui[i], span, ds)
            pg, tg = render(tok, gui[i], nat[i], span, ds)
            tag = "first-8" if i < 8 else ("lowest-NLL-change" if i in order[:2] else "highest-NLL-change")
            rows.append({"index": i, "selection": tag, "nll_change_per_token": float(change[i]),
                         "changed_fraction_full": float((nat[i] != gui[i]).mean()),
                         "changed_fraction_span": float((nat[i][:span] != gui[i][:span]).mean()),
                         "native": pn, "guided": pg})
            tex.append(f"% {ds} input {i} ({tag}, per-token NLL change {change[i]:+.3f})\n"
                       f"\\textit{{Native:}} {tn}\\\\\n\\textit{{Guided:}} {tg}\\\\[4pt]\n")
        out[ds] = {"tokens": str(tokens), "quality": str(quality), "span_source_tokens": span, "samples": rows}
        (a.out / f"{ds}_samples.tex").write_text("".join(tex))
    out["rule"] = __doc__.split("qualitative:")[1].strip()
    (a.out / "samples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("wrote", a.out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("mmd-se", "qualitative"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lm1b-tokens", type=Path)
    p.add_argument("--lm1b-quality", type=Path)
    p.add_argument("--owt-tokens", type=Path)
    p.add_argument("--owt-quality", type=Path)
    a = p.parse_args()
    if a.mode == "mmd-se":
        mmd_se(a)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        qualitative(a)


if __name__ == "__main__":
    main()
