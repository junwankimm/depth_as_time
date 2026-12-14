"""Reopen the same verb at depth 9 and change only the subject between worlds."""

import argparse
import json

import numpy as np
import torch

from depth_as_time.ambiguous_verb_edit import centroids, suffix
from depth_as_time.pronoun_edit import (
    OUT,
    PAIRS,
    PRONOUNS,
    SHAM,
    hidden_states,
    load_model,
    read,
    task_condition,
    vocab,
)
from depth_as_time.revise_marked_word import ADVERBS, lexical, select_pair
from depth_as_time.summarize_pronoun_edit import estimate


def evaluate(ds, model, c, ids, single=False):
    seed = 62131 if single else 62127
    with np.load(OUT / f"{ds}_centroids.npz") as f:
        sub = torch.from_numpy(f["means"])
    means = []
    for name in ["verb_centroids", "verb_centroids_d9"]:
        with np.load(OUT / f"{ds}_{name}.npz") as f:
            means.append(
                {
                    w: torch.from_numpy(v)
                    for w, v in zip(f["forms"], f["means"], strict=True)
                }
            )
            if name == "verb_centroids":
                counts = f["counts"]
            else:
                np.testing.assert_array_equal(counts, f["counts"])
    lex, dec = lexical(ds)
    adv = {lex[w] for w in ADVERBS if w in lex}
    mapping = {
        (ids[w], ids[p[int(w in ("they", "we"))]]): (w, p)
        for w in PRONOUNS
        for p in PAIRS
    }
    rng = torch.Generator().manual_seed(seed)
    chooser = np.random.default_rng(seed + 1)
    rows = []
    for seq in range(96 if ds == "LM1B" else 32):
        hs, rot = hidden_states(model, c, rng)
        native = read(model, hs[-1], c)[0].argmax(-1).numpy()
        pair = select_pair(native, mapping, adv, dec, ds, chooser)
        if pair is None:
            continue
        j, k = pair
        source, (sg, pl) = mapping[native[j], native[k]]
        target = "he" if source in ("they", "we") else "they"
        alt = sg if target == "he" else pl
        row = [seq, j, k, ids[source], ids[target], native[k], ids[alt]]
        if single:
            h9 = hs[9].clone()
            modes = ["midpoint_only", "opposite", "same_number", "native_opposite"]
        else:
            h = hs[3].clone()
            h[0, k] = (means[0][sg] + means[0][pl]) / 2
            h9 = suffix(model, c, h, 3, 9, rot)
            modes = ["midpoint_only", "opposite"]
        delta = sub[PRONOUNS.index(target), 9] - sub[PRONOUNS.index(source), 9]
        for mode in modes:
            start = h9.clone()
            if mode != "native_opposite":
                start[0, k] = (means[1][sg] + means[1][pl]) / 2
            if mode == "same_number":
                sham = (
                    sub[PRONOUNS.index(SHAM[source]), 9]
                    - sub[PRONOUNS.index(source), 9]
                )
                start[0, j] += sham * (delta.norm() / sham.norm())
            elif mode != "midpoint_only":
                start[0, j] += delta
            logits = read(model, suffix(model, c, start, 9, 12, rot), c)[0]
            pred = logits.argmax(-1).numpy()
            row.extend([int(pred[j]), int(pred[k])])
            if single:
                outside = pred != native
                outside[[j, k]] = False
                row.append(int(outside.sum()))
        rows.append(row)
    if single:
        cols = ["seq", "j", "k", "source", "target", "old", "alt"] + [
            f"{mode}_{m}" for mode in modes for m in ("subject", "verb", "outside")
        ]
        raw = np.asarray(rows)
        np.savez_compressed(OUT / f"{ds}_single_62131.npz", rows=raw, columns=cols)
        scores = {key: raw[:, i] for i, key in enumerate(cols)}
        orig = scores["midpoint_only_verb"] == scores["old"]
        cross = orig & (scores["opposite_verb"] == scores["alt"])
        sham = orig & (scores["same_number_verb"] == scores["alt"])
        native = scores["native_opposite_verb"] == scores["alt"]
        strict = (
            cross
            & (scores["opposite_subject"] == scores["target"])
            & (scores["midpoint_only_subject"] == scores["source"])
        )
        out = {
            "two_world": estimate(cross),
            "both_subjects_and_verbs": estimate(strict),
            "both_worlds_isolated": estimate(
                strict
                & (scores["opposite_outside"] == 0)
                & (scores["midpoint_only_outside"] == 0)
            ),
            "native": estimate(native),
            "same_number": estimate(sham),
            "minus_native": estimate(cross.astype(int) - native),
            "minus_sham": estimate(cross.astype(int) - sham),
            "changed_world_outside_median": float(
                np.median(scores["opposite_outside"])
            ),
        }
        (OUT / f"{ds}_single_62131.json").write_text(json.dumps(out, indent=2) + "\n")
    else:
        np.savez_compressed(
            OUT / f"{ds}_reopen_62127.npz",
            rows=np.array(rows),
            columns=[
                "seq",
                "j",
                "k",
                "source",
                "target",
                "old",
                "alt",
                "base_subject",
                "base_verb",
                "edited_subject",
                "edited_verb",
            ],
        )


def summarize(ds):
    cases = json.loads((OUT / f"{ds}_ambiguous_62127_cases.json").read_text())
    with np.load(OUT / f"{ds}_reopen_62127.npz") as f:
        (
            seq,
            j,
            k,
            src,
            dst,
            old,
            alt,
            base_subject,
            base_verb,
            edit_subject,
            edit_verb,
        ) = f["rows"].T
    np.testing.assert_array_equal(
        np.stack([seq, j, k], 1), [[r["seq"], r["j"], r["k"]] for r in cases]
    )
    with np.load(OUT / f"{ds}_ambiguous_62127.npz") as f:
        np.testing.assert_array_equal(
            f["labels"][:, [0, 1, 3, 4]], np.stack([src, dst, old, alt], 1)
        )
        scores = f["scores"]
    base = scores[:, 0, 1] == old
    early = base & (scores[:, 1, 1] == alt)
    late = base & (scores[:, 2, 1] == alt)
    reset = (base_verb == old) & (edit_verb == alt)
    out = {
        "late_reset_two_world_verb": estimate(reset),
        "late_reset_two_world_joint": estimate(
            reset & (base_subject == src) & (edit_subject == dst)
        ),
        "late_reset_own_verb": estimate(base_verb == old),
        "late_reset_opposite_verb": estimate(edit_verb == alt),
        "late_reset_minus_late": estimate(reset.astype(int) - late),
        "early_minus_late_reset": estimate(early.astype(int) - reset),
    }
    (OUT / f"{ds}_reopen_62127.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    p.add_argument("stage", choices=["run", "single", "summarize"])
    a = p.parse_args()
    if a.stage == "summarize":
        summarize(a.ds)
    else:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        with torch.inference_mode():
            model = load_model("FMLM-B-" + a.ds).eval()
            c = task_condition(model)
            ids = vocab(a.ds)
            if a.stage == "run":
                centroids(a.ds, model, c, ids, depth=9)
            evaluate(a.ds, model, c, ids, single=a.stage == "single")
