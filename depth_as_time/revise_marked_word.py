"""Counterfactual inflection ranking when an editor requests replacement of one word."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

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
from depth_as_time.summarize_pronoun_edit import estimate

ADVERBS = [
    "also",
    "already",
    "always",
    "apparently",
    "certainly",
    "clearly",
    "definitely",
    "even",
    "finally",
    "generally",
    "just",
    "likely",
    "never",
    "now",
    "often",
    "only",
    "probably",
    "rarely",
    "really",
    "recently",
    "simply",
    "sometimes",
    "still",
    "usually",
]
NAMES = ("original", "early", "late", "early_sham", "late_sham")
COLUMNS = (
    "replacement",
    "unconstrained",
    "rank",
    "requested_subject",
    "odds",
    "prediction",
    "replacement_id",
)
HUB = Path("/ddn/scratch/nyu/awg4562/.cache/huggingface/hub")


def lexical(ds):
    if ds == "LM1B":
        path = next(
            (HUB / "models--google-bert--bert-base-uncased/snapshots").glob(
                "*/vocab.txt"
            )
        )
        words = path.read_text().splitlines()
        return {w: i for i, w in enumerate(words)}, dict(enumerate(words))
    path = next((HUB / "models--openai-community--gpt2/snapshots").glob("*/vocab.json"))
    words = json.loads(path.read_text())
    return {w[1:]: i for w, i in words.items() if w.startswith("Ġ")}, {
        i: w for w, i in words.items()
    }


def score(pred, anchor_id, orig, answer):
    v = pred[1]
    rank = int((v > v[answer]).sum()) + 1
    top = int(v.argmax())
    odds = float(v[answer] - v[orig])
    reduced = v.clone()
    reduced[orig] = -torch.inf
    proposal = int(reduced.argmax())
    return [
        int(proposal == answer),
        int(top == answer),
        rank,
        int(pred[0].argmax() == anchor_id),
        odds,
        top,
        proposal,
    ]


def select_pair(original, mapping, adv, dec, ds, chooser):
    pairs = [[], []]
    for gap in [1, 2]:
        for j, (a, b) in enumerate(zip(original, original[gap:])):
            k = j + gap
            if (a, b) not in mapping or (gap == 2 and original[j + 1] not in adv):
                continue
            nxt = dec.get(int(original[k + 1]), "") if k + 1 < len(original) else ""
            if (
                nxt.startswith("##")
                if ds == "LM1B"
                else bool(nxt and nxt[0].isascii() and nxt[0].isalpha())
            ):
                continue
            pairs[gap - 1].append((j, k))
    options = pairs[1] or pairs[0]
    return options[chooser.integers(len(options))] if options else None


def measure(ds, seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model("FMLM-B-" + ds).eval()
    c = task_condition(model)
    ids = vocab(ds)
    lex, dec = lexical(ds)
    adv = {lex[w] for w in ADVERBS if w in lex}
    mapping = {
        (ids[w], ids[pair[side]]): (w, pair[side], pair[1 - side])
        for w in PRONOUNS
        for side in [int(w in ("they", "we"))]
        for pair in PAIRS
    }
    with np.load(OUT / f"{ds}_centroids.npz") as f:
        mu = torch.from_numpy(f["means"])
    rng = torch.Generator().manual_seed(seed)
    chooser = np.random.default_rng(seed + 1)
    n = 192 if ds == "LM1B" else 64
    rows = []
    record = []
    for seq in range(n):
        hs, rot = hidden_states(model, c, rng)
        lp = read(model, hs[-1], c)[0]
        original = lp.argmax(-1).numpy()
        pair = select_pair(original, mapping, adv, dec, ds, chooser)
        if pair is None:
            del lp
            continue
        j, k = pair
        w, old, alt = mapping[original[j], original[k]]
        target = "he" if w in ("they", "we") else "they"
        modes = {}
        example = {}

        modes["original"] = score(lp[[j, k]], ids[target], ids[old], ids[alt])
        del lp
        for name, d in (("early", 3), ("late", 9)):
            cross = mu[PRONOUNS.index(target), d] - mu[PRONOUNS.index(w), d]
            sham = mu[PRONOUNS.index(SHAM[w]), d] - mu[PRONOUNS.index(w), d]
            for key, vec, dst in [
                (name, cross, target),
                (name + "_sham", sham * (cross.norm() / sham.norm()), SHAM[w]),
            ]:
                h = hs[d].clone()
                h[0, j] += vec
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    for block in model.blocks[d:]:
                        h = block(h, rot, c=c, use_jvp_attn=True)
                # Use the same output-head matrix shape and BF16 kernel as the unchanged baseline.
                logits = read(model, h, c)[0]
                modes[key] = score(logits[[j, k]], ids[dst], ids[old], ids[alt])
                del logits
        for name in NAMES:
            example[name] = dec.get(modes[name][-1], "<special>")
        rows.append([modes[name] for name in NAMES])
        record.append(
            {
                "seq": seq,
                "subject_index": j,
                "verb_index": k,
                "subject": w,
                "verb": old,
                "requested": target,
                "wanted": alt,
                "original_tokens": [
                    dec.get(int(t), "<special>")
                    for t in original[max(0, j - 3) : k + 4]
                ],
                "proposals": example,
            }
        )
        if (seq + 1) % 24 == 0:
            print(ds, seed, seq + 1, "/", n, flush=True)
    x = np.asarray(rows)
    np.savez_compressed(
        OUT / f"{ds}_revision_{seed}.npz", scores=x, actions=NAMES, metrics=COLUMNS
    )
    (OUT / f"{ds}_revision_{seed}_cases.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    )
    grouped = {}
    for group, mask in {
        "all": np.ones(len(x), bool),
        "adjacent": np.array(
            [r["verb_index"] - r["subject_index"] == 1 for r in record]
        ),
        "adverb": np.array([r["verb_index"] - r["subject_index"] == 2 for r in record]),
        "singular_to_plural": np.array([r["requested"] == "they" for r in record]),
        "plural_to_singular": np.array([r["requested"] == "he" for r in record]),
    }.items():
        data = x[mask]
        grouped[group] = {
            "n": len(data),
            "scores": {
                v: {m: estimate(data[:, a, k]) for k, m in enumerate(COLUMNS[:4])}
                for a, v in enumerate(NAMES)
            },
            "contrasts": {
                f"{left}_minus_{right}": estimate(
                    data[:, NAMES.index(left), 0] - data[:, NAMES.index(right), 0]
                )
                for left, right in (
                    ("early", "original"),
                    ("late", "original"),
                    ("early", "late"),
                    ("early", "early_sham"),
                    ("late", "late_sham"),
                )
            },
        }
    (OUT / f"{ds}_revision_{seed}.json").write_text(
        json.dumps(grouped, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    p.add_argument("--seed", type=int, default=62119)
    a = p.parse_args()
    with torch.inference_mode():
        measure(a.ds, a.seed)
