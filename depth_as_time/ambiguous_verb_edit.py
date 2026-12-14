"""Give the dependent the same number-neutral state and change only its subject."""

import argparse
import json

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
from depth_as_time.revise_marked_word import ADVERBS, lexical, select_pair
from depth_as_time.summarize_pronoun_edit import estimate

ARMS = ("neutral", "early", "late", "sham")
READS = ("subject", "verb", "sg_logit", "pl_logit")


def centroids(ds, model, c, ids, depth=3):
    rng = torch.Generator().manual_seed(62123)
    n = 128 if ds == "LM1B" else 40
    aux = [w for pair in PAIRS for w in pair]
    subs = [ids[w] for w in PRONOUNS]
    sums = torch.zeros(len(aux), model.config.model.hidden_size, dtype=torch.float64)
    counts = np.zeros(len(aux), dtype=int)
    for _ in range(n):
        hs, _ = hidden_states(model, c, rng)
        tokens = read(model, hs[-1], c)[0].argmax(-1).numpy()
        for k, w in enumerate(aux):
            keep = (
                np.flatnonzero((tokens[1:] == ids[w]) & ~np.isin(tokens[:-1], subs)) + 1
            )
            if len(keep):
                counts[k] += len(keep)
                sums[k] += hs[depth][0, keep].double().sum(0)
    assert min(counts) > 0
    means = (sums / torch.from_numpy(counts[:, None])).float()
    np.savez_compressed(
        OUT
        / (
            f"{ds}_verb_centroids.npz"
            if depth == 3
            else f"{ds}_verb_centroids_d{depth}.npz"
        ),
        means=means.numpy(),
        forms=aux,
        counts=counts,
        seed=62123,
    )
    print(ds, "verb counts", counts.tolist(), flush=True)


def suffix(model, c, h, start, end, rot):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for block in model.blocks[start:end]:
            h = block(h, rot, c=c, use_jvp_attn=True)
    return h


def run(ds, model, c, ids, seed):
    with np.load(OUT / f"{ds}_centroids.npz") as f:
        sub = torch.from_numpy(f["means"])
    with np.load(OUT / f"{ds}_verb_centroids.npz") as f:
        verbmu = {
            w: torch.from_numpy(v) for w, v in zip(f["forms"], f["means"], strict=True)
        }
    lex, dec = lexical(ds)
    adv = {lex[w] for w in ADVERBS if w in lex}
    mapping = {
        (ids[w], ids[p[int(w in ("they", "we"))]]): (w, p)
        for w in PRONOUNS
        for p in PAIRS
    }
    rng = torch.Generator().manual_seed(seed)
    chooser = np.random.default_rng(seed + 1)
    n = 96 if ds == "LM1B" else 32
    rows = []
    out = []
    labels = []

    for seq in range(n):
        hs, rot = hidden_states(model, c, rng)
        native = read(model, hs[-1], c)[0].argmax(-1).numpy()
        pair = select_pair(native, mapping, adv, dec, ds, chooser)
        if pair is None:
            continue
        j, k = pair
        source, forms = mapping[native[j], native[k]]
        plural = source in ("they", "we")
        target = "he" if plural else "they"
        shm = SHAM[source]
        old, alt = forms[int(plural)], forms[int(not plural)]
        h = hs[3].clone()
        h[0, k] = (verbmu[forms[0]] + verbmu[forms[1]]) * 0.5
        neutral9 = suffix(model, c, h, 3, 9, rot)
        preds = []
        for name in ARMS:
            d = 9 if name in ("neutral", "late") else 3
            cur = neutral9.clone() if d == 9 else h.clone()
            to = shm if name == "sham" else target
            delta = sub[PRONOUNS.index(to), d] - sub[PRONOUNS.index(source), d]
            if name == "sham":
                cross = sub[PRONOUNS.index(target), d] - sub[PRONOUNS.index(source), d]
                delta = delta * (cross.norm() / delta.norm())
            if name != "neutral":
                cur[0, j] += delta
            final = suffix(model, c, cur, d, 12, rot)
            # Same full readout shape for all arms.
            logits = read(model, final, c)[0]
            preds.append(
                [
                    int(logits[j].argmax()),
                    int(logits[k].argmax()),
                    float(logits[k, ids[forms[0]]]),
                    float(logits[k, ids[forms[1]]]),
                ]
            )
            del logits
        out.append(preds)
        labels.append([ids[w] for w in [source, target, shm, old, alt]])
        rows.append(
            {
                "seq": seq,
                "subject": source,
                "target": target,
                "old": old,
                "alt": alt,
                "j": j,
                "k": k,
                "window": [
                    dec.get(int(t), "<special>") for t in native[max(0, j - 3) : k + 4]
                ],
                "outputs": {
                    arm: [dec.get(r[0], "<special>"), dec.get(r[1], "<special>")]
                    for arm, r in zip(ARMS, preds, strict=True)
                },
            }
        )
        if len(rows) % 10 == 0:
            print(ds, seed, len(rows), seq + 1, "/", n, flush=True)
    out = np.asarray(out)
    labels = np.asarray(labels)
    np.savez_compressed(
        OUT / f"{ds}_ambiguous_{seed}.npz",
        scores=out,
        labels=labels,
        actions=ARMS,
        metrics=READS,
    )
    (OUT / f"{ds}_ambiguous_{seed}_cases.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    )
    src, dst, sham, old, alt = labels.T
    base = out[:, 0, 1] == old
    values = {}
    for a, name in enumerate(ARMS):
        correct = out[:, a, 1] == alt
        anchor = out[:, a, 0] == (
            src if name == "neutral" else sham if name == "sham" else dst
        )
        values[name] = {
            "opposite_verb": correct,
            "own_verb": out[:, a, 1] == old,
            "requested_subject": anchor,
            "two_world_verb": base & correct,
            "two_world_joint": base & correct & anchor & (out[:, 0, 0] == src),
            "within_lemma": ((out[:, a, 1] == old) | correct),
        }
    summary = {}
    for group, mask in [
        ("all", np.ones(len(rows), dtype=bool)),
        ("singular_to_plural", dst == ids["they"]),
        ("plural_to_singular", dst == ids["he"]),
    ]:
        summary[group] = {
            "n": int(mask.sum()),
            "arms": {
                name: {k: estimate(v[mask]) for k, v in metrics.items()}
                for name, metrics in values.items()
            },
            "contrasts": {
                f"{a}_minus_{b}": {
                    k: estimate((values[a][k].astype(float) - values[b][k])[mask])
                    for k in ("opposite_verb", "two_world_verb", "two_world_joint")
                }
                for a, b in [("early", "neutral"), ("early", "late"), ("early", "sham")]
            },
        }
    (OUT / f"{ds}_ambiguous_{seed}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=["LM1B", "OWT"])
    p.add_argument("stage", choices=["fit", "evaluate"])
    p.add_argument("--seed", type=int, default=62127)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        m = load_model("FMLM-B-" + a.ds).eval()
        c = task_condition(m)
        ids = vocab(a.ds)
        if a.stage == "fit":
            centroids(a.ds, m, c, ids)
        else:
            run(a.ds, m, c, ids, a.seed)
