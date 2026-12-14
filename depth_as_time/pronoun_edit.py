"""Edit a single pronoun in a frozen one-step FMLM and observe its untouched auxiliary."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, load_model
from depth_as_time.component_share import task_condition

OUT = BASE / "results/agreement_edit"
PRONOUNS = ("he", "she", "it", "they", "we")
PAIRS = (("is", "are"), ("was", "were"), ("has", "have"), ("does", "do"))
SHAM = {"he": "she", "she": "he", "it": "he", "they": "we", "we": "they"}
ACTIONS = ("input", "d3", "d6", "d9", "output", "peak", "before_verb", "shuffled")
METRICS = (
    "subject",
    "verb",
    "joint",
    "verb_log_odds_shift",
    "outside_changes",
    "source_dose",
    "remote_shift",
    "n_remote",
)


def vocab(ds):
    hub = Path("/ddn/scratch/nyu/awg4562/.cache/huggingface/hub")
    if ds == "LM1B":
        p = (
            hub
            / "models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt"
        )
        ids = {w: i for i, w in enumerate(p.read_text().splitlines())}
        return {w: ids[w] for w in [*PRONOUNS, *(v for pair in PAIRS for v in pair)]}
    p = (
        hub
        / "models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/vocab.json"
    )
    ids = json.loads(p.read_text())
    return {w: ids["Ġ" + w] for w in [*PRONOUNS, *(v for pair in PAIRS for v in pair)]}


def hidden_states(model, c, rng):
    z = torch.randn(1, model.config.model.length, model.vocab_size, generator=rng)
    h = model.vocab_embed(z)
    rot = model.rotary_emb(h)
    hs = [h]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for block in model.blocks:
            hs.append(block(hs[-1], rot, c=c, use_jvp_attn=True))
    return hs, rot


def read(model, h, c):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        raw = model.output_layer(h, c).float()
    return 30 * torch.tanh(raw / 30)


def fit(ds, model, c, ids):
    rng = torch.Generator().manual_seed(62115)
    total = torch.zeros(
        (len(PRONOUNS), 13, model.config.model.hidden_size), dtype=torch.float64
    )
    counts = np.zeros(len(PRONOUNS), dtype=int)
    n = 160 if ds == "LM1B" else 40
    aux = [ids[v] for pair in PAIRS for v in pair]
    for _ in range(n):
        hs, _ = hidden_states(model, c, rng)
        tokens = read(model, hs[-1], c).argmax(-1)[0].numpy()
        for j, w in enumerate(PRONOUNS):
            keep = np.flatnonzero((tokens[:-1] == ids[w]) & ~np.isin(tokens[1:], aux))
            if len(keep):
                counts[j] += len(keep)
                for d, h in enumerate(hs):
                    total[j, d] += h[0, keep].double().sum(0)
    assert min(counts) > 0
    np.savez_compressed(
        OUT / f"{ds}_centroids.npz",
        means=(total / torch.from_numpy(counts)[:, None, None]).float().numpy(),
        counts=counts,
        n=n,
        seed=62115,
    )
    print(ds, "calibration", counts, flush=True)


def scan(ds, model, c, ids, seed):
    n = 96 if ds == "LM1B" else 48
    native_archive = None
    if seed == 61453:
        name = (
            "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
        )
        with np.load(BASE / "results/referee_development" / (name + ".npz")) as f:
            native_archive = f["s_tokens"]
            assert len(native_archive) == n and int(f["seed"]) == seed
    rng = torch.Generator().manual_seed(seed)
    choose = np.random.default_rng(seed + 5)
    rows = []
    mapping = {
        (ids[w], ids[pair[side]]): (w, pair[side], pair[1 - side])
        for w in PRONOUNS
        for side in [int(w in ("we", "they"))]
        for pair in PAIRS
    }
    for i in range(n):
        if native_archive is None:
            hs, _ = hidden_states(model, c, rng)
            tokens = read(model, hs[-1], c).argmax(-1)[0].numpy()
        else:
            tokens = native_archive[i, -1]
        candidates = [
            j for j, pair in enumerate(itertools.pairwise(tokens)) if pair in mapping
        ]
        if not candidates:
            continue
        j = int(choose.choice(candidates))
        w, v, alt = mapping[tokens[j], tokens[j + 1]]
        if native_archive is None:
            trace = [
                int(read(model, h[:, j + 1 : j + 2], c).argmax(-1).item()) for h in hs
            ]
            # Same full-sequence readout kernel as the archive for ties near the endpoint.
            trace[-1] = int(tokens[j + 1])
        else:
            trace = native_archive[i, :, j + 1].tolist()
        commit = max((k + 1 for k, t in enumerate(trace) if t != ids[v]), default=0)
        rows.append(
            {
                "seq": i,
                "pos": j,
                "subject": w,
                "verb": v,
                "alt": alt,
                "depth": max(commit - 1, 0),
                "commit": commit,
            }
        )
    assert len(rows) > 1
    gen = np.random.default_rng(62207)
    order = gen.permutation(len(rows))
    for ix, i in enumerate(order):
        rows[i]["shuffled"] = rows[order[(ix + 1) % len(rows)]]["depth"]
    (OUT / f"{ds}_{seed}_cases.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(ds, seed, "eligible sequences", len(rows), flush=True)


def evaluate(ds, model, c, ids, seed, shard, shards):
    with np.load(OUT / f"{ds}_centroids.npz") as f:
        means = torch.from_numpy(f["means"])
    cases = json.loads((OUT / f"{ds}_{seed}_cases.json").read_text())
    chosen = {r["seq"]: r for rank, r in enumerate(cases) if rank % shards == shard}
    peak = 7 if ds == "LM1B" else 5
    gen = torch.Generator().manual_seed(seed)
    all_values = []
    seqs = []
    example_ids = []
    for i in range(max(chosen) + 1):
        if i not in chosen:
            torch.randn(1, model.config.model.length, model.vocab_size, generator=gen)
            continue
        row = chosen[i]
        j = row["pos"]
        subject = row["subject"]
        verb = ids[row["verb"]]
        alt = ids[row["alt"]]
        cross = "he" if subject in ("they", "we") else "they"
        sham = SHAM[subject]
        depths = [0, 3, 6, 9, 12, peak, row["depth"], row["shuffled"]]
        hs, rot = hidden_states(model, c, gen)
        ref = read(model, hs[-1], c)[0]
        original = ref.argmax(-1)
        assert original[j] == ids[subject] and original[j + 1] == verb
        base_odds = float(ref[j + 1, alt] - ref[j + 1, verb])
        remote = (original == verb) & ((torch.arange(len(original)) - j).abs() >= 3)
        base_remote = (
            (ref[remote, alt] - ref[remote, verb]).mean() if remote.any() else 0.0
        )
        del ref
        scores = {}
        edits = {}
        for d in sorted(set(depths)):
            vectors = [
                means[PRONOUNS.index(w), d] - means[PRONOUNS.index(subject), d]
                for w in (cross, sham)
            ]
            vectors[1] = vectors[1] * (vectors[0].norm() / vectors[1].norm())
            for side, (v, word) in enumerate(zip(vectors, (cross, sham))):
                h = hs[d].clone()
                h[0, j] += v
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    for block in model.blocks[d:]:
                        h = block(h, rot, c=c, use_jvp_attn=True)
                logits = read(model, h, c)[0]
                pred = logits.argmax(-1)
                src = int(pred[j] == ids[word])
                dst = int(pred[j + 1] == alt)
                diff = pred != original
                outside = int(diff.sum()) - int(diff[j]) - int(diff[j + 1])
                if d == 12:
                    assert outside == 0 and not dst
                scores[d, side] = [
                    src,
                    dst,
                    src * dst,
                    float(logits[j + 1, alt] - logits[j + 1, verb]) - base_odds,
                    outside,
                    float(v.norm()),
                    float(
                        (logits[remote, alt] - logits[remote, verb]).mean()
                        - base_remote
                    )
                    if remote.any()
                    else 0.0,
                    int(remote.sum()),
                ]
                edits[d, side] = [int(pred[j]), int(pred[j + 1])]
                del logits
        all_values.append([[scores[d, k] for k in range(2)] for d in depths])
        example_ids.append([[edits[d, k] for k in range(2)] for d in depths])
        seqs.append(i)
        if len(seqs) % 10 == 0:
            print(ds, seed, shard, len(seqs), "/", len(chosen), flush=True)
    np.savez_compressed(
        OUT / f"{ds}_{seed}_shard{shard}of{shards}.npz",
        scores=all_values,
        seq=seqs,
        edited_ids=example_ids,
        metrics=METRICS,
        actions=ACTIONS,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    p.add_argument("stage", choices=["prepare", "evaluate"])
    p.add_argument("--seed", type=int, default=61453)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        model = load_model("FMLM-B-" + a.dataset).eval().requires_grad_(False)
        ids = vocab(a.dataset)
        c = task_condition(model)
        if a.stage == "prepare":
            fit(a.dataset, model, c, ids)
            for seed in (61453, 62117):
                scan(a.dataset, model, c, ids, seed)
        else:
            evaluate(a.dataset, model, c, ids, a.seed, a.shard, a.shards)
