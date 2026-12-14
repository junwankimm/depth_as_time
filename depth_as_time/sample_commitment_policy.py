"""Replay final trainable-only exports and score paired LM1B samples on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.component_share import parameter_counts, task_condition
from depth_as_time.train_commitment_policy import (
    ROOT, evaluate, forward_blocks, load_model, new_model, save_json,
)

OUT = ROOT / "quality61728"
SEED, N = 61728, 64


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_arm(teacher, path, meta):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    arm = saved["arm"]
    assert saved["metadata"] == meta and saved["step"] == meta["steps"]
    assert path.stem == f"{arm}_step{saved['step']}"
    private = {"train": meta["slot"], "freeze": meta["slot"],
               "successor": meta["slot"] + 1, "all_shared": None}[arm]
    model = new_model(teacher, meta["layout"], private, meta["donor"], meta["batch"])
    if arm in ("freeze", "successor"):
        model.backbone.blocks[private].mlp.requires_grad_(False)
    assert parameter_counts(model) == meta["counts"][arm]
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert params.keys() == saved["trainable"].keys()
    with torch.no_grad():
        for key, value in saved["trainable"].items():
            assert params[key].shape == value.shape and params[key].dtype == value.dtype
            params[key].copy_(value)
            assert torch.equal(params[key], value)
    if arm in ("freeze", "successor"):
        for left, right in zip(model.backbone.blocks[private].mlp.parameters(),
                               teacher.blocks[private].mlp.parameters(), strict=True):
            assert torch.equal(left, right)
    return model.eval()


@torch.no_grad()
def draw_tokens(teacher, networks, n=N, seed=SEED):
    condition = task_condition(teacher)
    tokens = {name: [] for name in networks}
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        z = torch.randn(1, teacher.config.model.length, teacher.vocab_size, generator=g)
        start = teacher.vocab_embed(z)
        inputs = (start, teacher.rotary_emb(start), condition)
        for arm, network in networks.items():
            lp, _ = forward_blocks(network, *inputs, custom=True)
            tokens[arm].append(lp.argmax(-1)[0].cpu().numpy().astype(np.int32))
    return {k: np.stack(v) for k, v in tokens.items()}


@torch.no_grad()
def sample(tag, layout, replay_n):
    key = f"{tag}_{layout}"
    folder = ROOT / tag / f"LM1B_{layout}_s61700"
    meta = json.loads((folder / "settings.json").read_text())
    assert json.loads((folder / "finished.json").read_text())["step"] == meta["steps"]
    teacher = load_model("FMLM-B-LM1B").eval().requires_grad_(False)
    models, hashes = {}, {}
    for arm in meta["counts"]:
        path = folder / f"{arm}_step{meta['steps']}.pt"
        models[arm] = load_arm(teacher, path, meta)
        hashes[arm] = digest(path)
    if meta["device"] == "cpu":
        check = OUT / f"{key}_replay.npz"
        evaluate(teacher, models, meta["slot"], "LM1B", check, replay_n, custom=True)
        with np.load(check) as seen, np.load(folder / f"step{meta['steps']}.npz") as ref:
            for field in ("arms", "metrics", "reference_seed"):
                np.testing.assert_array_equal(seen[field], ref[field])
            observed, expected = seen["scores"], ref["scores"][:replay_n]
            assert observed.dtype == expected.dtype and observed.shape == expected.shape
            assert observed.tobytes() == expected.tobytes()
        print("Bitwise prefix replay passed:", key, replay_n, flush=True)
    networks = {"native": teacher, **{arm: model.backbone for arm, model in models.items()}}
    tokens = draw_tokens(teacher, networks)
    output = OUT / f"{key}_tokens.npz"
    np.savez_compressed(output, **tokens)
    save_json(OUT / f"{key}_sample.json", dict(
        noise_seed=SEED, n=N, saved_settings=meta, export_sha256=hashes,
        torch_version=str(torch.__version__), tokens_sha256=digest(output),
        bitwise_replay_n=(replay_n if meta["device"] == "cpu" else None),
        sampler="CPU, batch 1, bf16, custom PyTorch attention, argmax"))
    print("Wrote", output, flush=True)


@torch.inference_mode()
def compact(peak, successor, width):
    from depth_as_time.compact_commitment_mlp import load_export
    from depth_as_time.commitment_trained_transfer import load_candidates

    key = "trained10k" if width == 64 else f"trained10k_{width}"
    output, provenance = OUT / f"{key}_tokens.npz", OUT / f"{key}_sample.json"
    if provenance.exists():
        old = json.loads(provenance.read_text())
        if (old["seed"], old["n"], old["tokens_sha256"]) != (SEED, N, digest(output)):
            raise ValueError("Cached token archive does not match its provenance")
        for name, path in (("compact_peak", peak), ("compact_successor", successor)):
            assert old["exports"][name]["sha256"] == digest(path)
        return
    teacher = load_model("FMLM-B-LM1B").eval().requires_grad_(False)
    originals, sources = load_candidates(teacher, "LM1B", 6, 5, seed=0, slots=[6])
    networks = {"native": teacher}
    if width == 64:
        networks["full_peak"] = originals[6]
    info = {}
    for slot, path, name in ((6, peak, "compact_peak"), (7, successor, "compact_successor")):
        model, desc = load_export(path)
        assert (desc["slot"], desc["donor"], desc["width"]) == (slot, 5, width)
        info[name] = dict(path=str(path), sha256=digest(path), width=width, slot=slot,
                          family=desc["family"], parameters=desc["parameters"])
        networks[name] = model
        assert torch.equal(model.vocab_embed.embedding, teacher.vocab_embed.embedding)
        assert torch.equal(task_condition(model), task_condition(teacher))
    assert info["compact_peak"]["family"] == info["compact_successor"]["family"]
    archive = ROOT.parent / "commitment_exchange/LM1B_trained.npz"
    replay = draw_tokens(teacher, {"full_peak": originals[6]}, n=8, seed=61453)
    with np.load(archive) as ref:
        np.testing.assert_array_equal(replay["full_peak"], ref["6_full"][:8])
    np.savez_compressed(output, **draw_tokens(teacher, networks))
    save_json(provenance, dict(
        seed=SEED, n=N, exports=info, full_peak=sources["6"], tokens_sha256=digest(output),
        bitwise_full_peak_replay_n=8, replay_reference=str(archive), replay_seed=61453))


def raw_controls():
    with np.load(OUT / "cpu600_independent_tokens.npz") as base, np.load(
            OUT / "controls600_independent_tokens.npz") as controls:
        native = base["native"]
        np.testing.assert_array_equal(native, controls["native"])
        arms = {"freeze": base["freeze"], "successor": controls["successor"],
                "all_shared": controls["all_shared"]}
    rows = {k: (v == native).mean(1) for k, v in arms.items()}
    ix = np.random.default_rng(20261117).integers(0, N, (3000, N))
    contrasts = {}
    for control in ("successor", "all_shared"):
        diff = rows["freeze"] - rows[control]
        contrasts["freeze_minus_" + control] = dict(mean=float(diff.mean()),
            ci95=np.quantile(diff[ix].mean(1), [.025, .975]).tolist())
    save_json(OUT / "controls600_fresh.json", dict(seed=SEED, n=N,
        native_agreement={k: float(v.mean()) for k, v in rows.items()},
        per_sequence={k: v.tolist() for k, v in rows.items()}, paired=contrasts))


def unigrams(ids, source, target, max_length=128):
    text = source.batch_decode(ids, skip_special_tokens=True)
    encoded = target(text, truncation=True, max_length=max_length)["input_ids"]
    ratios, entropies, corpus = [], [], {}
    for row in encoded:
        row = row[:row.index(target.eos_token_id)] if target.eos_token_id in row else row
        _, counts = np.unique(row, return_counts=True)
        p = counts / max(1, len(row))
        ratios.append(len(counts) / max(1, len(row)))
        entropies.append(float(-(p * np.log(p)).sum()))
        for k in row:
            corpus[k] = corpus.get(k, 0) + 1
    p = np.asarray(list(corpus.values())) / sum(corpus.values())
    return dict(per_sequence_distinct1=ratios, per_sequence_unigram_entropy=entropies,
                distinct1=float(np.mean(ratios)), unigram_entropy=float(np.mean(entropies)),
                corpus_distinct_types=len(corpus), corpus_unigram_entropy=float(-(p * np.log(p)).sum()))


def score_one(name, ids, source_name, source, target, batch, out, origin):
    from depth_as_time.results.compression_push.width_cpu.score_owt import score_tokens

    fingerprint = hashlib.sha256(ids.tobytes()).hexdigest()
    if out.exists():
        row = json.loads(out.read_text())
        if row["token_sha256"] != fingerprint:
            raise ValueError(f"Cached scores in {out} used different token IDs")
        return row
    result = score_tokens({name: ids}, name, threads=2, batch_size=batch,
                          source_tokenizer=source_name, max_length=ids.shape[1])
    row = result["models"][name]
    row.update(unigrams(ids, source, target, ids.shape[1]))
    row["token_sha256"], row["origin"] = fingerprint, origin
    save_json(out, row)
    return row


def summarize_pairs(tokens, rows, pairs):
    agreement = {k: (x == tokens["native"]).mean(1) for k, x in tokens.items()}
    n = len(tokens["native"])
    ix = np.random.default_rng(20261117).integers(0, n, (3000, n))
    contrasts, metrics = {}, {}
    for a, b in pairs:
        row = {"ppl_ratio": paired_ppl_ratio(rows[a]["strict"], rows[b]["strict"])}
        diffs = {k: np.subtract(rows[a]["per_sequence_" + k], rows[b]["per_sequence_" + k])
                 for k in ("repeat2", "distinct1", "unigram_entropy")}
        diffs["native_id_agreement"] = agreement[a] - agreement[b]
        for field, diff in diffs.items():
            row[field] = dict(difference=float(diff.mean()),
                              ci95=np.quantile(diff[ix].mean(1), [.025, .975]).tolist())
        contrasts[f"{a} vs {b}"] = row
    for name, row in rows.items():
        values = {k: row[k] for k in ("repeat2", "distinct1", "unigram_entropy",
                                      "corpus_distinct_types", "corpus_unigram_entropy")}
        values.update(ppl=row["strict"]["ppl"], valid_targets=row["strict"]["n_tokens"],
                      native_id_agreement=float(agreement[name].mean()))
        metrics[name] = values
    return dict(metrics=metrics, paired=contrasts)


def score(keys):
    from transformers import AutoTokenizer

    tokens, origins = {}, {}
    for key in keys:
        path = (ROOT / "baseline_LM1B_all_61728.npz" if key == "baseline10k"
                else OUT / f"{key}_tokens.npz")
        with np.load(path) as archive:
            if "native" in tokens:
                np.testing.assert_array_equal(tokens["native"], archive["native"])
            arms = ("native", "all_shared") if key == "baseline10k" else archive.files
            for arm in arms:
                name = "native" if arm == "native" else f"{key}_{arm}"
                if name == "native" and name in tokens:
                    continue
                tokens[name] = archive[arm]
                origins[name] = dict(path=str(path.relative_to(ROOT)), key=arm)
    source_name = "google-bert/bert-base-uncased"
    source = AutoTokenizer.from_pretrained(source_name, local_files_only=True)
    target = AutoTokenizer.from_pretrained("openai-community/gpt2-large", local_files_only=True)
    results = {name: score_one(name, ids, source_name, source, target, 4,
                               OUT / f"{name}_quality.json", origins[name])
               for name, ids in tokens.items()}
    pairs = [(k, "native") for k in results if k != "native"]
    pairs += [(f"{k}_train", f"{k}_freeze") for k in keys if f"{k}_train" in results]
    for steps in (96, 600):
        frozen, controls = f"cpu{steps}_independent_freeze", f"controls{steps}_independent"
        if frozen in results and f"{controls}_successor" in results:
            pairs += [(frozen, f"{controls}_{ctrl}") for ctrl in ("successor", "all_shared")]
    if "trained10k" in keys:
        pairs.extend([("trained10k_compact_peak", f"trained10k_{b}")
                      for b in ("full_peak", "compact_successor")])
        if "baseline10k" in keys:
            pairs.append(("trained10k_compact_peak", "baseline10k_all_shared"))
    if "trained10k_256" in keys:
        pairs.extend([("trained10k_256_compact_peak", comparison)
                      for comparison in ("trained10k_256_compact_successor",
                                         "trained10k_compact_peak", "trained10k_full_peak",
                                         "baseline10k_all_shared") if comparison in results])
    save_json(OUT / "summary.json", dict(seed=SEED, n=N, keys=keys,
              **summarize_pairs(tokens, results, pairs)))


def width_quality(ds):
    from transformers import AutoTokenizer

    length, n = (128, 64) if ds == "LM1B" else (1024, 16)
    source_name = "google-bert/bert-base-uncased" if ds == "LM1B" else "openai-community/gpt2"
    source = AutoTokenizer.from_pretrained(source_name, local_files_only=True)
    target = AutoTokenizer.from_pretrained("openai-community/gpt2-large", local_files_only=True)
    path = ROOT / "width_sweep" / f"{ds}_quality_tokens.npz"
    names = ("native", "peak", "successor", "uniform")
    with np.load(path) as f:
        ids = {name: f[name].astype(np.int32) for name in names}
        if "seed" in f:
            assert int(f["seed"]) == SEED
    assert all(x.shape == (n, length) for x in ids.values())
    if ds == "LM1B":
        with np.load(OUT / "cpu600_shared_tokens.npz") as f:
            np.testing.assert_array_equal(ids["native"], f["native"])
    rows = {}
    for name in names:
        out = OUT / ("native_quality.json" if (ds, name) == ("LM1B", "native")
                     else f"width_{ds}_{name}_quality.json")
        origin = dict(path=str(path.relative_to(ROOT)), key=name)
        rows[name] = score_one(name, ids[name], source_name, source, target,
                               4 if ds == "LM1B" else 1, out, origin)
    pairs = [("peak", "successor"), ("peak", "uniform"), ("peak", "native"),
             ("successor", "native"), ("uniform", "native")]
    save_json(OUT / f"width_{ds}_summary.json",
              dict(seed=SEED, n=n, source=source_name, max_length=length,
                   tokens_sha256=digest(path), **summarize_pairs(ids, rows, pairs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("sample")
    s.add_argument("tag")
    s.add_argument("layout", choices=["independent", "shared"])
    s.add_argument("--replay-n", type=int, default=8)
    c = sub.add_parser("compact")
    c.add_argument("peak", type=Path)
    c.add_argument("successor", type=Path)
    c.add_argument("--width", type=int, choices=(64, 256), default=64)
    sub.add_parser("width-quality").add_argument("dataset", choices=["LM1B", "OWT"])
    sub.add_parser("raw-controls")
    sub.add_parser("score").add_argument("keys", nargs="+")
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.action == "sample":
        sample(a.tag, a.layout, a.replay_n)
    elif a.action == "compact":
        compact(a.peak, a.successor, a.width)
    elif a.action == "width-quality":
        width_quality(a.dataset)
    elif a.action == "raw-controls":
        raw_controls()
    else:
        score(a.keys)
