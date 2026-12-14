"""Distributional evaluation of OWT FMLM samples against held-out OpenWebText.

prepare:   reproduce FLM's openwebtext-valid split (HF `openwebtext`,
           train[-100000:]) from the downloaded last parquet shard, wrap it
           with the repository GPT-2 preprocessing and sample 2,048 real
           1,024-token chunks.
reference: GPT-2 Large features of the real chunks; RBF bandwidth fixed by the
           median heuristic on independent native calibration generations.
           Writes the summary/feature layout that late_refinement_quality.py
           reads for LM1B.
mauve:     official MAUVE (MAUVE_RESULTS.md settings) of each generated arm
           against the first 1,024 real chunks, plus the real second half.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("/ddn/scratch/nyu/awg4562/data/owt_heldout")
REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
TOTAL_ROWS = 8013769
HELDOUT = 100000
# sha256 of the first and last held-out documents, from the HF dataset viewer
# rows API at offsets 7913769 and 8013768.
BOUNDARY_SHA = {"first": "dbe9854be51644a3", "last": "92a606cfb46f0407"}
GROUP = 1000  # datasets.map default batch size used by get_dataset
LENGTH = 1024
FEATURE_PROTOCOL = {
    "model": "openai-community/gpt2-large",
    "model_revision": "32b71b12589c2f8d625668d2335a01cac3249519",
    "feature": "final layer, last attention-mask-valid token, no feature normalization",
    "text": "full wrapped OWT chunk; skip source special tokens; GPT2 truncate at native length",
    "dtype": "float32",
    "version": 1,
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(a):
    import pyarrow.parquet as pq
    import transformers

    import ast
    import itertools
    from types import SimpleNamespace

    out = a.out / "reference_tokens.npz"
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((DATA / "download_manifest.json").read_text())
    for name, meta in manifest["files"].items():
        if sha(DATA / name) != meta["sha256"]:
            raise ValueError(f"hash mismatch {name}")
    last = pq.read_table(DATA / "train-00079-of-00080.parquet", columns=["text"])
    prev = pq.ParquetFile(DATA / "train-00078-of-00080.parquet").metadata.num_rows
    rows = len(last)
    if rows < HELDOUT:
        raise ValueError("held-out tail spans more than the last shard")
    tail = last.slice(rows - HELDOUT, HELDOUT)["text"].to_pylist()
    got = {k: hashlib.sha256(t.encode()).hexdigest()[:16] for k, t in (("first", tail[0]), ("last", tail[-1]))}
    if got != BOUNDARY_SHA:
        raise ValueError(f"tail does not match HF row order: {got}")
    # Literal repository chunker (no detokenizer for OWT).
    src = (HERE.parent / "dataloader.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_group_texts")
    scope = {"itertools": itertools, "torch": SimpleNamespace(ones=np.ones)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "dataloader.py", "exec"), scope)
    group = scope["_group_texts"]
    tok = transformers.AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
    eos, bos = tok.encode(tok.eos_token)[0], tok.encode(tok.bos_token)[0]
    rng = np.random.default_rng(a.seed)
    groups = sorted(rng.choice(HELDOUT // GROUP, size=a.groups, replace=False).tolist())
    pool, origin = [], []
    for g in groups:
        ids = tok(tail[g * GROUP:(g + 1) * GROUP], add_special_tokens=False,
                  return_attention_mask=False)["input_ids"]
        packed = group({"input_ids": [r + [eos] for r in ids]}, LENGTH, bos, eos)["input_ids"]
        pool.append(np.asarray(packed, dtype=np.int64).reshape(-1, LENGTH))
        origin += [(g, i) for i in range(len(packed))]
    pool = np.concatenate(pool)
    if len(pool) < a.n:
        raise ValueError("insufficient chunks")
    pick = rng.choice(len(pool), a.n, replace=False)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, tokens=pool[pick], origin=np.asarray(origin)[pick])
    (a.out / "preprocessing_manifest.json").write_text(json.dumps({
        "dataset": "Skylion007/openwebtext (HF id `openwebtext`)", "revision": REVISION,
        "split": "train[-100000:] = FLM openwebtext-valid (checkpoint configs: train=openwebtext-train, valid=openwebtext-valid)",
        "total_rows": TOTAL_ROWS, "shard79_rows": rows, "shard78_rows": prev,
        "tail_rows_in_shard79": [rows - HELDOUT, rows], "boundary_doc_sha256_16": got,
        "preprocessing": "GPT-2 tokenizer add_special_tokens=False per document, append EOS 50256; literal "
                         "repository _group_texts per 1000-document map group (BOS/EOS 50256, 1022-token payload, "
                         "remainder dropped). Reproduces wrapping, not historical multiprocessing shard boundaries.",
        "selected_groups": groups, "candidate_chunks": int(len(pool)), "n": a.n, "seed": a.seed,
        "tokens_sha256": sha(out),
    }, indent=2))
    print("prepared", len(pool), "candidates;", a.n, "selected", flush=True)


def reference(a):
    import torch

    from depth_as_time.late_refinement_quality import evaluate
    from depth_as_time.probe_generation_distribution import squared_distances

    torch.set_num_threads(3)
    with np.load(a.out / "reference_tokens.npz") as f:
        real = f["tokens"]
    with np.load(a.calibration) as f:
        calib = f["native"]
    feats = {}
    for name, tokens in (("real", real), ("calibration", calib)):
        res = evaluate({"native": tokens}, "OWT", 4, "cuda", "float32", collect_features=True)
        feats[name] = res.pop("features")["native"]
        feats[name + "_quality"] = res["models"]["native"]
    d = squared_distances(feats["calibration"], feats["calibration"])
    sigma2 = float(np.median(d[np.triu_indices(len(d), 1)]))
    with (a.out / "reference_features.npz").open("xb") as f:
        np.savez(f, features=feats["real"].astype(np.float32),
                 metadata=json.dumps({"feature_protocol": FEATURE_PROTOCOL}))
    np.save(a.out / "calibration_features.npy", feats["calibration"].astype(np.float32))
    (a.out / "summary.json").write_text(json.dumps({
        "protocol": "Independent two-sample U-MMD as for LM1B; bandwidth = median pairwise squared distance of "
                    "independent native calibration generations (not the evaluation inputs).",
        "sigma2": sigma2, "feature_protocol": FEATURE_PROTOCOL, "n_real": int(len(real)),
        "calibration_tokens": str(a.calibration), "calibration_n": int(len(calib)),
        "real_ppl_gpt2_large": feats["real_quality"]["ppl"]["ppl"],
        "calibration_native_ppl_gpt2_large": feats["calibration_quality"]["ppl"]["ppl"],
    }, indent=2))
    print("sigma2", sigma2, flush=True)


def mauve_scores(a):
    import mauve

    with np.load(a.out / "reference_features.npz") as f:
        real = f["features"]
    gen = np.load(a.features)
    targets = {"real_second_half": real[1024:2048]}
    targets.update({k: gen[k] for k in gen.files})
    settings = dict(num_buckets="auto", pca_max_data=-1, kmeans_explained_var=.9, kmeans_num_redo=5,
                    kmeans_max_iter=500, divergence_curve_discretization_size=25,
                    mauve_scaling_factor=5, use_float64=False)
    out = {"reference": "first 1024 held-out OWT chunks", "settings": settings, "scores": {}}
    for name, x in targets.items():
        out["scores"][name] = {}
        for seed in (25, 26, 27):
            s = mauve.compute_mauve(p_features=x, q_features=real[:1024], seed=seed, verbose=False, **settings)
            out["scores"][name][str(seed)] = float(s.mauve)
        print(name, out["scores"][name], flush=True)
    a.result.write_text(json.dumps(out, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "reference", "mauve"))
    p.add_argument("--out", type=Path, default=HERE / "results/owt_reference")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--result", type=Path)
    a = p.parse_args()
    {"prepare": prepare, "reference": reference, "mauve": mauve_scores}[a.mode](a)


if __name__ == "__main__":
    main()
