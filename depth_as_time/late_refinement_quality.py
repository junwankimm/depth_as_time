"""Score paired FMLM outputs for fluency, repetition and distance to real LM1B."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.audit_generation_quality import (
    aggregate_ppl,
    paired_ppl_ratio,
    valid_targets,
)
from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se, independent_mmd

REFERENCE = Path(__file__).resolve().parent / (
    "results/continuation_20261103/native_attention_repair_real_reference"
)
GPT2 = "openai-community/gpt2-large"
REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"


def real_text_distance(features, reference=REFERENCE):
    summary = json.loads((reference / "summary.json").read_text())
    protocol = summary["feature_protocol"]
    with np.load(reference / "reference_features.npz") as archive:
        if (protocol["model"], protocol["model_revision"]) != (GPT2, REVISION):
            raise ValueError("Incompatible real reference model")
        if json.loads(str(archive["metadata"]))["feature_protocol"] != protocol:
            raise ValueError("Incompatible real reference features")
        real = archive["features"]
    sigma2 = summary["sigma2"]

    def kernel(x, y):
        return np.exp(-squared_distances(x, y) / (2 * sigma2))

    native = features["native"]
    rr, bb, br = kernel(real, real), kernel(native, native), kernel(native, real)
    base = independent_mmd(bb, rr, br)
    results = {}
    for name, x in features.items():
        aa, ar = kernel(x, x), kernel(x, real)
        mmd = independent_mmd(aa, rr, ar)
        se = conditional_contrast_se(aa, bb, ar.mean(1), br.mean(1))
        delta = mmd - base
        results[name] = {"mmd2": mmd, "delta": delta, "conditional_se": se}
    return {
        "n_real": len(real),
        "sigma2": sigma2,
        "fixed_reference": str(reference),
        "models": results,
    }


@torch.inference_mode()
def evaluate(tokens, dataset, batch_size, device, precision, scorer_path=None,
             reference=None, collect_features=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "native" not in tokens or len({ids.shape for ids in tokens.values()}) != 1:
        raise ValueError(
            "Expected equal-shaped token arrays with a paired native baseline"
        )
    source_name = (
        "google-bert/bert-base-uncased"
        if dataset == "LM1B"
        else "openai-community/gpt2"
    )
    if dataset == "ELF":
        from depth_as_time.elf.elf_common import T5_TOK

        source_name = T5_TOK
    source = AutoTokenizer.from_pretrained(source_name, local_files_only=True)
    scorer = str(scorer_path) if scorer_path else GPT2
    revision = None if scorer_path else REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        scorer, revision=revision, local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[precision]
    model = (
        AutoModelForCausalLM.from_pretrained(
            scorer, revision=revision, local_files_only=True, dtype=dtype
        )
        .eval()
        .to(device)
    )
    rows, features = {}, {}
    draws = np.random.default_rng(20261117).integers(
        0, len(tokens["native"]), (3000, len(tokens["native"]))
    )
    repeat2 = {}
    for name, ids in tokens.items():
        if dataset == "ELF":
            decoded_ids = np.where(
                np.cumsum(ids == source.eos_token_id, axis=1) > 0,
                source.pad_token_id,
                ids,
            )
        else:
            decoded_ids = ids
        texts = source.batch_decode(decoded_ids, skip_special_tokens=True)
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            return_token_type_ids=False,
            truncation=True,
            max_length=ids.shape[1],
            padding=True,
        )
        x_all, attn = encoded["input_ids"], encoded["attention_mask"]
        valid = valid_targets(x_all.numpy(), attn.numpy(), tokenizer.eos_token_id)
        nll, vectors, repetitions, unique, total = [], [], [], set(), 0
        for start in range(0, len(ids), batch_size):
            x = x_all[start : start + batch_size].to(device)
            mask = attn[start : start + batch_size].to(device)
            hidden = model.base_model(
                input_ids=x, attention_mask=mask, use_cache=False
            ).last_hidden_state
            logits = model.get_output_embeddings()(hidden[:, :-1]).float().contiguous()
            loss = F.cross_entropy(
                logits.flatten(0, 1), x[:, 1:].reshape(-1), reduction="none"
            ).reshape(len(x), -1)
            nll.extend((loss.cpu().numpy() * valid[start : start + len(x)]).sum(1))
            if scorer == GPT2 and (dataset == "LM1B" or reference or collect_features):
                if torch.any(mask.sum(1) == 0):
                    raise ValueError("Empty cleaned sample has no last-token feature")
                vectors.append(
                    hidden[torch.arange(len(x), device=device), mask.sum(1) - 1]
                    .float()
                    .cpu()
                    .numpy()
                )
        for row, mask in zip(x_all.tolist(), attn.tolist()):
            seq = row[: sum(mask)]
            if tokenizer.eos_token_id in seq:
                seq = seq[: seq.index(tokenizer.eos_token_id)]
            bigrams = list(itertools.pairwise(seq))
            repetitions.append(1 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0)
            unique.update(bigrams)
            total += len(bigrams)
        repeat2[name] = np.array(repetitions)
        rows[name] = {
            "ppl": aggregate_ppl(nll, valid.sum(1)),
            "repeat2": float(repeat2[name].mean()),
            "distinct2": len(unique) / total,
            "changed_token_fraction": float((ids != tokens["native"]).mean()),
        }
        if vectors:
            features[name] = np.concatenate(vectors)
        print(name, rows[name]["ppl"]["ppl"], rows[name]["repeat2"], flush=True)
    for name, row in rows.items():
        delta = repeat2[name] - repeat2["native"]
        row["paired_ppl_ratio"] = paired_ppl_ratio(row["ppl"], rows["native"]["ppl"])
        row["repeat2_delta_ci95"] = np.quantile(
            delta[draws].mean(1), [0.025, 0.975]
        ).tolist()
    result = {
        "dataset": dataset,
        "n": len(tokens["native"]),
        "scorer": scorer,
        "revision": revision,
        "runtime": f"{device} {precision}",
        "models": rows,
    }
    if features and dataset == "LM1B":
        result["real_lm1b_mmd"] = real_text_distance(features)
    elif features and reference:
        result["real_reference_mmd"] = real_text_distance(features, reference)
    if collect_features:
        result["features"] = features
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", choices=("LM1B", "OWT", "ELF"), default="LM1B")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    p.add_argument(
        "--scorer-path",
        type=Path,
        help="Use a local causal LM for an independent PPL audit",
    )
    p.add_argument("--reference", type=Path, help="Real-text reference dir (non-LM1B MMD)")
    p.add_argument("--save-features", type=Path, help="Write GPT-2 Large features per arm")
    p.add_argument("--names", nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA scoring requires a Slurm allocation")
    if min(a.batch_size, a.threads) < 1:
        raise ValueError("Positive batch size and thread count required")
    torch.set_num_threads(a.threads)
    with np.load(a.tokens) as saved:
        tokens = {name: saved[name] for name in a.names or saved.files}
    result = evaluate(
        tokens, a.dataset, a.batch_size, a.device, a.precision, a.scorer_path,
        a.reference, collect_features=a.save_features is not None,
    )
    if a.save_features is not None:
        np.savez(a.save_features, **result.pop("features"))
    result["tokens"] = str(a.tokens)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
