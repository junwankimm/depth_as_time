"""Replay contexts and compare commitment times using the full vocabulary at full sequence shape."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depth_as_time.pronoun_edit import (
    BASE,
    OUT,
    hidden_states,
    load_model,
    read,
    task_condition,
    vocab,
)


def run(ds):
    torch.set_num_threads(2)
    model = load_model("FMLM-B-" + ds).eval()
    c = task_condition(model)
    ids = vocab(ds)
    hub = Path("/ddn/scratch/nyu/awg4562/.cache/huggingface/hub")
    if ds == "LM1B":
        lex = (
            next(
                (hub / "models--google-bert--bert-base-uncased/snapshots").glob(
                    "*/vocab.txt"
                )
            )
            .read_text()
            .splitlines()
        )
    else:
        raw = json.loads(
            next(
                (hub / "models--openai-community--gpt2/snapshots").glob("*/vocab.json")
            ).read_text()
        )
        lex = {v: k for k, v in raw.items()}
    for seed in (61453, 62117):
        records = json.loads((OUT / f"{ds}_{seed}_cases.json").read_text())
        by = {row["seq"]: row for row in records}
        rng = torch.Generator().manual_seed(seed)
        prior = None
        if seed == 61453:
            name = (
                "LM1B_fresh128_cpu_61453"
                if ds == "LM1B"
                else "OWT_fresh128_cpu_assembled"
            )
            with np.load(BASE / "results/referee_development" / (name + ".npz")) as f:
                prior = f["s_tokens"]
        contexts = []
        for i in range(max(by) + 1):
            if i not in by:
                if prior is None:
                    torch.randn(
                        1, model.config.model.length, model.vocab_size, generator=rng
                    )
                continue
            row = by[i]
            j = row["pos"]
            if prior is not None:
                final = prior[i, -1]
                trace = prior[i, :, j + 1]
            else:
                hs, _ = hidden_states(model, c, rng)
                full = [read(model, h, c).argmax(-1)[0].numpy() for h in hs]
                final = full[-1]
                trace = [v[j + 1] for v in full]
            assert final[j] == ids[row["subject"]] and final[j + 1] == ids[row["verb"]]
            lock = max(
                (k + 1 for k, t in enumerate(trace) if t != final[j + 1]), default=0
            )
            nxt = lex[int(final[j + 2])] if j + 2 < len(final) else ""
            suffix = (
                nxt.startswith("##")
                if ds == "LM1B"
                else bool(nxt and nxt[0].isascii() and nxt[0].isalpha())
            )
            contexts.append(
                {
                    "seq": i,
                    "pos": j,
                    "token_window": [lex[int(t)] for t in final[max(j - 3, 0) : j + 5]],
                    "possible_subword_suffix": suffix,
                    "trace_commit": int(lock),
                    "score_commit": row["commit"],
                }
            )
        (OUT / f"{ds}_{seed}_contexts.json").write_text(
            json.dumps(contexts, indent=2, ensure_ascii=False) + "\n"
        )
        print(
            ds,
            seed,
            len(contexts),
            "suffix candidates",
            sum(q["possible_subword_suffix"] for q in contexts),
            "commit mismatches",
            sum(q["trace_commit"] != q["score_commit"] for q in contexts),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ds", choices=["LM1B", "OWT"])
    with torch.inference_mode():
        run(parser.parse_args().ds)
