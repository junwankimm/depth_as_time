"""Decompose the gap between the two LM1B GenPPL protocols used in this codebase.

Weight-sharing students (eval_compress.py -> probe_onestep.GenPPL, "legacy"):
  BERT batch_decode WITHOUT skip_special_tokens, so literal "[CLS]"/"[SEP]" strings
  stay in the text; GPT-2 Large retokenizes and truncates to 128 tokens; the mask keeps
  every non-EOS target plus the first EOS; TF32 matmuls enabled by eval_compress;
  three seeds x 1,024 samples, PPL = mean of the three per-seed corpus PPLs.
Guidance evaluation (experiments/guidance/score_samples.py, "source-clean strict"):
  batch_decode WITH skip_special_tokens; same truncation; mask = attention and no
  earlier scorer EOS; FP32 scorer; one corpus-level PPL over all sequences.

For each model this script regenerates the weight-sharing student tokens with eval_compress.py's exact
noise and EMA weights, checks that the legacy score reproduces the archived value, and
stores per-sequence NLL and target counts for:
  legacy            legacy text, legacy mask (the eval_compress.py number)
  legacy_strict     legacy text, strict mask (EOS/padding correction only)
  legacy_content    legacy text, strict mask, targets inside special-token strings dropped
  clean_strict      source-clean text, strict mask (the canonical protocol)
Each is scored with TF32 on and off. Archived token files (--tokens) are scored the same way.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from depth_as_time.lib.paths import RESULTS  # noqa: E402

from depth_as_time.lib.genppl import valid_targets  # noqa: E402

GPT2 = "openai-community/gpt2-large"
REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"
BERT = "google-bert/bert-base-uncased"
SPECIAL_STRINGS = re.compile(r"\[(CLS|SEP|PAD|MASK|UNK)\]")


def build_scorer(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GPT2, revision=REVISION, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        GPT2, revision=REVISION, local_files_only=True, dtype=torch.float32
    ).eval().to(device)
    return tok, model


@torch.no_grad()
def score_text(texts, length, tok, model, device, tf32, batch_size=32):
    enc = tok(texts, return_tensors="pt", return_token_type_ids=False, truncation=True,
              padding=True, max_length=length, return_offsets_mapping=True)
    ids, attn, offsets = enc["input_ids"], enc["attention_mask"], enc["offset_mapping"]
    eos = tok.eos_token_id
    strict = valid_targets(ids.numpy(), attn.numpy(), eos)
    is_eos = ids.numpy() == eos
    legacy = ((np.cumsum(is_eos, axis=1) == 1) | ~is_eos)[:, 1:]
    # Mark GPT-2 tokens whose character span overlaps a literal BERT special string.
    special = np.zeros(ids.shape, bool)
    for r, text in enumerate(texts):
        spans = [m.span() for m in SPECIAL_STRINGS.finditer(text)]
        if not spans:
            continue
        for c, (a, b) in enumerate(offsets[r].tolist()):
            if attn[r, c] and b > a and any(a < e and s < b for s, e in spans):
                special[r, c] = True
    content = strict & ~special[:, 1:]
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        nll = []
        for start in range(0, len(ids), batch_size):
            x = ids[start:start + batch_size].to(device)
            m = attn[start:start + batch_size].to(device)
            logits = model(x, attention_mask=m)[0].float()
            nll.append(F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:],
                                       reduction="none").cpu().numpy())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    nll = np.concatenate(nll)
    out = {}
    for name, mask in (("legacy", legacy), ("legacy_strict", strict), ("legacy_content", content)):
        out[name] = ((nll * mask).sum(1), mask.sum(1))
    stats = {
        "mean_attended_gpt2_tokens": float(attn.sum(1).float().mean()),
        "fraction_filling_window": float((attn.sum(1) == length).float().mean()),
        "special_string_target_fraction": float((special[:, 1:] & strict).sum() / strict.sum()),
        "mean_nll_special_targets": float((nll * (special[:, 1:] & strict)).sum()
                                          / max((special[:, 1:] & strict).sum(), 1)),
        "mean_nll_content_targets": float((nll * content).sum() / max(content.sum(), 1)),
    }
    return out, stats


def score_tokens(ids, source, length, tok, model, device):
    """All protocol variants for one (N, L) array of source token IDs."""
    rows, stats = {}, {}
    legacy_text = source.batch_decode(ids, skip_special_tokens=False)
    clean_text = source.batch_decode(ids, skip_special_tokens=True)
    for tf32 in (True, False):
        tag = "tf32" if tf32 else "fp32"
        masks, st = score_text(legacy_text, length, tok, model, device, tf32)
        for name, value in masks.items():
            rows[f"{name}_{tag}"] = value
        stats[f"legacy_text_{tag}"] = st
        masks, st = score_text(clean_text, length, tok, model, device, tf32)
        rows[f"clean_strict_{tag}"] = masks["legacy_strict"]
        stats[f"clean_text_{tag}"] = st
    return rows, stats


def corpus_ppl(nll, count):
    return float(np.exp(np.sum(nll) / np.sum(count)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="*", default=[], help="compress run names; 'teacher' for the release")
    p.add_argument("--tokens", nargs="*", default=[], help="archived npz token files to score")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU scoring requires Slurm")
    a.out.mkdir(parents=True, exist_ok=True)
    import transformers
    from depth_as_time.lib import lens
    from depth_as_time.experiments.sharing.full_block.eval_compress import load_student
    from depth_as_time.experiments.sharing.full_block.compress import load_teacher
    from depth_as_time.experiments.analysis.probe_onestep import GenPPL, unigram_entropy

    device = "cuda"
    env = {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
           "allow_tf32_default": torch.backends.cuda.matmul.allow_tf32,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    source = transformers.AutoTokenizer.from_pretrained(BERT, local_files_only=True)
    tok, model = build_scorer(device)
    archive = json.loads((RESULTS / "compress_eval/lm1b_c.json").read_text())["models"]
    archive.update(json.loads((RESULTS / "compress_eval/lm1b_seeds.json").read_text())["models"])
    result = {"env": env, "models": {}}

    if a.runs:
        # Reproduce eval_compress.py exactly: TF32 on, device generator per seed, batch 64.
        torch.backends.cuda.matmul.allow_tf32 = True
        teacher, info = load_teacher("FMLM-B-LM1B", device)
        V, L = info["vocab"], info["length"]
        legacy_gen = GenPPL(GPT2, device)
        for run in a.runs:
            if run == "teacher":
                fn = lambda z: lens.model_logprobs(teacher, z, 0.0, 1.0)  # noqa: E731
            else:
                student = load_student(str(RESULTS / "compress" / run), teacher, device)[0]
                z0 = torch.zeros(64, device=device)
                o0 = torch.ones(64, device=device)
                fn = lambda z, s=student: s(z, z0, o0)  # noqa: E731
            per_seed, tokens = [], []
            for seed in (1, 2, 3):
                g = torch.Generator(device=device).manual_seed(seed)
                with torch.no_grad():
                    toks = torch.cat([fn(torch.randn((64, L, V), device=device, generator=g)).argmax(-1).cpu()
                                      for _ in range(1024 // 64)])
                per_seed.append(legacy_gen(source.batch_decode(toks), L))
                tokens.append(toks.numpy())
            ids = np.concatenate(tokens)
            np.savez_compressed(a.out / f"{run}_tokens.npz", tokens=ids.astype(np.int32))
            key = run if run != "teacher" else "teacher"
            archived = archive[key]["gen_ppl"]
            rows, stats = score_tokens(ids, source, L, tok, model, device)
            np.savez_compressed(a.out / f"{run}_nll.npz",
                                **{f"{k}_nll": v[0] for k, v in rows.items()},
                                **{f"{k}_count": v[1] for k, v in rows.items()})
            by_seed = {k: [corpus_ppl(v[0][i * 1024:(i + 1) * 1024], v[1][i * 1024:(i + 1) * 1024])
                           for i in range(3)] for k, v in rows.items()}
            result["models"][run] = {
                "archived_legacy_per_seed": archived,
                "reproduced_legacy_per_seed": per_seed,
                "legacy_reproduction_max_rel_error": float(np.max(np.abs(np.array(per_seed) / np.array(archived) - 1))),
                "mean_of_seed_ppl": {k: float(np.mean(v)) for k, v in by_seed.items()},
                "pooled_ppl": {k: corpus_ppl(*v) for k, v in rows.items()},
                "per_seed_ppl": by_seed,
                "unigram_entropy": float(np.mean([unigram_entropy(torch.from_numpy(t)) for t in tokens])),
                "source_special_fraction": float(np.isin(ids, source.all_special_ids).mean()),
                "stats": stats,
            }
            print(run, json.dumps({k: round(v, 2) for k, v in result["models"][run]["mean_of_seed_ppl"].items()}),
                  "repro", result["models"][run]["legacy_reproduction_max_rel_error"], flush=True)
            if run != "teacher":
                del student
                torch.cuda.empty_cache()

    for path in map(Path, a.tokens):
        with np.load(path) as arrays:
            names = arrays.files
            data = {n: arrays[n] for n in names}
        for name, ids in data.items():
            rows, stats = score_tokens(ids, source, ids.shape[1], tok, model, device)
            label = f"{path.parent.name}/{path.stem}:{name}"
            np.savez_compressed(a.out / f"{path.parent.name}_{path.stem}_{name}_nll.npz",
                                **{f"{k}_nll": v[0] for k, v in rows.items()},
                                **{f"{k}_count": v[1] for k, v in rows.items()})
            result["models"][label] = {"pooled_ppl": {k: corpus_ppl(*v) for k, v in rows.items()},
                                       "source_special_fraction": float(np.isin(ids, source.all_special_ids).mean()),
                                       "stats": stats}
            print(label, json.dumps({k: round(v, 2) for k, v in result["models"][label]["pooled_ppl"].items()}),
                  flush=True)
    (a.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
