"""Spend identical additional GELU width at each of twelve original transformer blocks."""

import argparse
from contextlib import contextmanager
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from depth_as_time.experiments.sharing.mlp_only.component_share import ComponentShared, task_condition
from depth_as_time.experiments.sharing.width_allocation.recompress_width_cpu import fit
from depth_as_time.experiments.sharing.width_allocation.select_commitment_slot import SPECIAL_IDS, nominate
from depth_as_time.lib.cpu_model import load_model
from depth_as_time.lib.paths import RESULTS

ROOT = RESULTS / "commitment_policy"


@contextmanager
def use_slot(model, slot, replacement):
    """Temporarily replace the MLP of block `slot`."""
    old = model.blocks[slot].mlp
    try:
        model.blocks[slot].mlp = replacement
        yield
    finally:
        model.blocks[slot].mlp = old


def endpoint(model, state, rotary, condition, first=0):
    """Final argmax after running blocks `first`.. on `state`."""
    for block in model.blocks[first:]:
        state = block(state, rotary, c=condition, use_jvp_attn=True)
    logits = model.output_layer(state, condition).float()
    probs = (30 * torch.tanh(logits / 30)).log_softmax(-1)
    return probs[0].argmax(-1).numpy().astype(np.int32)


def estimate(values):
    """Mean and 95% sequence-bootstrap interval (4,000 resamples, seed 61723)."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(61723).integers(0, len(values), (4000, len(values)))
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
    }


def selected_slot(ds, selection=None):
    """Block nominated by the commitment rule on the 8 calibration sequences (seed 61721)."""
    path = selection if selection is not None else ROOT / f"selector_{ds}_61721.json"
    report = json.loads(path.read_text())
    if report.get("special_ids_excluded") != list(SPECIAL_IDS[ds]):
        raise ValueError("Selector and training dataset use different special-token IDs")
    if "sampling" in report:
        sampling = report["sampling"]
        if Path(sampling["model_dir"]).name != "FMLM-B-" + ds or sampling["query"] != [0, 1]:
            raise ValueError("Selector measured a different FMLM checkpoint or query")
    evidence = report["non_special"]
    histogram = np.asarray(evidence["commit_counts_by_output_depth"])
    if (
        histogram.shape != (13,)
        or not np.issubdtype(histogram.dtype, np.integer)
        or histogram.min() < 0
        or not histogram.sum()
    ):
        raise ValueError("Expected a nonempty twelve-block commitment histogram")
    recomputed = nominate(histogram, 0)
    if recomputed["status"] != "nominated" or recomputed["peak_slot"] != evidence["peak_slot"]:
        raise ValueError(f"No unique commitment layer for {ds}")
    return recomputed["peak_slot"]


def narrowed(block, slot, width, calibration):
    prefix = f"blocks.{slot}.mlp."
    params = {prefix + k: v for k, v in block.mlp.state_dict().items()}
    values = fit(calibration, params, slot, width)
    dim = block.norm1.weight.numel()
    output = nn.Sequential(nn.Linear(dim, width), copy.deepcopy(block.mlp[1]), nn.Linear(width, dim))
    output.load_state_dict({k.removeprefix(prefix): v for k, v in values.items()})
    return output


@torch.inference_mode()
def main(ds, draw_quality=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    original = load_model("FMLM-B-" + ds).requires_grad_(False)
    narrow = ComponentShared(original, variant="untied_folded", fold_batch_size=1).backbone
    length = original.config.model.length
    c = task_condition(original)
    ncal = 4096 // length
    storage = [[] for _ in original.blocks]

    def collect(index):
        def hook(_module, _args, out):
            storage[index].append(out[0].float().clone())

        return hook

    hooks = [b.mlp[1].register_forward_hook(collect(i)) for i, b in enumerate(original.blocks)]

    def embed(z):
        x = original.vocab_embed(z)
        return x, original.rotary_emb(x)

    def block_forward(b, x, rot):
        return b(x, rot, c=c, use_jvp_attn=True)

    try:
        rng = torch.Generator().manual_seed(60301)
        for _ in range(ncal):
            x, rot = embed(torch.randn(1, length, original.vocab_size, generator=rng))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                for b in original.blocks:
                    x = block_forward(b, x, rot)
    finally:
        for hook in hooks:
            hook.remove()
    wide = []
    for i, b in enumerate(original.blocks):
        cal = torch.cat(storage[i])
        storage[i].clear()
        narrow.blocks[i].mlp = narrowed(b, i, 512, cal)
        wide.append(narrowed(b, i, 768, cal))

    if draw_quality:
        peak = selected_slot(ds)
        n = 64 if ds == "LM1B" else 16
        rng = torch.Generator().manual_seed(61728)
        samples = {name: [] for name in ("native", "peak", "successor", "uniform")}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for _ in range(n):
                # Keep the embedding in the same precision as the main sweep.
                with torch.autocast("cpu", enabled=False):
                    h, rot = embed(torch.randn(1, length, original.vocab_size, generator=rng))
                samples["native"].append(endpoint(original, h, rot, c))
                samples["uniform"].append(endpoint(narrow, h, rot, c))
                for name, slot in (("peak", peak), ("successor", peak + 1)):
                    with use_slot(narrow, slot, wide[slot]):
                        samples[name].append(endpoint(narrow, h, rot, c))
        path = ROOT / "width_sweep" / f"{ds}_quality_tokens.npz"
        if ds == "LM1B":
            with np.load(ROOT / "quality61728/trained10k_tokens.npz") as prev:
                np.testing.assert_array_equal(samples["native"], prev["native"])
        np.savez_compressed(path, **{k: np.stack(v) for k, v in samples.items()})
        print(ds, "fresh generation", path, flush=True)
        return

    rng = torch.Generator().manual_seed(61733)
    error = np.zeros((12, 2))
    for _ in range(1024 // length):
        x, rot = embed(torch.randn(1, length, original.vocab_size, generator=rng))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for i, b in enumerate(original.blocks):
                pair = []
                h = b.mlp.register_forward_hook(
                    lambda mod, args, out, pair=pair: pair.append((args[0], out))
                )
                try:
                    x = block_forward(b, x, rot)
                finally:
                    h.remove()
                incoming, org = pair[0]
                gate = b.adaLN_modulation(c).chunk(6, -1)[-1][:, None]
                changes = [(m(incoming) - org).float() * gate for m in (narrow.blocks[i].mlp, wide[i])]
                error[i, 0] += float(changes[0].square().sum() - changes[1].square().sum())
                error[i, 1] += float(x.square().sum())
    ranks = error[:, 0] / error[:, 1]
    proxy = int(ranks.argmax())
    uniform_count = sum(p.numel() for p in narrow.parameters())
    extra = 256 * (2 * original.config.model.hidden_size + 1)
    for i, m in enumerate(wide):
        with use_slot(narrow, i, m):
            assert sum(p.numel() for p in narrow.parameters()) == uniform_count + extra
    archive = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(RESULTS / "referee_development" / (archive + ".npz")) as f:
        ref, solver = f["s_tokens"][:, -1], f["t_tokens"][:, -1]
        rng = torch.Generator().manual_seed(int(f["seed"]))
    folder = ROOT / "width_sweep"
    folder.mkdir(exist_ok=True)

    def read(model, h):
        raw = model.output_layer(h, c).float()
        return (30 * torch.tanh(raw / 30)).log_softmax(-1)

    rows = []
    for j, (native, truth) in enumerate(zip(ref, solver)):
        x, rot = embed(torch.randn(1, length, original.vocab_size, generator=rng))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h = x
            for b in original.blocks:
                h = block_forward(b, h, rot)
            target = read(original, h)
            np.testing.assert_array_equal(native, target.argmax(-1)[0].numpy())
            probs = target.exp()

            def metrics(h, target=target, probs=probs, native=native, truth=truth):
                lp = read(narrow, h)
                tok = lp.argmax(-1)[0].numpy()
                return [
                    float((probs * (target - lp)).sum(-1).mean()),
                    float(np.mean(tok == native)),
                    float(np.mean(tok == truth)),
                ]

            cache = [x]
            for b in narrow.blocks:
                cache.append(block_forward(b, cache[-1], rot))
            row = [metrics(cache[-1])]
            for i, m in enumerate(wide):
                h = cache[i]
                with use_slot(narrow, i, m):
                    for b in narrow.blocks[i:]:
                        h = block_forward(b, h, rot)
                row.append(metrics(h))
            rows.append(row)
        if (j + 1) % 8 == 0:
            print(ds, j + 1, flush=True)
    values = np.asarray(rows)
    np.savez_compressed(
        folder / f"{ds}.npz",
        scores=values,
        slots=[-1, *range(12)],
        metrics=["kl", "native", "solver"],
        calibration_error=ranks,
    )
    split = 32 if ds == "LM1B" else 12
    validated = int(values[:split, 1:, 1].mean(0).argmax())
    test = values[split:]
    peak = selected_slot(ds)
    result = {
        "uniform_params": uniform_count,
        "upgraded_params": uniform_count + extra,
        "fit_tokens": ncal * length,
        "validation_prefix_n": split,
        "confirmation_n": len(test),
        "local_error_reduction": ranks.tolist(),
        "commitment_slot": peak,
        "proxy_slot": proxy,
        "prefix_validated_slot": validated,
        "metrics": {},
    }
    for n, label in enumerate(("kl", "native", "solver")):
        # Report signed gains, positive always favorable to the nominated block.
        direction = -1 if n == 0 else 1
        score = test[:, :, n]
        means = score[:, 1:].mean(0) * direction
        order = np.argsort(-means)
        rivals = {
            "uniform": -1,
            "first": 0,
            "terminal": 11,
            "successor": peak + 1,
            "local_error": proxy,
            "prefix_validated": validated,
            "heldout_best": int(order[0]),
        }
        result["metrics"][label] = {
            "ordered_slots": order.tolist(),
            "rank": int(np.where(order == peak)[0][0] + 1),
            "scores": {str(i): estimate(score[:, i + 1]) for i in [-1, *range(12)]},
            "peak_gain_over": {
                name: estimate(direction * (score[:, peak + 1] - score[:, slot + 1]))
                for name, slot in rivals.items()
            },
        }
    (folder / f"{ds}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["LM1B", "OWT"])
    p.add_argument("--draw-quality", action="store_true")
    args = p.parse_args()
    main(args.dataset, args.draw_quality)
