"""Which anchor depth makes the late-update contrast useful, and how does the
guided one-step sampler compare with native multi-step FMLM sampling?

sweep:    s = l12 + .2 (l12 - l_d) on the native top-32 candidates for every
          readable depth d = 0..11, from one forward pass per batch. Two
          variants: raw, and per-position centered RMS matched to the raw
          depth-9 update. Also records native and token-scale-matched entropy
          by depth on the same inputs.
select:   pick the post-hoc best depth per variant by GPT-2 Large GenPPL.
confirm:  fresh noise; native, depth 9 (pre-registered), post-hoc best depths,
          and native 2- and 4-step FMLM sampling (gamma 0) under one protocol.
latency:  batch-1 latency of native, guided, 2-step and 4-step sampling.
summarize: paired PPL ratios from scored JSON files.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.lib.paths import RESULTS  # noqa: E402

from depth_as_time.lib.genppl import paired_ppl_ratio  # noqa: E402
from depth_as_time.lib.stats import sequence_summary  # noqa: E402
from depth_as_time.experiments.guidance.late_refinement import (  # noqa: E402
    GUIDANCE,
    centered,
    hidden_states,
    read,
    rms,
)
from depth_as_time.experiments.guidance.late_refinement_compose import candidates_of  # noqa: E402
from depth_as_time.experiments.analysis.probe_logit_scale import trace  # noqa: E402

DEPTHS = tuple(range(12))
REFERENCE_DEPTH = 9
# Archived token arrays on the same noise, used as reproduction checks.
ARCHIVES = {
    ("LM1B", 62301): ("late_refinement/ablation_b200_241129/LM1B_tokens.npz",
                      {"native": "native", "d9_raw": "alpha_0.2"}),
    ("OWT", 62302): ("late_refinement/logit_scale_b200_241327/OWT/tokens.npz",
                     {"native": "native", "d9_raw": "late_plus"}),
}


def condition_for(model, n, tau_s, tau_t, device):
    with torch.autocast(device, enabled=False):
        s = torch.full((n,), float(tau_s), device=device)
        t = torch.full((n,), float(tau_t), device=device)
        return F.silu(model.sigma_map(s) + model.sigma_map_prime(t))


def contrast(values, early, cand, budget=None):
    update = centered(values - early.gather(-1, cand))
    if budget is not None:
        update = update * (budget / rms(update).clamp_min(1e-6))
    score = values + GUIDANCE * update
    best = score == score.amax(dim=-1, keepdim=True)
    return cand.masked_fill(~best, early.shape[-1]).amin(-1), update


def noise_batches(model, seed, n, batch, device):
    rng = torch.Generator().manual_seed(seed)
    shape = (1, model.config.model.length, model.vocab_size)
    for start in range(0, n, batch):
        k = min(batch, n - start)
        yield start + k, torch.cat([torch.randn(shape, generator=rng) for _ in range(k)]).to(device)


def multistep(model, lut, z, steps, schedule):
    """Native FMLM sampler with gamma 0 (lens.fmlm_step_times/fmlm_update)."""
    from depth_as_time.lib import lens

    x = z
    for i, (tau_s, tau_t, t_s, t_tilde, t_next) in enumerate(schedule):
        cond = condition_for(model, len(z), tau_s, tau_t, z.device.type)
        states, _ = hidden_states(model, cond, x)
        logits = read(model, states[-1], cond)
        if i + 1 == steps:
            return logits.argmax(-1)
        x = lens.fmlm_update(x, logits.log_softmax(-1), t_s, t_tilde, t_next)


def load(dataset):
    from depth_as_time.lib.lens import load_backbone

    return load_backbone(f"FMLM-B-{dataset}", device="cuda")


@torch.inference_mode()
def run_sweep(a):
    from depth_as_time.experiments.guidance.late_refinement_compose import STUDENTS, student_states

    model = load(a.dataset)
    if a.model != "release":
        from depth_as_time.experiments.sharing.full_block import eval_compress

        name, _, seed = a.model.partition("_")
        path = STUDENTS[name]
        path = path.with_name(path.name + f"_{seed}") if seed else path
        model, label, step, _ = eval_compress.load_student(str(path), model, "cuda")
        print("student", a.model, label, step, flush=True)
    tokens, rows = {}, {}
    noise_model = load(a.dataset) if a.model != "release" else model
    for done, z in noise_batches(noise_model, a.seed, a.n, a.batch, "cuda"):
        cond = condition_for(noise_model, len(z), 0.0, 1.0, "cuda")
        if a.model == "release":
            states, _ = hidden_states(model, cond, z)
        else:
            states = student_states(model, cond, z)
        final = read(model, states[-1], cond)
        cand = candidates_of(final)
        values = final.gather(-1, cand)
        arms = {"native": final.argmax(-1)}
        early = {d: read(model, states[d], cond) for d in (REFERENCE_DEPTH,)}
        arms["d9_raw"], ref_update = contrast(values, early[REFERENCE_DEPTH], cand)
        budget = rms(ref_update)
        for d in DEPTHS:
            if d == REFERENCE_DEPTH:
                continue
            logits_d = read(model, states[d], cond)
            arms[f"d{d}_raw"], upd = contrast(values, logits_d, cand)
            arms[f"d{d}_rms"], _ = contrast(values, logits_d, cand, budget)
            rows.setdefault(f"update_rms_ratio_to_d9/d{d}", []).append(
                (rms(upd) / budget.clamp_min(1e-6))[..., 0].mean(-1).cpu().numpy()
            )
            del logits_d
        for k, v in arms.items():
            tokens.setdefault(k, []).append(v.cpu().numpy())
        for key, v in trace(model, states, cond, final, final.argmax(-1, keepdim=True)).items():
            rows.setdefault(f"entropy_{key}", []).append(v[..., 0])
        del states, final, early
        print("sweep", a.dataset, done, flush=True)
    return {k: np.concatenate(v) for k, v in tokens.items()}, rows


def select(a):
    m = json.loads(a.quality.read_text())["models"]
    out = {}
    for variant in ("raw", "rms"):
        ppl = {d: m["d9_raw" if d == REFERENCE_DEPTH else f"d{d}_{variant}"]["ppl"]["ppl"]
               for d in DEPTHS}
        best = min(ppl, key=ppl.get)
        out[variant] = {"best_depth": best, "ppl_by_depth": ppl,
                        "native_ppl": m["native"]["ppl"]["ppl"]}
    out["rule"] = "lowest GPT-2 Large GenPPL on the selection seed, depths 0-11, per variant"
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v["best_depth"] for k, v in out.items() if k != "rule"}))


@torch.inference_mode()
def run_confirm(a):
    from depth_as_time.lib import lens

    sel = json.loads(a.selection.read_text())
    wanted = {("raw", REFERENCE_DEPTH)}
    wanted |= {(v, sel[v]["best_depth"]) for v in ("raw", "rms")}
    wanted = {(("raw" if d == REFERENCE_DEPTH else v), d) for v, d in wanted}
    model = load(a.dataset)
    lut = lens.TimeLUT(model.vocab_size)
    schedules = {k: lens.fmlm_step_times(lut, k) for k in (1, 2, 4)}
    tokens, mismatch = {}, 0
    for done, z in noise_batches(model, a.seed, a.n, a.batch, "cuda"):
        cond = condition_for(model, len(z), 0.0, 1.0, "cuda")
        states, _ = hidden_states(model, cond, z)
        final = read(model, states[-1], cond)
        cand = candidates_of(final)
        values = final.gather(-1, cand)
        arms = {"native": final.argmax(-1)}
        budget = rms(centered(values - read(model, states[REFERENCE_DEPTH], cond).gather(-1, cand)))
        for variant, d in sorted(wanted):
            arms[f"d{d}_{variant}"], _ = contrast(
                values, read(model, states[d], cond), cand, budget if variant == "rms" else None
            )
        del states, final
        mismatch += int((multistep(model, lut, z, 1, schedules[1]) != arms["native"]).sum())
        for k in (2, 4):
            arms[f"step{k}"] = multistep(model, lut, z, k, schedules[k])
        for k, v in arms.items():
            tokens.setdefault(k, []).append(v.cpu().numpy())
        print("confirm", a.dataset, done, flush=True)
    return {k: np.concatenate(v) for k, v in tokens.items()}, {}, {
        "one_step_sampler_mismatch_tokens": mismatch,
        "schedules": schedules,
        "arms": sorted(f"d{d}_{v}" for v, d in wanted),
        "network_evaluations": {"native": 1, "dX_*": 1, "step2": 2, "step4": 4},
        "extra_head_applications": {"dX_*": 1},
    }


@torch.inference_mode()
def run_latency(a):
    from depth_as_time.lib import lens

    model = load(a.dataset)
    lut = lens.TimeLUT(model.vocab_size)
    schedules = {k: lens.fmlm_step_times(lut, k) for k in (2, 4)}
    z = next(noise_batches(model, a.seed, 1, 1, "cuda"))[1]
    cond = condition_for(model, 1, 0.0, 1.0, "cuda")

    def guided():
        h = model.vocab_embed(z)
        rotary = model.rotary_emb(h)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.blocks):
                h = block(h, rotary, c=cond)
                if i + 1 == REFERENCE_DEPTH:
                    anchor = h
        final = read(model, h, cond)
        cand = candidates_of(final)
        return contrast(final.gather(-1, cand), read(model, anchor, cond), cand)[0]

    def native():
        h = model.vocab_embed(z)
        rotary = model.rotary_emb(h)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in model.blocks:
                h = block(h, rotary, c=cond)
        return read(model, h, cond).argmax(-1)

    modes = {
        "native": native,
        "guided_d9": guided,
        "step2": lambda: multistep(model, lut, z, 2, schedules[2]),
        "step4": lambda: multistep(model, lut, z, 4, schedules[4]),
    }
    for _ in range(a.warmup):
        for fn in modes.values():
            fn()
    torch.cuda.synchronize()
    wall = {k: [] for k in modes}
    names = list(modes)
    for i in range(a.rounds):
        for k in names[i % len(names):] + names[: i % len(names)]:
            start = perf_counter()
            modes[k]()
            torch.cuda.synchronize()
            wall[k].append(1000 * (perf_counter() - start))
    return {
        "dataset": a.dataset,
        "device": torch.cuda.get_device_name(),
        "batch": 1,
        "warmup_per_mode": a.warmup,
        "rounds": a.rounds,
        "median_ms": {k: float(np.median(v)) for k, v in wall.items()},
        "network_evaluations": {"native": 1, "guided_d9": 1, "step2": 2, "step4": 4},
        "samples_ms": wall,
    }


def summarize(a):
    out = {}
    for path in a.quality:
        d = json.loads(Path(path).read_text())
        m = d["models"]
        pairs = {f"{k}_vs_native": (k, "native") for k in m if k != "native"}
        for k in m:
            if k.startswith("d") and k != "d9_raw":
                pairs[f"{k}_vs_d9_raw"] = (k, "d9_raw")
            if k.startswith("step") and "d9_raw" in m:
                pairs[f"d9_raw_vs_{k}"] = ("d9_raw", k)
        res = {}
        for key, (x, y) in pairs.items():
            r = paired_ppl_ratio(m[x]["ppl"], m[y]["ppl"])
            res[key] = {"ppl": [m[x]["ppl"]["ppl"], m[y]["ppl"]["ppl"]], "ratio": r["ratio"],
                        "ci95": r["sequence_bootstrap_ci95"],
                        "repeat2": [m[x]["repeat2"], m[y]["repeat2"]],
                        "distinct2": [m[x]["distinct2"], m[y]["distinct2"]]}
        entry = {"scorer": d["scorer"], "n": d["n"], "pairs": res}
        if "real_lm1b_mmd" in d:
            entry["mmd2"] = {k: [v["mmd2"], v["delta"], v["conditional_se"]]
                             for k, v in d["real_lm1b_mmd"]["models"].items()}
        out[str(path)] = entry
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def write_generation(a, arrays, rows, extra=None):
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "tokens.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    summary = {k: sequence_summary(np.concatenate(v), n_boot=2000) for k, v in rows.items()}
    for v in summary.values():
        v.pop("per_sequence")
    meta = {"mode": a.mode, "model": getattr(a, "model", "release"), "dataset": a.dataset, "seed": a.seed, "n": a.n, "batch": a.batch,
            "changed_vs_native": {k: float((v != arrays["native"]).mean()) for k, v in arrays.items()},
            "metrics": summary, **(extra or {})}
    key = (a.dataset, a.seed)
    # Diagnostic: compare with archived late_refinement tokens when they are present locally.
    if key in ARCHIVES and getattr(a, "model", "release") == "release" and (RESULTS / ARCHIVES[key][0]).exists():
        path, names = ARCHIVES[key]
        with np.load(RESULTS / path) as old:
            meta["archive_match"] = {
                ours: float((arrays[ours] == old[theirs][: len(arrays[ours])]).mean())
                for ours, theirs in names.items() if ours in arrays
            }
    with (a.out / "summary.json").open("x") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    print(json.dumps({k: meta[k] for k in ("changed_vs_native", "archive_match") if k in meta}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("sweep", "select", "confirm", "latency", "summarize"))
    p.add_argument("--dataset", choices=("LM1B", "OWT"))
    p.add_argument("--model", default="release",
                   help="release, or a compressed LM1B student: sbs, sbs_s1, sbs_s2, alt")
    p.add_argument("--seed", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality", type=Path, nargs="+")
    p.add_argument("--selection", type=Path)
    p.add_argument("--rounds", type=int, default=80)
    p.add_argument("--warmup", type=int, default=20)
    a = p.parse_args()
    if a.mode == "summarize":
        return summarize(a)
    if a.mode == "select":
        a.quality = a.quality[0]
        return select(a)
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA work requires Slurm")
    if a.mode == "latency":
        result = run_latency(a)
        with a.out.open("x") as f:
            json.dump(result, f, indent=2)
        print(result["median_ms"], flush=True)
        return
    if a.mode == "sweep":
        arrays, rows = run_sweep(a)
        write_generation(a, arrays, rows)
    else:
        arrays, rows, extra = run_confirm(a)
        write_generation(a, arrays, rows, extra)


if __name__ == "__main__":
    main()
