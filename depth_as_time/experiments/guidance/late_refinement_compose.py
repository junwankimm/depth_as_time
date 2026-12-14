"""Two follow-ups to the late-update readout (late_refinement.py).

compressed: apply the depth 9->12 contrast to weight-tied FMLM students (two
    stored blocks, twelve applications) and the released LM1B FMLM on the same
    noise. Also record each model's depthwise entropy and commitment profile,
    and how well a student's 9->12 score update matches the released one.
anchor: on the released OWT FMLM, vary the anchor depth of the scale-matched
    contrast, with natural magnitude and with a common update budget.
summarize: paired within-model ratios from the scored JSON files (CPU).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from depth_as_time.lib.paths import RESULTS  # noqa: E402

from depth_as_time.lib.genppl import paired_ppl_ratio  # noqa: E402
from depth_as_time.experiments.sharing.mlp_only.component_share import task_condition  # noqa: E402
from depth_as_time.lib.stats import sequence_summary  # noqa: E402
from depth_as_time.experiments.guidance.late_refinement import (  # noqa: E402
    GUIDANCE,
    SHORTLIST,
    centered,
    hidden_states,
    read,
    rms,
)
from depth_as_time.experiments.analysis.probe_logit_scale import guide, logit_scales, trace  # noqa: E402

LM1B_SPECIAL = (0, 100, 101, 102, 103)
STUDENTS = {
    "sbs": RESULTS / "compress/lm1b_tied_struct_K12_g2b6",
    "alt": RESULTS / "compress/lm1b_tied2_alt_K12",
}
# guide() arm -> stored suffix. late_plus is the fixed alpha=.2 guidance rule;
# token_matched_equal_budget is its per-token scale-matched anchor variant.
ARMS = {"native": "native", "late_plus": "a0.2", "token_matched_equal_budget": "scale"}
ANCHORS = (5, 7, 9, 10, 11)


def student_states(student, condition, z):
    """Residual states [h_0, ..., h_12] of a TiedFMLM, as in its forward."""
    h = student.vocab_embed(z)
    t_emb = student.sigma_map(z.new_zeros(len(z))) + student.sigma_map_prime(
        z.new_ones(len(z))
    )
    rot = student.rotary_emb(h)
    grid = torch.linspace(0, 1, student.K + 1, device=z.device)
    states = [h]
    with torch.autocast(z.device.type, dtype=torch.bfloat16):
        for k in range(student.K):
            c = torch.nn.functional.silu(
                t_emb
                + student.clock_a(grid[k].expand(len(z)))
                + student.clock_b(grid[k + 1].expand(len(z)))
            )
            states.append(student.blocks[student.assign[k]](states[-1], rot, c=c, seqlens=None))
    return states


def candidates_of(final):
    base = final.argmax(-1)
    cand = final.topk(SHORTLIST, dim=-1).indices
    cand[..., -1] = torch.where((cand == base[..., None]).any(-1), cand[..., -1], base)
    return cand


def depth_profile(model, states, condition, ordinary):
    """Per-sequence own-endpoint agreement by depth and commitment histogram."""
    ids = torch.stack([read(model, s, condition).argmax(-1) for s in states], 1)
    same = ids == ids[:, -1:]
    # c_i = first depth from which the argmax equals the final choice throughout.
    stable = same.int().flip(1).cumprod(1).flip(1).bool()
    commit = (~stable).sum(1)
    w = ordinary.float()
    agree = (same.float() * w[:, None]).sum(-1) / w.sum(-1, keepdim=True)
    hist = torch.stack(
        [((commit == d).float() * w).sum(-1) for d in range(len(states))], 1
    ) / w.sum(-1, keepdim=True)
    return agree.cpu().numpy(), hist.cpu().numpy(), ids[:, -1]


def late_update(model, states, condition, cand):
    final = read(model, states[-1], condition).gather(-1, cand)
    return centered(final - read(model, states[9], condition).gather(-1, cand))


def cosine(a, b, w):
    c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)
    return ((c * w).sum(-1) / w.sum(-1)).cpu().numpy()


@torch.inference_mode()
def run_compressed(a):
    from depth_as_time.experiments.sharing.full_block.eval_compress import load_student

    from depth_as_time.lib.lens import load_backbone

    teacher = load_backbone("FMLM-B-LM1B", device="cuda")
    models = {"orig": teacher}
    for name, path in STUDENTS.items():
        models[name], label, step, n_train = load_student(str(path), teacher, "cuda")
        print(name, label, step, n_train, flush=True)
    rng = torch.Generator().manual_seed(a.seed)
    shape = (1, teacher.config.model.length, teacher.vocab_size)
    tokens, rows = {}, {}
    for start in range(0, a.n, a.batch):
        n = min(a.batch, a.n - start)
        z = torch.cat([torch.randn(shape, generator=rng) for _ in range(n)]).cuda()
        condition = task_condition(teacher, n)
        ref_cand = ref_update = None
        for name, model in models.items():
            if name == "orig":
                states, _ = hidden_states(model, condition, z)
            else:
                states = student_states(model, condition, z)
            final = read(model, states[-1], condition)
            ids = final.argmax(-1, keepdim=True)
            ordinary = ~torch.isin(ids[..., 0], torch.tensor(LM1B_SPECIAL, device="cuda"))
            for arm, v in guide(final, read(model, states[9], condition)).items():
                if arm in ARMS:
                    tokens.setdefault(f"{name}_{ARMS[arm]}", []).append(v)
            for key, v in trace(model, states, condition, final, ids).items():
                if key != "sequence_matched":
                    rows.setdefault(f"{name}/entropy_{key}", []).append(v[..., 0])
            agree, hist, final_ids = depth_profile(model, states, condition, ordinary)
            rows.setdefault(f"{name}/own_agreement", []).append(agree)
            rows.setdefault(f"{name}/commit_hist", []).append(hist)
            if name == "orig":
                ref_ids, ref_cand = final_ids, candidates_of(final)
                ref_update = late_update(model, states, condition, ref_cand)
                ref_w = ordinary.float()
            else:
                rows.setdefault(f"{name}/agreement_with_orig", []).append(
                    ((final_ids == ref_ids).float() * ref_w).sum(-1).div(ref_w.sum(-1)).cpu().numpy()
                )
                upd = late_update(model, states, condition, ref_cand)
                rows.setdefault(f"{name}/late_update_cosine", []).append(
                    cosine(upd, ref_update, ref_w)
                )
                rows.setdefault(f"{name}/late_update_cosine_shifted", []).append(
                    cosine(upd.roll(upd.shape[1] // 2, dims=1), ref_update, ref_w)
                )
                rows.setdefault(f"{name}/late_update_rms_ratio", []).append(
                    ((rms(upd)[..., 0] / rms(ref_update)[..., 0].clamp_min(1e-6)) * ref_w)
                    .sum(-1).div(ref_w.sum(-1)).cpu().numpy()
                )
            del states, final
        if (start + n) % 64 == 0:
            print("compressed", start + n, flush=True)
    arrays = {k: np.concatenate(v) for k, v in tokens.items()}
    arrays["native"] = arrays["orig_native"]
    return arrays, rows


@torch.inference_mode()
def run_anchor(a):
    from depth_as_time.lib.lens import load_backbone

    model = load_backbone("FMLM-B-OWT", device="cuda")
    rng = torch.Generator().manual_seed(a.seed)
    shape = (1, model.config.model.length, model.vocab_size)
    tokens, rows = {}, {}
    for start in range(0, a.n, a.batch):
        n = min(a.batch, a.n - start)
        z = torch.cat([torch.randn(shape, generator=rng) for _ in range(n)]).cuda()
        condition = task_condition(model, n)
        states, _ = hidden_states(model, condition, z)
        final = read(model, states[-1], condition)
        cand = candidates_of(final)
        values = final.gather(-1, cand)
        c_final = centered(final)
        size_final = logit_scales(c_final)
        early9 = read(model, states[9], condition)
        # Common budget: per-position RMS of the raw (unmatched) 9->12 update,
        # the budget of the archived token_matched_equal_budget arm.
        budget = rms(centered(values - early9.gather(-1, cand)))
        arms = {"native": final.argmax(-1)}
        for d in ANCHORS:
            early = early9 if d == 9 else read(model, states[d], condition)
            c_early = centered(early)
            upd = centered(
                values - (c_early * (size_final / logit_scales(c_early))).gather(-1, cand)
            )
            for suffix, u in (
                ("", upd),
                ("_budget", upd * (budget / rms(upd).clamp_min(1e-6))),
            ):
                score = values + GUIDANCE * u
                best = score == score.amax(dim=-1, keepdim=True)
                arms[f"anchor{d}{suffix}"] = cand.masked_fill(~best, final.shape[-1]).amin(-1)
            rows.setdefault(f"update_rms_ratio_to_budget/anchor{d}", []).append(
                (rms(upd) / budget.clamp_min(1e-6))[..., 0].mean(-1).cpu().numpy()
            )
            del early, c_early
        for k, v in arms.items():
            tokens.setdefault(k, []).append(v.cpu().numpy())
        del states, final
        if (start + n) % 16 == 0:
            print("anchor", start + n, flush=True)
    return {k: np.concatenate(v) for k, v in tokens.items()}, rows


def summarize(a):
    """Within-model paired PPL ratios and repeat-2 deltas from scored JSON files."""
    out = {}
    for path in a.quality:
        d = json.loads(Path(path).read_text())
        m = d["models"]
        pairs = {}
        if "orig_native" in m:
            for model in ("orig", "sbs", "alt"):
                for arm in ("a0.2", "scale"):
                    pairs[f"{model}_{arm}_vs_{model}_native"] = (f"{model}_{arm}", f"{model}_native")
                if model != "orig":
                    pairs[f"{model}_native_vs_orig_native"] = (f"{model}_native", "orig_native")
                    pairs[f"{model}_a0.2_vs_orig_native"] = (f"{model}_a0.2", "orig_native")
        else:
            for name in m:
                if name != "native":
                    pairs[f"{name}_vs_native"] = (name, "native")
            for d_ in ANCHORS:
                for suffix in ("", "_budget"):
                    if d_ != 9:
                        pairs[f"anchor{d_}{suffix}_vs_anchor9{suffix}"] = (
                            f"anchor{d_}{suffix}", f"anchor9{suffix}"
                        )
        res = {}
        for key, (x, y) in pairs.items():
            r = paired_ppl_ratio(m[x]["ppl"], m[y]["ppl"])
            res[key] = {
                "ppl": [m[x]["ppl"]["ppl"], m[y]["ppl"]["ppl"]],
                "ratio": r["ratio"],
                "ci95": r["sequence_bootstrap_ci95"],
                "repeat2": [m[x]["repeat2"], m[y]["repeat2"]],
                "distinct2": [m[x]["distinct2"], m[y]["distinct2"]],
            }
        out[str(path)] = {"scorer": d["scorer"], "n": d["n"], "pairs": res}
        if "real_lm1b_mmd" in d:
            out[str(path)]["mmd2"] = {
                k: v["mmd2"] for k, v in d["real_lm1b_mmd"]["models"].items()
            }
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("compressed", "anchor", "summarize"))
    p.add_argument("--seed", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality", nargs="+")
    a = p.parse_args()
    if a.mode == "summarize":
        return summarize(a)
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA work requires Slurm")
    a.out.mkdir(parents=True, exist_ok=False)
    arrays, rows = (run_compressed if a.mode == "compressed" else run_anchor)(a)
    with (a.out / "tokens.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    summary = {
        k: sequence_summary(np.concatenate(v), n_boot=2000) for k, v in rows.items()
    }
    for v in summary.values():
        v.pop("per_sequence")
    changed = {k: float((v != arrays["native"]).mean()) for k, v in arrays.items()}
    with (a.out / "summary.json").open("x") as f:
        json.dump(
            {"mode": a.mode, "seed": a.seed, "n": a.n, "batch": a.batch,
             "changed_vs_native": changed, "metrics": summary},
            f, indent=2, allow_nan=False,
        )
    print(json.dumps(changed), flush=True)


if __name__ == "__main__":
    main()
