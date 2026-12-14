"""Test late decoding and commitment-guided block sharing on frozen ELF-B-PD."""

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.elf import elf_common as elf
from depth_as_time.elf.probe_pipeline import commit_depth, sequence_summary
from depth_as_time.late_refinement import centered, rms

FIXED_CALIBRATION_SEED = 63239
FIXED_CALIBRATION_COUNT = 16


def pass_model(model, x, decode, states=False, blocks=None):
    time = torch.full((len(x),), float(decode), device=x.device)
    guidance = torch.full_like(time, 2.5)
    return elf.run_blocks(
        model,
        torch.cat((x, torch.zeros_like(x)), dim=-1),
        time,
        guidance,
        decode=decode,
        return_hidden=states,
        blocks=blocks,
    )


def ordinary_positions(ids, tokenizer):
    special = torch.tensor(tokenizer.all_special_ids, device=ids.device)
    return ((ids == tokenizer.eos_token_id).cumsum(1) == 0) & ~torch.isin(ids, special)


def readout_metrics(logits, native, keep):
    lp = logits.float().log_softmax(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    agree = logits.argmax(-1) == native
    size = keep.sum(1).clamp_min(1)
    return torch.stack(
        ((entropy * keep).sum(1) / size, (agree & keep).sum(1) / size), dim=-1
    )


def decoder_contrast(model, x, tokenizer, out, control_set, gain):
    _, final, hs = pass_model(model, x, True, states=True)
    base = final.argmax(-1)
    special = torch.tensor(tokenizer.all_special_ids, device=x.device)
    keep = ordinary_positions(base, tokenizer)
    _, candidates = final.topk(32, dim=-1)
    # Handle exact ties the same way as a native vocabulary argmax.
    candidates[..., -1] = torch.where(
        (candidates == base[..., None]).any(-1), candidates[..., -1], base
    )
    scores = final.gather(-1, candidates)
    allowed = ~torch.isin(candidates, special)
    l9 = elf.decode_head(model, hs[9])
    late = centered(scores - l9.gather(-1, candidates))
    texts = {"native": base}

    def select(direction, strength, lock=True):
        updated = scores + strength * direction
        if lock:
            updated = updated.masked_fill(~allowed, -torch.inf)
        mask = updated == updated.amax(dim=-1, keepdim=True)
        chosen = candidates.masked_fill(~mask, final.shape[-1]).amin(-1)
        return torch.where(keep, chosen, base) if lock else chosen

    if control_set == "primary":
        texts.update(
            {
                f"gain_{strength:g}": select(late, strength)
                for strength in (0.1, 0.2, 0.3)
            }
        )
        texts["free_0.2"] = select(late, 0.2, lock=False)
    else:

        def match(v):
            return v / rms(v).clamp_min(1e-6) * rms(late)

        shuffled = late.roll(late.shape[-2] // 2, -2)
        l6 = elf.decode_head(model, hs[6]).gather(-1, candidates)
        l11 = elf.decode_head(model, hs[11]).gather(-1, candidates)
        texts.update(
            {
                f"gain_{gain:g}": select(late, gain),
                "reverse": select(late, -gain),
                "shifted": select(match(shuffled), gain),
                "middle": select(match(centered(l9.gather(-1, candidates) - l6)), gain),
                "penult": select(match(centered(scores - l11)), gain),
                "depth9": l9.argmax(-1),
            }
        )
    out.setdefault("decoder_9_and_12", []).append(
        torch.stack([readout_metrics(v, base, keep) for v in (l9, final)], 1)
        .cpu()
        .numpy()
    )
    return texts


def analyze(model, h, decoder_logits, tokenizer, rows, depths):
    native = decoder_logits.argmax(-1)
    keep = ordinary_positions(native, tokenizer)
    out_x = elf.readout_x(model, h[-1])
    out_norm = out_x.flatten(1).norm(dim=1).clamp_min(1e-8)
    late_norm = elf.readout_x(model, h[11]).flatten(1).norm(dim=1)
    amplified_x = out_x * (late_norm / out_norm)[:, None, None]
    amplified_logits = pass_model(model, amplified_x, True)[1]
    rows.setdefault("final_at_depth11_norm", []).append(
        readout_metrics(amplified_logits, native, keep).cpu().numpy()
    )
    curves, raw, calibrated = [], [], []
    raw_ids, calibrated_ids = [], []
    for d in depths:
        estimate = elf.readout_x(model, h[d])
        norm = estimate.flatten(1).norm(dim=1).clamp_min(1e-8)
        cosine = F.cosine_similarity(estimate.flatten(1), out_x.flatten(1), dim=1)
        error = (estimate - out_x).flatten(1).norm(dim=1) / out_norm
        curves.append(torch.stack((cosine, error, norm / out_norm), -1))
        logits = decoder_logits if d == 12 else pass_model(model, estimate, True)[1]
        raw.append(readout_metrics(logits, native, keep))
        raw_ids.append(logits.argmax(-1).cpu().numpy())
        scaled = estimate * (out_norm / norm)[:, None, None]
        logits = decoder_logits if d == 12 else pass_model(model, scaled, True)[1]
        calibrated.append(readout_metrics(logits, native, keep))
        calibrated_ids.append(logits.argmax(-1).cpu().numpy())
    if len(depths) == 13:
        for name, ids in (
            ("raw_latent_commit", raw_ids),
            ("norm_matched_latent_commit", calibrated_ids),
        ):
            commits = commit_depth(np.stack(ids))
            count = np.stack(
                [
                    np.bincount(row[mask], minlength=13)
                    for row, mask in zip(commits, keep.cpu().numpy())
                ]
            )
            rows.setdefault(name, []).append(count)
    for k, vs in (
        ("latent", curves),
        ("decoded_latent", raw),
        ("norm_matched_latent", calibrated),
    ):
        rows.setdefault(k, []).append(torch.stack(vs, 1).cpu().numpy())


def make_layouts(model):
    originals = tuple(model.blocks)

    def mean_block(indices):
        block = copy.deepcopy(originals[indices[0]])
        sets = [dict(originals[i].named_parameters()) for i in indices]
        for name, parameter in block.named_parameters():
            parameter.copy_(torch.stack([p[name] for p in sets]).mean(0))
        return block

    even, odd = mean_block(list(range(0, 12, 2))), mean_block(list(range(1, 12, 2)))
    layouts = {"alternating": tuple(even if i % 2 == 0 else odd for i in range(12))}
    for index in (11, 10, 6):
        shared = mean_block([i for i in range(12) if i != index])
        layouts[f"private_{index}"] = tuple(
            originals[index] if i == index else shared for i in range(12)
        )
    layouts["tie_keep_11"] = originals[:10] + (originals[11], originals[11])
    layouts["tie_keep_10"] = originals[:10] + (originals[10], originals[10])
    return layouts


def width_layouts(model):
    originals = tuple(model.blocks)
    narrowed = []
    for block in originals:
        copy_block = copy.deepcopy(block)
        gate_and_value, out = copy_block.mlp.w12, copy_block.mlp.w3
        gate, value = gate_and_value.weight.chunk(2, dim=0)
        width = len(gate)
        mass = gate.norm(dim=1) * value.norm(dim=1) * out.weight.norm(dim=0)
        kept = mass.topk(3 * width // 4).indices.sort().values
        rows = torch.cat([kept, kept + width])
        gate_and_value.weight = torch.nn.Parameter(
            gate_and_value.weight[rows], requires_grad=False
        )
        gate_and_value.bias = torch.nn.Parameter(
            gate_and_value.bias[rows], requires_grad=False
        )
        gate_and_value.out_features = len(rows)
        out.weight = torch.nn.Parameter(out.weight[:, kept], requires_grad=False)
        out.in_features = len(kept)
        narrowed.append(copy_block)
    return {
        f"width_keep_{i}": tuple(
            originals[k] if i == k else narrowed[k] for k in range(12)
        )
        for i in (11, 10, 6)
    }


def matched_tie_layouts(model):
    originals = tuple(model.blocks)
    return {
        f"tie_donor9_replace_{i}": tuple(
            originals[9] if k == i else b for k, b in enumerate(originals)
        )
        for i in (11, 10, 6)
    }


def latent_contrast(model, x, states, controls=False, random=None, mean_controls=False):
    def match_norm(other):
        final_norm = x.flatten(1).norm(dim=1)
        norm = other.flatten(1).norm(dim=1).clamp_min(1e-8)
        return other * (final_norm / norm)[:, None, None]

    anchor = match_norm(elf.readout_x(model, states[11]))
    direction = x - anchor
    cases = {
        "native": x,
        "latent_plus": match_norm(x + 0.2 * direction),
        "latent_minus": match_norm(x - 0.2 * direction),
    }
    if controls:
        previous = match_norm(elf.readout_x(model, states[10]))
        middle = anchor - previous
        magnitude = direction.flatten(1).norm(dim=1)
        other = middle.flatten(1).norm(dim=1).clamp_min(1e-8)
        cases.update(
            {
                "latent_0.1": match_norm(x + 0.1 * direction),
                "latent_shifted": match_norm(
                    x + 0.2 * direction.roll(x.shape[1] // 2, 1)
                ),
                "latent_previous": match_norm(
                    x + 0.2 * middle * (magnitude / other)[:, None, None]
                ),
            }
        )
    if random is not None:
        magnitude = direction.flatten(1).norm(dim=1)
        mean = direction.mean(1, keepdim=True).expand_as(x)
        cases = {"native": x, "latent_plus": cases["latent_plus"]}
        for name, other in (
            ("latent_gaussian", random),
            ("latent_sequence_mean", mean),
        ):
            size = other.flatten(1).norm(dim=1).clamp_min(1e-8)
            cases[name] = match_norm(
                x + 0.2 * other * (magnitude / size)[:, None, None]
            )
    if mean_controls:

        def matched_mean(update):
            mean = update.mean(1, keepdim=True).expand_as(x)
            late_size = direction.flatten(1).norm(dim=1)
            size = mean.flatten(1).norm(dim=1).clamp_min(1e-8)
            return mean * (late_size / size)[:, None, None]

        mean = matched_mean(direction)
        previous = anchor - match_norm(elf.readout_x(model, states[10]))
        cases = {
            "native": x,
            "latent_plus": cases["latent_plus"],
            "mean_0.1": match_norm(x + 0.1 * mean),
            "mean_0.2": match_norm(x + 0.2 * mean),
            "previous_mean": match_norm(x + 0.2 * matched_mean(previous)),
        }
    return {k: pass_model(model, v, True)[1].argmax(-1) for k, v in cases.items()}


def parameter_count(model, blocks):
    frozen = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("blocks.")
    )
    return frozen + sum(p.numel() for block in set(blocks) for p in block.parameters())


def latent_norm(value):
    return value.flatten(1).norm(dim=1)[:, None, None]


def rescale_latent(value, target):
    return value * (target / latent_norm(value).clamp_min(1e-8))


def calibrate_fixed_directions(model, device):
    rng = torch.Generator().manual_seed(FIXED_CALIBRATION_SEED)
    late_means, early_means, gains = [], [], []
    for _ in range(FIXED_CALIBRATION_COUNT // 4):
        z = elf.noise(model, 4, rng, device="cpu").to(device)
        x, _, states = pass_model(model, z, False, states=True)
        size = latent_norm(x)
        anchor = rescale_latent(elf.readout_x(model, states[11]), size)
        early = rescale_latent(elf.readout_x(model, states[10]), size)
        late_update = x - anchor
        late_means.append(F.normalize(late_update.mean(1, keepdim=True), dim=-1))
        early_means.append(F.normalize((anchor - early).mean(1, keepdim=True), dim=-1))
        gains.append(0.2 * latent_norm(late_update) / size)
    directions = [
        torch.cat(means).mean(0, keepdim=True) for means in (late_means, early_means)
    ]
    return directions, torch.cat(gains).mean()


def fixed_latents(x, calibration):
    (late, early), gain = calibration
    size = latent_norm(x)
    late_guided = x + rescale_latent(late.expand_as(x), gain * size)
    early_guided = x + rescale_latent(early.expand_as(x), gain * size)
    endpoint_mean = x.mean(1, keepdim=True)
    endpoint_guided = x + rescale_latent(endpoint_mean.expand_as(x), gain * size)
    return {
        "fixed_late": rescale_latent(late_guided, size),
        "fixed_early": rescale_latent(early_guided, size),
        "fixed_late_unprojected": late_guided,
        "fixed_budget_endpoint_mean": rescale_latent(endpoint_guided, size),
        "plain_endpoint_mean": x + 0.2 * endpoint_mean,
    }


def simplify_latent(model, x, states, rows, calibration):
    def mean(value):
        return value.mean(1, keepdim=True).expand_as(x)

    native_size = latent_norm(x)
    anchor = elf.readout_x(model, states[11])
    raw = x - anchor
    late = x - rescale_latent(anchor, native_size)
    mean_late = mean(late)
    late_size = latent_norm(late)
    budget = 0.2 * late_size
    matched_late_mean = 0.2 * rescale_latent(mean_late, late_size)
    plus_mean = x + matched_late_mean

    # Cross-sequence and endpoint-only shifts share the same perturbation budget.
    cases = {
        "native": x,
        "reference": rescale_latent(plus_mean, native_size),
        "raw_step": x + 0.2 * raw,
        "raw_mean": x + 0.2 * mean(raw),
        "raw_mean_projected": rescale_latent(x + 0.2 * mean(raw), native_size),
        "natural_late_mean": rescale_latent(x + 0.2 * mean_late, native_size),
        "equal_budget_raw_mean": rescale_latent(
            x + rescale_latent(mean(raw), budget), native_size
        ),
        "unprojected_reference": plus_mean,
        "scale_only": rescale_latent(x, latent_norm(plus_mean)),
        "endpoint_mean": rescale_latent(
            x + rescale_latent(mean(x), budget), native_size
        ),
        "other_sequence_mean": rescale_latent(
            x + rescale_latent(mean_late.roll(1, 0), budget), native_size
        ),
        "reverse_mean": rescale_latent(x - matched_late_mean, native_size),
        **fixed_latents(x, calibration),
    }
    for name, v in (
        ("anchor_over_native_norm", latent_norm(anchor) / native_size),
        ("mean_over_full_update_norm", latent_norm(mean_late) / late_size),
        (
            "unprojected_reference_over_native_norm",
            latent_norm(plus_mean) / native_size,
        ),
        ("raw_mean_over_matched_mean_norm", 0.2 * latent_norm(mean(raw)) / budget),
        ("raw_vs_matched_mean_cos", F.cosine_similarity(raw.mean(1), late.mean(1))),
        ("endpoint_vs_late_mean_cos", F.cosine_similarity(x.mean(1), late.mean(1))),
        (
            "donor_vs_own_mean_cos",
            F.cosine_similarity(late.mean(1), late.mean(1).roll(1, 0)),
        ),
        (
            "fixed_vs_own_mean_cos",
            F.cosine_similarity(late.mean(1), calibration[0][0].squeeze(1)),
        ),
    ):
        rows.setdefault(name, []).append(v.flatten().cpu().numpy())
    return {k: pass_model(model, v, True)[1].argmax(-1) for k, v in cases.items()}


@torch.inference_mode()
def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "primary",
            "controls",
            "analysis",
            "sharing",
            "width",
            "local",
            "latent",
            "simplify",
            "fixed",
        ),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=63241)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--isolate", action="store_true")
    p.add_argument("--latent-controls", action="store_true")
    p.add_argument("--latent-baselines", action="store_true")
    p.add_argument("--latent-mean", action="store_true")
    p.add_argument("--control-gain", type=float, default=0.2)
    a = p.parse_args()
    if min(a.n, a.batch, a.threads) < 1:
        raise ValueError("Sample count, batch size, and threads must be positive")
    if a.mode == "simplify" and (a.batch < 2 or a.n < 2 or a.n % a.batch == 1):
        raise ValueError("Cross-sequence controls require every batch to have 2+ items")
    if a.mode in ("simplify", "fixed") and a.seed == FIXED_CALIBRATION_SEED:
        raise ValueError("The fixed-direction calibration must use a separate seed")
    if a.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA work requires Slurm")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(elf.T5_TOK, local_files_only=True)
    model = elf.load_elf(elf.STUDENT, device=a.device)
    calibration = None
    if a.mode in ("simplify", "fixed"):
        calibration = calibrate_fixed_directions(model, a.device)
    layouts = make_layouts(model) if a.mode == "sharing" else {}
    if a.mode == "width":
        layouts = width_layouts(model)
    if a.mode == "local":
        layouts = matched_tie_layouts(model)
    sizes = {"native": parameter_count(model, model.blocks)}
    sizes.update(
        {key: parameter_count(model, blocks) for key, blocks in layouts.items()}
    )
    rows, ids = {}, {}
    rng = torch.Generator().manual_seed(a.seed)
    control_rng = torch.Generator().manual_seed(a.seed + 2000)
    depths = [0, 3, 6, 9, 10, 11, 12] if a.sparse else list(range(13))
    for start in range(0, a.n, a.batch):
        n = min(a.batch, a.n - start)
        z = elf.noise(model, n, rng, device="cpu").to(a.device)
        x, _, hs = pass_model(
            model, z, False, states=a.mode in ("analysis", "latent", "simplify")
        )
        if start == 0 and a.device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t = torch.zeros(len(x), device=x.device)
                guide = torch.full_like(t, 2.5)
                native_x, _ = model(
                    torch.cat((z, torch.zeros_like(z)), -1),
                    t,
                    self_cond_cfg_scale=guide,
                )
                _, native_logits = model(
                    torch.cat((x, torch.zeros_like(x)), -1),
                    t + 1,
                    self_cond_cfg_scale=guide,
                    decoder_step_active=True,
                )
            torch.testing.assert_close(x, native_x, rtol=0, atol=0)
            torch.testing.assert_close(
                pass_model(model, x, True)[1], native_logits, rtol=0, atol=0
            )
        if a.mode in ("primary", "controls"):
            texts = decoder_contrast(model, x, tokenizer, rows, a.mode, a.control_gain)
        elif a.mode == "latent":
            random = (
                torch.randn(x.shape, generator=control_rng).to(a.device)
                if a.latent_baselines
                else None
            )
            texts = latent_contrast(
                model, x, hs, a.latent_controls, random, a.latent_mean
            )
        elif a.mode == "simplify":
            texts = simplify_latent(model, x, hs, rows, calibration)
        elif a.mode == "fixed":
            cases = {"native": x, **fixed_latents(x, calibration)}
            texts = {
                k: pass_model(model, v, True)[1].argmax(-1) for k, v in cases.items()
            }
        else:
            _, logits, h_dec = pass_model(model, x, True, states=a.mode == "analysis")
            native = logits.argmax(-1)
            texts = {"native": native}
            keep = ordinary_positions(native, tokenizer)
            if a.mode == "analysis":
                tokens = (
                    torch.stack([elf.decode_head(model, h).argmax(-1) for h in h_dec])
                    .cpu()
                    .numpy()
                )
                analysis = commit_depth(tokens)
                histogram = np.stack(
                    [
                        np.bincount(r[mask], minlength=13)
                        for r, mask in zip(analysis, keep.cpu().numpy())
                    ]
                )
                rows.setdefault("decoder_commit_counts", []).append(histogram)
                analyze(model, hs, logits, tokenizer, rows, depths)
            else:
                for key, blocks in layouts.items():
                    shared_x, _, _ = pass_model(model, z, False, blocks=blocks)
                    shared_l = pass_model(model, shared_x, True, blocks=blocks)[1]
                    texts[key] = shared_l.argmax(-1)
                    agree = ((texts[key] == native) & keep).sum(-1) / keep.sum(
                        -1
                    ).clamp_min(1)
                    latent_error = (shared_x - x).flatten(1).norm(dim=1) / x.flatten(
                        1
                    ).norm(dim=1)
                    rows.setdefault(key, []).append(
                        torch.stack((latent_error, agree), -1).cpu().numpy()
                    )
                    if a.isolate and key.startswith("tie_"):
                        # Hold the other pass native to localize the one-block intervention.
                        denoised = pass_model(model, shared_x, True)[1].argmax(-1)
                        decoded = pass_model(model, x, True, blocks=blocks)[1].argmax(
                            -1
                        )
                        only = torch.stack(
                            [
                                ((tokens == native) & keep).sum(-1)
                                / keep.sum(-1).clamp_min(1)
                                for tokens in (denoised, decoded)
                            ],
                            -1,
                        )
                        rows.setdefault(f"{key}_single_pass_only", []).append(
                            only.cpu().numpy()
                        )
        for key, arr in texts.items():
            ids.setdefault(key, []).append(arr.cpu().numpy())
        if (start + n) % 8 == 0:
            print(a.mode, start + n, flush=True)
    ids = {key: np.concatenate(value) for key, value in ids.items()}
    np.savez_compressed(a.out / "tokens.npz", **ids)
    arrays = {key: np.concatenate(value) for key, value in rows.items()}
    with (a.out / "summary.json").open("x") as f:
        json.dump(
            {
                "mode": a.mode,
                "seed": a.seed,
                "n": a.n,
                "device": a.device,
                "depths": depths,
                "parameters": sizes,
                **(
                    {
                        "fixed_calibration": {
                            "seed": FIXED_CALIBRATION_SEED,
                            "n": FIXED_CALIBRATION_COUNT,
                            "relative_gain": calibration[1].item(),
                        }
                    }
                    if calibration is not None
                    else {}
                ),
                "metrics": {
                    key: sequence_summary(v, n_boot=1500) for key, v in arrays.items()
                },
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
