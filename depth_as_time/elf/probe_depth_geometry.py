"""Reproduce the image depth-as-time measurements in continuous ELF latents."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_as_time.elf import elf_common as elf
from depth_as_time.elf.probe_pipeline import sequence_summary

TRAIN = 179
TEST = 77
TEACHER_TEST = 32
GUIDANCE = 2.5


def native_gate(model, noise, answer):
    with torch.amp.autocast(noise.device.type, dtype=torch.bfloat16):
        time = torch.zeros(len(noise), device=noise.device)
        ref, _ = model(
            torch.cat((noise, torch.zeros_like(noise)), -1),
            time,
            self_cond_cfg_scale=torch.full_like(time, GUIDANCE),
        )
    torch.testing.assert_close(ref, answer, atol=0, rtol=0)


def batches(model, count, seed, batch, device):
    rng = torch.Generator().manual_seed(seed)
    for start in range(0, count, batch):
        n = min(batch, count - start)
        yield elf.noise(model, n, rng, device="cpu").to(device)


def layer_norm(value):
    return F.layer_norm(value, (value.shape[-1],))


def endpoint_geometry(layerwise):
    endpoint = layerwise[:, -1:]
    distance = (layerwise - endpoint).norm(dim=-1)
    rho = distance / distance.amax(1, keepdim=True).clamp_min(1e-12)
    cosine = F.cosine_similarity(layerwise, endpoint, dim=-1)
    return rho, cosine


def mix_sufficients(noise, layerwise):
    signal = layerwise[:, -1]
    features = torch.stack((signal, noise.flatten(1)), dim=1)
    transposed = features.transpose(1, 2)
    return features @ transposed, layerwise @ transposed


def visible_noise_projection(model):
    raw_input = model.self_cond_proj.weight[:, : model.text_encoder_dim]
    bottleneck = model.text_proj.proj1.weight @ raw_input
    _, singular, right = torch.linalg.svd(bottleneck, full_matrices=False)
    cutoff = singular[0] * max(bottleneck.shape) * torch.finfo(bottleneck.dtype).eps
    basis = right[singular > cutoff]
    return basis.T @ basis, len(basis)


def fit_probes(model, args, visible):
    grams, crosses = [], []
    normal, rhs = 0.0, 0.0
    for i, noise in enumerate(
        batches(model, TRAIN, args.seed, args.batch, args.device)
    ):
        endpoint, hidden = elf.one_step(model, noise, GUIDANCE, return_hidden=True)
        if i == 0 and args.device == "cuda":
            native_gate(model, noise, endpoint)
        predictions = torch.stack(
            [elf.readout_x(model, h).flatten(1) for h in hidden[1:]], 1
        )
        gram, cross = zip(
            *(mix_sufficients(z, predictions) for z in (noise, noise @ visible))
        )
        grams.append(torch.stack(gram).double().sum(1).cpu().numpy())
        crosses.append(torch.stack(cross).double().sum(1).cpu().numpy())

        # A single readout sees only final-layer inputs during fitting.
        value = layer_norm(hidden[-1]).flatten(0, 1)
        value = torch.cat((value, torch.ones_like(value[:, :1])), dim=-1)
        normal = normal + (value.T @ value).double()
        rhs = rhs + (value.T @ endpoint.flatten(0, 1)).double()
    gram, cross = np.sum(grams, axis=0), np.sum(crosses, axis=0)
    mixed, projected = np.linalg.solve(gram, cross.swapaxes(-1, -2)).swapaxes(-1, -2)
    signal_only = cross[0, :, 0] / gram[0, 0, 0]
    normal.diagonal()[:-1].add_(normal.diagonal()[:-1].mean() * 1e-4)
    weight = torch.linalg.solve(normal, rhs).float()
    rng = torch.Generator().manual_seed(args.seed + 1729)
    random = torch.randn(weight[:-1].shape, generator=rng).to(args.device)
    random *= weight[:-1].std() / random.std()
    return mixed, projected, signal_only, weight, random


def mixing_errors(noise, predictions, mixed, signal_only, visible_noise, projected):
    feature = torch.stack((predictions[:, -1], noise.flatten(1)), dim=1)
    mixed = torch.as_tensor(mixed, dtype=feature.dtype, device=feature.device)
    signal_only = torch.as_tensor(
        signal_only, dtype=feature.dtype, device=feature.device
    )
    both = mixed @ feature
    signal = signal_only[None, :, None] * feature[:, :1]
    shuffled = mixed @ torch.stack((feature[:, 0], feature[:, 1].roll(1, 0)), dim=1)
    pair_visible = torch.stack((feature[:, 0], visible_noise.flatten(1)), dim=1)
    visible_fit = (
        torch.as_tensor(projected, dtype=feature.dtype, device=feature.device)
        @ pair_visible
    )
    return torch.stack(
        [
            (predictions - v).square().sum(-1)
            for v in (feature[:, :1], both, signal, shuffled, visible_fit)
        ],
        1,
    )


def decoder_entropy(model, endpoint):
    timestep = torch.ones(len(endpoint), device=endpoint.device)
    _, logits, hidden = elf.run_blocks(
        model,
        torch.cat((endpoint, torch.zeros_like(endpoint)), -1),
        timestep,
        torch.full_like(timestep, GUIDANCE),
        decode=True,
    )
    centered = logits - logits.mean(-1, keepdim=True)
    final_size = centered.norm(dim=-1, keepdim=True)
    final_ids = logits.argmax(-1)

    def entropy(values):
        lp = values.log_softmax(-1)
        return -(lp * lp.exp()).sum(-1).mean(1)

    raw, rescaled, sequence_rescaled, agree = [], [], [], []
    for i, h in enumerate(hidden[1:], start=1):
        pred = logits if i == len(hidden) - 1 else elf.decode_head(model, h)
        center = pred - pred.mean(-1, keepdim=True)
        size = center.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        equal_size = center * (final_size / size)
        same_sequence_size = center * (
            final_size.norm(dim=1, keepdim=True) / size.norm(dim=1, keepdim=True)
        )
        raw.append(entropy(pred))
        rescaled.append(entropy(equal_size))
        sequence_rescaled.append(entropy(same_sequence_size))
        agree.append((pred.argmax(-1) == final_ids).float().mean(1))
    return (
        torch.stack(values, 1) for values in (raw, rescaled, sequence_rescaled, agree)
    )


def collect_student(model, args):
    visible, visible_rank = visible_noise_projection(model)
    mixed, projected, signal, learned, random = fit_probes(model, args, visible)
    rows = {}

    def record(name, value):
        rows.setdefault(name, []).append(value.detach().cpu().numpy())

    for noise in batches(model, TEST, args.seed + 1, args.batch, args.device):
        endpoint, hidden = elf.one_step(model, noise, GUIDANCE, return_hidden=True)
        normed = [layer_norm(h) for h in hidden[1:]]
        native = torch.stack(
            [elf.readout_x(model, h).flatten(1) for h in hidden[1:]], 1
        )
        trained = torch.stack(
            [(h @ learned[:-1] + learned[-1]).flatten(1) for h in normed], 1
        )
        untrained = torch.stack([(h @ random).flatten(1) for h in normed], 1)
        for name, value in (
            ("native", native),
            ("independent", trained),
            ("random", untrained),
        ):
            rho, cosine = endpoint_geometry(value)
            record(f"rho_{name}", rho)
            record(f"cosine_{name}", cosine)
        record(
            "native_over_endpoint_norm",
            native.norm(dim=-1) / endpoint.flatten(1).norm(dim=-1)[:, None],
        )
        record(
            "independent_final_relative_error",
            (trained[:, -1] - native[:, -1]).norm(dim=-1) / native[:, -1].norm(dim=-1),
        )
        record(
            "mixing_error",
            mixing_errors(noise, native, mixed, signal, noise @ visible, projected),
        )
        for name, value in zip(
            (
                "decoder_entropy",
                "decoder_entropy_equal_logit_norm",
                "decoder_entropy_equal_sequence_logit_norm",
                "decoder_agreement",
            ),
            decoder_entropy(model, endpoint),
        ):
            record(name, value)
    arrays = {key: np.concatenate(value) for key, value in rows.items()}
    error = arrays.pop("mixing_error")
    total = error.sum(axis=0, dtype=np.float64)[:, :-1]
    draws = np.random.default_rng(5637).integers(0, len(error), (3000, len(error)))
    boot = error[draws].sum(axis=1, dtype=np.float64)[:, :, :-1]
    return {
        "metrics": {
            key: sequence_summary(value, n_boot=1500) for key, value in arrays.items()
        },
        "mixing": {
            "signal_coeff": mixed[:, 0].tolist(),
            "noise_coeff": mixed[:, 1].tolist(),
            "visible_noise_coeff": projected[:, 1].tolist(),
            "visible_noise_rank": visible_rank,
            "signal_only_coeff": signal.tolist(),
            "error_order": [
                "endpoint_only",
                "signal_noise",
                "signal_only",
                "shuffled_noise",
                "visible_noise",
            ],
            "normalized_error": (total / total[:1]).tolist(),
            "interval": np.quantile(
                boot / boot[:, :1], [0.025, 0.975], axis=0
            ).tolist(),
            "error_sums_per_sequence": error.tolist(),
        },
        "train_count": TRAIN,
        "test_count": TEST,
    }


def collect_teacher(model, args):
    times = elf.pd_grid(model.cfg, quantile=True)
    rho, cos, state_rho, terminal_error = [], [], [], []
    for noise in batches(model, TEACHER_TEST, args.seed + 1, args.batch, args.device):
        endpoint, trajectory = elf.pd_ruler(model, noise, times, GUIDANCE)
        clean = torch.stack([x.flatten(1) for _, _, x in trajectory], 1)
        states = torch.stack(
            [*(z.flatten(1) for _, z, _ in trajectory), endpoint.flatten(1)], 1
        )
        distance, alignment = endpoint_geometry(clean)
        rho.append(distance.cpu().numpy())
        cos.append(alignment.cpu().numpy())
        state_rho.append(endpoint_geometry(states)[0].cpu().numpy())
        terminal_error.append(
            ((clean[:, -1] - states[:, -1]).norm(dim=-1) / states[:, -1].norm(dim=-1))
            .cpu()
            .numpy()
        )
    return {
        "query_times": times[:-1],
        "state_times": times,
        "metrics": {
            "rho_clean": sequence_summary(np.concatenate(rho), n_boot=1500),
            "cosine_clean": sequence_summary(np.concatenate(cos), n_boot=1500),
            "rho_integrated_state": sequence_summary(
                np.concatenate(state_rho), n_boot=1500
            ),
            "last_prediction_vs_integrated_relative_error": sequence_summary(
                np.concatenate(terminal_error), n_boot=1500
            ),
        },
        "test_count": TEACHER_TEST,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("student", "teacher"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=5)
    args = parser.parse_args()
    if args.batch < 2 or (args.mode == "student" and TEST % args.batch == 1):
        parser.error(
            "the mismatched-noise comparison needs at least two samples in every batch"
        )
    if args.device == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA work requires Slurm")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    # Match the same per-batch CPU noise draws for teacher and student.
    model_path = elf.STUDENT if args.mode == "student" else elf.TEACHER
    model = elf.load_elf(model_path, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = (
        collect_student(model, args)
        if args.mode == "student"
        else collect_teacher(model, args)
    )
    with args.out.open("x") as stream:
        json.dump(
            {"mode": args.mode, "seed": args.seed, "path": model_path, **result},
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
