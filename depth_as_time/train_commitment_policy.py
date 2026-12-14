"""Paired from-scratch fits with the commitment MLP either frozen or trainable."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from depth_as_time.collect_referee_control import BASE, MODELS, load_model
from depth_as_time.component_share import (
    ComponentShared,
    combine_losses,
    parameter_counts,
    task_condition,
)

ROOT = BASE / "results/commitment_policy"


def forward_blocks(model, start, rotary, condition, custom):
    states = []
    h = start
    with torch.autocast(start.device.type, dtype=torch.bfloat16):
        for block in model.blocks:
            h = block(h, rotary, c=condition, use_jvp_attn=custom)
            states.append(h)
        raw = model.output_layer(h, condition).float()
    return (30 * torch.tanh(raw / 30)).log_softmax(-1), states


def new_model(teacher, layout, slot, donor, batch):
    wrapper = ComponentShared(
        teacher, variant="all" if slot is None else f"anchor{slot}", donor=donor, fold_batch_size=batch
    )
    if layout == "independent":
        for source, block in zip(teacher.blocks, wrapper.backbone.blocks):
            block.attn_qkv = copy.deepcopy(source.attn_qkv).requires_grad_(True)
            block.attn_out = copy.deepcopy(source.attn_out).requires_grad_(True)
    return wrapper


def save_json(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train_step(model, opt, inputs, target, hidden, target_norm, custom):
    opt.zero_grad(set_to_none=True)
    logp, hs = forward_blocks(model, *inputs, custom)
    kl = (target.exp() * (target - logp)).sum(-1).mean()
    hint = sum(
        ((h.float() - t.float()).square().sum((-1, -2)) / n).mean()
        for h, t, n in zip(hs, hidden, target_norm)
    ) / len(hs)
    loss = combine_losses(hint, kl)
    if not torch.isfinite(loss):
        raise ValueError("non-finite objective")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True)
    opt.step()
    return float(kl.detach()), float(hint.detach())


@torch.no_grad()
def evaluate(teacher, models, slot, ds, output, n, custom):
    name = "LM1B_fresh128_cpu_61453" if ds == "LM1B" else "OWT_fresh128_cpu_assembled"
    with np.load(BASE / "results/referee_development" / (name + ".npz")) as f:
        native = f["s_tokens"][:n, -1]
        solver = f["t_tokens"][:n, -1]
        seed = int(f["seed"])
        assert f["cross_steps"][-1] == 127 and len(solver) == n
    g = torch.Generator().manual_seed(seed)
    rows = []
    device = next(teacher.parameters()).device
    condition = task_condition(teacher)
    arms = [*models] + (["reset"] if "train" in models else [])
    for ref, truth in zip(native, solver):
        z = torch.randn(1, teacher.config.model.length, teacher.vocab_size, generator=g).to(device)
        start = teacher.vocab_embed(z)
        inputs = (start, teacher.rotary_emb(start), condition)
        base, _ = forward_blocks(teacher, *inputs, custom)
        target = base.argmax(-1)[0].cpu().numpy()
        if custom:
            np.testing.assert_array_equal(target, ref)
        scores = []
        for regime in arms:
            network = models["train" if regime == "reset" else regime].backbone
            block = network.blocks[slot]
            own = block.mlp
            try:
                if regime == "reset":
                    block.mlp = teacher.blocks[slot].mlp
                lp, _ = forward_blocks(network, *inputs, custom)
            finally:
                block.mlp = own
            token = lp.argmax(-1)[0].cpu().numpy()
            scores.append(
                [
                    float((base.exp() * (base - lp)).sum(-1).mean()),
                    np.mean(token == target),
                    np.mean(token == truth),
                    np.mean(token == ref),
                ]
            )
        rows.append(scores)
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        scores=rows,
        arms=arms,
        metrics=["KL", "native", "solver", "cpu_native"],
        reference_seed=seed,
    )
    temp.replace(output)


def selected_slot(ds, selection=None):
    from depth_as_time.select_commitment_slot import SPECIAL_IDS, nominate

    path = selection if selection is not None else ROOT / f"selector_{ds}_61721.json"
    report = json.loads(path.read_text())
    if report.get("special_ids_excluded") != list(SPECIAL_IDS[ds]):
        raise ValueError("Selector and training dataset use different special-token IDs")
    if "sampling" in report:
        sampling = report["sampling"]
        if Path(sampling["model_dir"]).resolve() != (MODELS / ("FMLM-B-" + ds)).resolve() or sampling[
            "query"
        ] != [0, 1]:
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


def run(
    ds, layout, steps, batch, n, seed, device, tag, controls=False, resume_from=None, selection=None
):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    custom = device.type == "cpu"
    if custom:
        teacher = load_model("FMLM-B-" + ds)
    else:
        from depth_as_time import lens

        teacher = lens.load_backbone("FMLM-B-" + ds, str(device))
    teacher = teacher.eval().requires_grad_(False)
    slot = selected_slot(ds, selection)
    donor = 5 if ds == "LM1B" else 3
    folder = ROOT / tag / f"{ds}_{layout}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": ds,
        "layout": layout,
        "seed": seed,
        "slot": slot,
        "donor": donor,
        "batch": batch,
        "n": n,
        "steps": steps,
        "device": device.type,
        "lr": 0.0001,
        "torch": str(torch.__version__),
    }
    if controls:
        if slot + 1 >= len(teacher.blocks):
            raise ValueError("A successor is required for this control")
        models = {
            "successor": new_model(teacher, layout, slot + 1, donor, batch),
            "all_shared": new_model(teacher, layout, None, donor, batch),
        }
        frozen_slot, frozen_key = slot + 1, "successor"
    else:
        models = {"train": new_model(teacher, layout, slot, donor, batch)}
        models["freeze"] = copy.deepcopy(models["train"])
        frozen_slot, frozen_key = slot, "freeze"
    models[frozen_key].backbone.blocks[frozen_slot].mlp.requires_grad_(False)
    counts = {k: parameter_counts(v) for k, v in models.items()}
    n_private = sum(v.numel() for v in teacher.blocks[slot].mlp.parameters())
    if controls:
        assert counts["successor"]["trainable"] == counts["all_shared"]["trainable"]
        assert counts["successor"]["whole_model"] - counts["all_shared"]["whole_model"] == n_private
    else:
        assert counts["train"]["whole_model"] == counts["freeze"]["whole_model"]
        assert counts["train"]["trainable"] - counts["freeze"]["trainable"] == n_private
    meta.update(counts=counts, private_parameters=n_private)
    meta_path = folder / "settings.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise ValueError(f"mismatched existing run {folder}")
    save_json(meta_path, meta)
    if (folder / "finished.json").exists():
        return
    generators = torch.Generator(device=device).manual_seed(seed)
    opts = {
        k: torch.optim.Adam([p for p in v.parameters() if p.requires_grad], lr=0.0001)
        for k, v in models.items()
    }
    condition = task_condition(teacher, batch)
    path = folder / "resume.pt"
    first = 0
    resume = path if path.is_file() else resume_from
    if resume is not None:
        ck = torch.load(resume, map_location=device, weights_only=False)
        expected = dict(meta)
        if resume != path:
            expected["steps"] = ck["meta"]["steps"]
            assert ck["step"] < expected["steps"] < steps
        assert ck["meta"] == expected
        for k, model in models.items():
            params = dict(model.named_parameters())
            with torch.no_grad():
                for key, t in ck["weights"][k].items():
                    params[key].copy_(t)
            opts[k].load_state_dict(ck["opts"][k])
        generators.set_state(ck["rng"].cpu())
        first = ck["step"]
    milestones = {min(24, steps), steps}
    if steps > 96:
        milestones.add(96)
        milestones.add(min(300, steps))
    start_run = time.monotonic()
    for step in range(first + 1, steps + 1):
        with torch.no_grad():
            z = torch.randn(
                batch,
                teacher.config.model.length,
                teacher.vocab_size,
                device=device,
                generator=generators,
            )
            start = teacher.vocab_embed(z)
            inputs = (start, teacher.rotary_emb(start), condition)
            target, hidden = forward_blocks(teacher, *inputs, custom)
            norms = [h.float().square().sum((-1, -2)).clamp_min(1e-12) for h in hidden]
        stats = {
            k: train_step(v.backbone, opts[k], inputs, target, hidden, norms, custom)
            for k, v in models.items()
        }
        if step == 1 and not controls:
            np.testing.assert_allclose(stats["train"], stats["freeze"], atol=1e-6)
        if step == 1 or step % 12 == 0:
            print(ds, layout, step, stats, round(time.monotonic() - start_run, 1), flush=True)
        if step in milestones:
            assert all(
                torch.equal(a, b)
                for a, b in zip(
                    teacher.blocks[frozen_slot].mlp.parameters(),
                    models[frozen_key].backbone.blocks[frozen_slot].mlp.parameters(),
                )
            )
            evaluate(teacher, models, slot, ds, folder / f"step{step}.npz", n, custom)
            if step != steps:
                weights = {
                    k: {name: p.detach() for name, p in m.named_parameters() if p.requires_grad}
                    for k, m in models.items()
                }
                temp = path.with_suffix(".tmp.pt")
                torch.save(
                    {
                        "weights": weights,
                        "opts": {k: o.state_dict() for k, o in opts.items()},
                        "rng": generators.get_state(),
                        "step": step,
                        "meta": meta,
                    },
                    temp,
                )
                temp.replace(path)
    ratio = None
    if not controls:
        ratio = (
            sum(
                (p.detach() - q).square().sum().item()
                for p, q in zip(
                    models["train"].backbone.blocks[slot].mlp.parameters(),
                    teacher.blocks[slot].mlp.parameters(),
                )
            )
            / sum(q.square().sum().item() for q in teacher.blocks[slot].mlp.parameters())
        ) ** 0.5
    for key, model in models.items():
        dest = folder / f"{key}_step{steps}.pt"
        temp = dest.with_suffix(".tmp.pt")
        torch.save(
            {
                "step": steps,
                "metadata": meta,
                "arm": key,
                "trainable": {
                    k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad
                },
            },
            temp,
        )
        temp.replace(dest)
    save_json(folder / "finished.json", {"step": steps, "relative_private_weight_change": ratio})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["LM1B", "OWT"], default="LM1B")
    parser.add_argument("--layout", choices=["shared", "independent"], default="shared")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=61700)
    parser.add_argument("--tag", default="cpu96")
    parser.add_argument("--slurm-grid", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument(
        "--selector", type=Path, help="Native-only selector report from the same release"
    )
    parser.add_argument("--resume-from", type=Path)
    a = parser.parse_args()
    if a.slurm_grid:
        rank = int(os.environ["SLURM_PROCID"])
        assert int(os.environ["SLURM_NTASKS"]) == 4 and torch.cuda.device_count() == 1
        ds, layout = [(d, l) for d in ("LM1B", "OWT") for l in ("shared", "independent")][rank]
        run(
            ds,
            layout,
            a.steps,
            8 if ds == "LM1B" else 2,
            96 if ds == "LM1B" else 48,
            a.seed,
            torch.device("cuda"),
            a.tag,
            a.controls,
            a.resume_from,
            a.selector,
        )
    else:
        run(
            a.dataset,
            a.layout,
            a.steps,
            a.batch,
            a.n or (32 if a.dataset == "LM1B" else 12),
            a.seed,
            torch.device("cpu"),
            a.tag,
            a.controls,
            a.resume_from,
            a.selector,
        )
