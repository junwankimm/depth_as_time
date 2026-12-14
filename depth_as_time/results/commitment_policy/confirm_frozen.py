"""Confirm the fixed 600-update freezing comparisons on the 64 unused solver sequences."""

import json

import numpy as np
import torch

from depth_as_time.sample_commitment_policy import load_arm
from depth_as_time.summarize_commitment_policy import gain, stats
from depth_as_time.train_commitment_policy import ROOT, evaluate, load_model


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model("FMLM-B-LM1B").eval().requires_grad_(False)
    folder = ROOT / "freeze_confirmation"
    folder.mkdir(exist_ok=True)
    scores = {}
    for name, tag, layout in (
        ("controls", "controls600", "independent"),
        ("independent", "cpu600", "independent"),
        ("shared", "cpu600", "shared"),
    ):
        src = ROOT / tag / f"LM1B_{layout}_s61700"
        meta = json.loads((src / "settings.json").read_text())
        networks = {k: load_arm(model, src / f"{k}_step600.pt", meta) for k in meta["counts"]}
        dest = folder / f"{name}.npz"
        evaluate(model, networks, meta["slot"], "LM1B", dest, 96, True)
        with np.load(dest) as f, np.load(src / "step600.npz") as before:
            np.testing.assert_array_equal(f["arms"], before["arms"])
            np.testing.assert_array_equal(f["scores"][:32], before["scores"])
            scores[name] = {
                k: v[:, :3] for k, v in zip(f["arms"], f["scores"][32:].transpose(1, 0, 2), strict=True)
            }
    comparisons = {}
    for rival, values in scores["controls"].items():
        comparisons["frozen_peak_minus_" + rival] = stats(gain(scores["independent"]["freeze"], values))
    for layout in ("independent", "shared"):
        comparisons[layout + "_train_minus_freeze"] = stats(
            gain(scores[layout]["train"], scores[layout]["freeze"])
        )
    result = {
        "n": 64,
        "training_seed": 61700,
        "evaluation_seed": 61453,
        "begin": 32,
        "end": 96,
        "gains": comparisons,
        "scores": {k: {arm: stats(v) for arm, v in arms.items()} for k, arms in scores.items()},
    }
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
