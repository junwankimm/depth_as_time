"""Recalculate reported hard decisions from the saved full-vocabulary winners."""

import json
from pathlib import Path

import numpy as np

from depth_as_time.pronoun_edit import SHAM, vocab

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text())


def check_mean(data, event):
    assert data["n"] == len(event)
    np.testing.assert_allclose(data["mean"], np.mean(event), atol=1e-12)


def check(ds):
    ids = vocab(ds)
    summary = load(f"{ds}_summary.json")
    for seed, split in [(61453, "calibration"), (62117, "replication")]:
        cases = load(f"{ds}_{seed}_cases.json")
        contexts = load(f"{ds}_{seed}_contexts.json")
        valid = np.array([not c["possible_subword_suffix"] for c in contexts])
        with np.load(ROOT / f"{ds}_{seed}_shard0of1.npz") as f:
            pred = f["edited_ids"]
            np.testing.assert_array_equal(f["seq"], [c["seq"] for c in cases])
            for i, action in enumerate(f["actions"]):
                row = summary[split]["actions"][action]
                for side in [0, 1]:
                    targets = [
                        SHAM[c["subject"]]
                        if side
                        else ("he" if c["subject"] in ("they", "we") else "they")
                        for c in cases
                    ]
                    subject = pred[:, i, side, 0] == [ids[w] for w in targets]
                    verb = pred[:, i, side, 1] == [ids[c["alt"]] for c in cases]
                    prefix = "sham_" if side else ""
                    check_mean(row[prefix + "subject"], subject[valid])
                    check_mean(row[prefix + "verb"], verb[valid])
                    if side == 0:
                        check_mean(row["joint"], (subject & verb)[valid])
                    if action == "output":
                        assert all(
                            pred[k, i, side, 1] == ids[c["verb"]]
                            for k, c in enumerate(cases)
                        )
    cases = load(f"{ds}_revision_62119_cases.json")
    desired = np.asarray([ids[c["wanted"]] for c in cases])
    old = np.asarray([ids[c["verb"]] for c in cases])
    report = load(f"{ds}_revision_62119.json")["all"]
    with np.load(ROOT / f"{ds}_revision_62119.npz") as f:
        for i, action in enumerate(f["actions"]):
            raw = f["scores"][:, i]
            assert (raw[:, 6] != old).all()
            check_mean(report["scores"][action]["replacement"], raw[:, 6] == desired)
            check_mean(report["scores"][action]["unconstrained"], raw[:, 5] == desired)
    for seed in (62119, 62127):
        report = load(f"{ds}_ambiguous_{seed}.json")["all"]
        cases = load(f"{ds}_ambiguous_{seed}_cases.json")
        with np.load(ROOT / f"{ds}_ambiguous_{seed}.npz") as f:
            src, dst, sham, old, alt = f["labels"].T
            np.testing.assert_array_equal(alt, [ids[c["alt"]] for c in cases])
            raw = f["scores"]
            base_verb = raw[:, 0, 1] == old
            base_sub = raw[:, 0, 0] == src
            for i, arm in enumerate(f["actions"]):
                success = raw[:, i, 1] == alt
                sub = raw[:, i, 0] == (
                    sham if arm == "sham" else src if arm == "neutral" else dst
                )
                checks = report["arms"][arm]
                check_mean(checks["opposite_verb"], success)
                check_mean(checks["two_world_verb"], base_verb & success)
                check_mean(
                    checks["two_world_joint"], base_verb & success & base_sub & sub
                )
    with np.load(ROOT / f"{ds}_single_62131.npz") as f:
        cols = {name: v for name, v in zip(f["columns"], f["rows"].T, strict=True)}
    rep = load(f"{ds}_single_62131.json")
    own = cols["midpoint_only_verb"] == cols["old"]
    opposite = own & (cols["opposite_verb"] == cols["alt"])
    same = own & (cols["same_number_verb"] == cols["alt"])
    native = cols["native_opposite_verb"] == cols["alt"]
    strict = (
        opposite
        & (cols["midpoint_only_subject"] == cols["source"])
        & (cols["opposite_subject"] == cols["target"])
    )
    assert len(cols["seq"]) == len(set(cols["seq"]))
    for name, event in [
        ("two_world", opposite),
        ("both_subjects_and_verbs", strict),
        ("native", native),
        ("same_number", same),
        ("minus_native", opposite.astype(int) - native),
        ("minus_sham", opposite.astype(int) - same),
        (
            "both_worlds_isolated",
            strict
            & (cols["opposite_outside"] == 0)
            & (cols["midpoint_only_outside"] == 0),
        ),
    ]:
        check_mean(rep[name], event)
    print(
        ds,
        "all native, constrained, midpoint, and single late intervention counts verified",
    )


if __name__ == "__main__":
    for dataset in ("LM1B", "OWT"):
        check(dataset)
