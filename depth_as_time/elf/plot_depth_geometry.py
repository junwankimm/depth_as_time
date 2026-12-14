"""Render the ELF endpoint, noise-mixing, and decoder-scale diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#285683"
GREEN = "#218274"
ORANGE = "#b9552f"
GRAY = "#64748b"


def load_pair(directory, role):
    return [
        json.loads((directory / f"geometry_{role}_{part}.json").read_text())
        for part in ("first", "second")
    ]


def bootstrap(groups, average):
    rng = np.random.default_rng(1187)
    resampled = [x[rng.integers(0, len(x), (2500, len(x)))] for x in groups]
    center = average(np.concatenate(groups), 0)
    bounds = np.quantile(
        average(np.concatenate(resampled, axis=1), 1), [0.025, 0.975], axis=0
    )
    return center, bounds


def metric(groups, name):
    values = [np.asarray(g["metrics"][name]["per_sequence"]) for g in groups]
    return bootstrap(values, np.mean)


def mixing(groups):
    values = [
        np.asarray(g["mixing"]["error_sums_per_sequence"])[..., :-1] for g in groups
    ]

    def relative_error(rows, axis):
        total = rows.sum(axis=axis)
        return total / total[..., :1, :]

    curve, bounds = bootstrap(values, relative_error)
    return {
        key: (curve[i], bounds[:, i])
        for i, key in enumerate(groups[0]["mixing"]["error_order"])
    }


def draw(ax, xp, values, *, color, label, style="-", width=1.8):
    mean, bounds = values
    ax.fill_between(xp, *bounds, color=color, alpha=0.13, linewidth=0)
    ax.plot(xp, mean, linestyle=style, color=color, linewidth=width, label=label)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    student, teacher = (load_pair(a.results, role) for role in ("student", "teacher"))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#485363",
            "grid.color": "#e5eaf0",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
        }
    )
    d = np.arange(1, 13)
    fig, ax = plt.subplots(1, 3, figsize=(10.9, 3.15), layout="constrained")
    ax[0].set_title(
        "A   Convergence in denoiser latent space", loc="left", fontweight="bold"
    )
    teacher_progress = np.linspace(0, 1, len(teacher[0]["query_times"]))
    draw(
        ax[0],
        teacher_progress,
        metric(teacher, "rho_clean"),
        color=GREEN,
        label="Teacher, clean predictions",
    )
    draw(
        ax[0],
        d / 12,
        metric(student, "rho_native"),
        color=BLUE,
        label="Student, native head",
        width=2.6,
    )
    draw(
        ax[0],
        d / 12,
        metric(student, "rho_independent"),
        color=ORANGE,
        label="Student, fitted readout",
        style="--",
        width=1.45,
    )
    draw(
        ax[0],
        d / 12,
        metric(student, "rho_random"),
        color=GRAY,
        label="Student, random readout",
        style=":",
    )
    ax[0].set(
        xlabel="Fraction of blocks or teacher queries",
        ylabel="Normalized distance to own endpoint",
        xlim=(0, 1.02),
        ylim=(0, 1.05),
    )
    ax[0].legend(loc="lower left", frameon=False, fontsize=7.2)

    ax[1].set_title(
        "B   Explaining the intermediate latent", loc="left", fontweight="bold"
    )
    fits = mixing(student)
    ax[1].axhline(1, color="#a5aab1", linestyle=":", linewidth=1.3)
    for key, color, label, style in (
        ("signal_only", GRAY, "Scaled endpoint", ":"),
        ("signal_noise", BLUE, "Endpoint + input noise", "-"),
        ("visible_noise", GREEN, "Endpoint + visible noise", "--"),
    ):
        draw(ax[1], d[:-1], fits[key], color=color, label=label, style=style)
    ax[1].set(
        xlabel="Denoiser block",
        ylabel="Held-out error / endpoint-only error",
        xticks=(1, 3, 5, 7, 9, 11),
        ylim=(0.68, 1.025),
    )
    ax[1].legend(loc="lower right", frameon=False, fontsize=7.2)

    ax[2].set_title(
        "C   Decoder confidence and logit scale", loc="left", fontweight="bold"
    )
    ax[2].axvline(9, color="#a5aab1", linestyle=":", linewidth=1.3)
    for key, color, label, style in (
        ("decoder_entropy", BLUE, "Native logits", "-"),
        (
            "decoder_entropy_equal_sequence_logit_norm",
            GREEN,
            "Match scale per sequence",
            "--",
        ),
        ("decoder_entropy_equal_logit_norm", ORANGE, "Match scale per position", ":"),
    ):
        draw(ax[2], d, metric(student, key), color=color, label=label, style=style)
    ax[2].set(
        xlabel="Decoder block",
        ylabel="Mean token entropy (nats)",
        xlim=(6.9, 12.12),
        xticks=(7, 8, 9, 10, 11, 12),
        ylim=(0.43, 1.73),
    )
    ax[2].legend(loc="upper right", frameon=False, fontsize=7.2)
    for panel in ax:
        panel.set_axisbelow(True)
        panel.grid(axis="y")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")


if __name__ == "__main__":
    main()
