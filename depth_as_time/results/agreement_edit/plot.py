"""Plot paired editing outcomes for the fresh streams on each corpus."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def errorbar(ax, x, rows, color, label, marker):
    values = np.array([r["mean"] for r in rows]) * 100
    ci = np.array([r["ci95"] for r in rows]).T * 100
    ax.errorbar(
        x,
        values,
        yerr=np.abs(ci - values),
        color=color,
        marker=marker,
        capsize=3,
        ms=5,
        label=label,
        lw=1.7,
    )


def main():
    fig, axes = plt.subplots(
        2, 2, figsize=(8.2, 6.7), layout="constrained", sharey="row"
    )
    for col, ds in enumerate(("LM1B", "OWT")):
        data = json.loads((ROOT / f"{ds}_summary.json").read_text())["replication"]
        rows = [data["actions"][k] for k in ("input", "d3", "d6", "d9", "output")]
        ax = axes[0, col]
        for stat, color, label, m in [
            ("subject", "#216677", "Requested pronoun", "o"),
            ("joint", "#b04727", "Pronoun and agreeing verb", "s"),
        ]:
            errorbar(ax, [0, 3, 6, 9, 12], [r[stat] for r in rows], color, label, m)
        ax.set(
            title=f"{ds}  ·  {data['n']} natural pairs",
            xticks=[0, 3, 6, 9, 12],
            xlabel="Completed blocks before the subject edit",
            ylim=(-4, 104),
        )
        tab = json.loads((ROOT / f"{ds}_single_62131.json").read_text())
        n = tab["native"]["n"]
        ax = axes[1, col]
        for i, (stat, color) in enumerate(
            [
                (tab["native"], "#688f9c"),
                (tab["same_number"], "#c4b49e"),
                (tab["two_world"], "#b04727"),
            ]
        ):
            mean = stat["mean"] * 100
            ax.bar(i, mean, color=color, width=0.58)
            ax.errorbar(
                i,
                mean,
                yerr=np.abs(100 * (np.array(stat["ci95"])[:, None] - stat["mean"])),
                fmt="none",
                capsize=3,
                color="#333333",
            )
            ax.text(
                i,
                stat["ci95"][1] * 100 + 2.5,
                f"{round(n * stat['mean'])}/{n}",
                ha="center",
                fontsize=8,
            )
        ax.set(
            title=f"Intervention at depth 9  ·  {n} pairs",
            xticks=range(3),
            xticklabels=[
                "Native verb\nnumber edit",
                "Midpoint verb\nsame number",
                "Midpoint verb\nnumber edit",
            ],
            ylim=(0, 105),
        )
        for one in axes[:, col]:
            one.spines[["top", "right"]].set_visible(False)
            one.set_axisbelow(True)
            one.grid(axis="y", lw=0.6, color="#e4e6e8")
    axes[0, 0].set_ylabel("Unconstrained success (%)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1, 0].set_ylabel("Both subject conditions yield\nthe corresponding verb (%)")
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"edit_by_depth.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
