"""Plot the paired gain from knowing which solver query is requested."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "matched_clock.json").read_text())
    fig, axes = plt.subplots(
        1, 2, figsize=(8.8, 3.5), sharey=True, layout="constrained"
    )
    for ax, (cond, title) in zip(
        axes,
        [
            ("all", "All ordinary words"),
            ("transient", "Words different from both endpoints"),
        ],
        strict=True,
    ):
        for j, (key, color, label) in enumerate(
            [
                ("student", "#376781", "FMLM layer"),
                ("teacher", "#b25433", "Original FLM query"),
            ]
        ):
            x = np.arange(2) + (j - 0.5) * 0.34
            vals = [data[ds]["combined"][cond][key] for ds in ["LM1B", "OWT"]]
            y = np.array([v["mean"] for v in vals]) * 100
            ci = np.array([v["ci95"] for v in vals]).T * 100
            ax.bar(x, y, width=0.30, color=color, label=label)
            ax.errorbar(
                x, y, yerr=np.abs(ci - y), fmt="none", capsize=3, color="black", lw=1
            )
            for px, py, hi in zip(x, y, ci[1], strict=True):
                ax.text(px, hi + 0.8, f"{py:+.2f}", ha="center", fontsize=9)
        ax.set(
            xticks=[0, 1],
            xticklabels=["LM1B", "OpenWebText"],
            title=title,
            ylim=(-2, 34),
        )
        ax.axhline(0, color="#708080", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Gain over a fixed readout (pp)")
    axes[0].legend(frameon=False, loc="upper left")
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"time_query_gain.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
