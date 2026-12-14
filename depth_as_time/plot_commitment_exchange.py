"""Draw the solver-fidelity, reset and solver-timing contrasts from saved estimates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results/commitment_exchange"
DATASETS = (("LM1B", 6, "#007175", "o"), ("OWT", 4, "#ad4f21", "s"))


def read(ds, name):
    return json.loads((OUT / f"{ds}_{name}.json").read_text())


def point(axis, x, estimate, color, marker, label=None, scale=100):
    value = scale * estimate["mean"]
    low, high = scale * np.asarray(estimate["ci"])
    axis.errorbar(
        x,
        value,
        yerr=[[value - low], [high - value]],
        linestyle="none",
        marker=marker,
        markersize=6.5,
        color=color,
        elinewidth=1.7,
        capsize=3.5,
        label=label,
        zorder=5,
    )


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    titles = [
        "Which MLP to keep?",
        "What does resetting the MLP cost?",
        "Does actual solver time add signal?",
    ]
    captions = [
        "Peak advantage in FLM agreement (pp)",
        "FLM agreement lost after reset (pp)",
        "Peak advantage per 4 solver queries (pp)",
    ]
    ticks = [
        ("vs. block 0", "vs. next block"),
        ("Shared\nattention", "Independent\nattention"),
        ("Marginal", "Matched¹"),
    ]
    for axis, title, caption, labels in zip(axes, titles, captions, ticks):
        axis.set_title(title, loc="left", fontsize=11, pad=11, weight="bold")
        axis.set_ylabel(caption, fontsize=9)
        axis.set_xticks([0, 1], labels, fontsize=9)
        axis.set_xlim(-0.38, 1.38)
        axis.axhline(0, color="#748089", lw=0.8)
        axis.grid(axis="y", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, labelsize=9)
    for i, (ds, slot, color, marker) in enumerate(DATASETS):
        delta = read(ds, "trained")["deltas"]["teacher"]
        reset = read(ds, "cross_layout")["teacher"][str(slot)]["own_minus_reset"]
        timing = read(ds, "teacher_timing")
        offset = -0.105 if i == 0 else 0.105
        for j, other in enumerate([0, slot + 1]):
            point(axes[0], j + offset, delta[str(other)]["full"], color, marker, ds if j == 0 else None)
        for j, name in enumerate(["shared_attention", "independent_attention"]):
            point(axes[1], j + offset, reset[name], color, marker)
        for j, name in enumerate(["marginal", "stratified"]):
            point(axes[2], j + offset, timing[name]["advantage"], color, marker, scale=100 / 8)
    axes[0].set_ylim(-0.4, 6.3)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1),
        fontsize=10,
    )
    fig.subplots_adjust(top=0.78, bottom=0.26, left=0.055, right=0.99, wspace=0.37)
    fig.text(
        0.055,
        0.035,
        "Intervals account for whole sequences.  ¹ Exact final token ID, native commitment depth and confidence quintile.",
        fontsize=9,
        color="#414952",
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"solver_allocation.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
