"""Plot held-out solver agreement under two matched allocation interventions."""

import json

import matplotlib.pyplot as plt
import numpy as np

from depth_as_time.summarize_commitment_policy import ROOT, estimate


def main():
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.8), layout="constrained")
    colors = {"peak": "#A33D1D", "next": "#246078", "first": "#62666C"}
    for col, (ds, peak, split) in enumerate((("LM1B", 6, 32), ("OWT", 4, 12))):
        top, bottom = axes[:, col]
        with np.load(ROOT / "width_sweep" / f"{ds}.npz") as f:
            solver = f["scores"][split:, :, 2]
        delta = (solver[:, 1:] - solver[:, :1]) * 100
        values = [estimate(x) for x in delta.T]
        height = np.array([v["mean"] for v in values])
        interval = np.array([v["ci95"] for v in values]).T
        top.axhline(0, color="#B2B5B8", lw=1)
        top.bar(
            np.arange(12), height, color=[colors["peak"] if s == peak else "#B4C8CE" for s in range(12)]
        )
        top.errorbar(
            np.arange(12),
            height,
            yerr=np.abs(interval - height),
            fmt="none",
            capsize=2,
            lw=1,
            color="#444444",
        )
        top.set(
            title=f"{ds}  ·  nominated block {peak}",
            xticks=range(12),
            xlabel="Block widened from 512 to 768",
        )
        bottom.set(xlabel="Width of the private GELU MLP")
        table = json.loads((ROOT / "compact_mlp" / ds / "return_by_commitment.json").read_text())[
            "metrics"
        ]["solver"]["scores"]
        widths = [64, 256, 3072]
        if ds == "OWT":
            wide = json.loads((ROOT / "compact_mlp/OWT/width1024/results.json").read_text())
            for key, score in wide["solver"]["scores"].items():
                table[f"{key}_1024"] = score
            widths.insert(2, 1024)
        for s, role, label, marker in (
            (peak, "peak", "Commitment peak", "o"),
            (peak + 1, "next", "Next block", "s"),
            (0, "first", "Block 0", "^"),
        ):
            row = [table[f"{s}_{w if w != 3072 else 'full'}"] for w in widths]
            means = 100 * np.array([v["mean"] for v in row])
            bounds = 100 * np.array([v["ci95"] for v in row]).T
            bottom.errorbar(
                widths,
                means,
                yerr=np.abs(bounds - means),
                label=label,
                marker=marker,
                ms=5,
                color=colors[role],
                capsize=2,
            )
        if ds == "LM1B":
            bottom.axhline(
                100 * table["all_trained"]["mean"],
                label="Separately trained, all shared",
                color="#444444",
                lw=1.15,
                ls=":",
            )
        bottom.set_xscale("log")
        bottom.set_xticks(widths, [str(x) if x != 3072 else "3,072\n(full)" for x in widths])
        bottom.minorticks_off()
        for ax in (top, bottom):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E6E8E9", lw=0.7)
    axes[0, 0].set_ylabel("Solver agreement gain over uniform\nwidth 512 (percentage points)")
    axes[1, 0].set_ylabel("Agreement with 128-query FLM (%)")
    axes[1, 0].legend(fontsize=8, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / ("allocation_by_width." + ext), dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
