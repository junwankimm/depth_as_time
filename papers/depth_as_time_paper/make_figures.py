"""Rebuild the paper's vector figures from archived experiment outputs."""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "depth_as_time/results"
BLUE, ORANGE, SLATE, GRID = "#245d77", "#b94b27", "#66717f", "#d9dfe4"
CLEAN = {"LM1B": [0, 100, 101, 102, 103], "OWT": [50256]}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "axes.labelcolor": "#1c2730",
        "text.color": "#1c2730",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#85909a",
        "axes.linewidth": 0.58,
        "xtick.major.size": 2.8,
        "ytick.major.size": 0,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def load(path):
    return json.loads((RESULTS / path).read_text())


def finish(fig, filename):
    fig.savefig(HERE / "figures" / (filename + ".pdf"))
    plt.close(fig)


def base(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)


def reference_distance(values):
    """Normalize each trajectory by its own maximum over displayed readouts."""
    maximum = values.max(axis=1)
    return values[maximum > 0] / maximum[maximum > 0, None]


def trajectory_curves():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.60), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.30, top=0.77, wspace=0.17)
    for ax, path, title in zip(
        axes, ["onestep", "owt/onestep"], ["LM1B", "OpenWebText"], strict=True
    ):
        with np.load(RESULTS / path / "stats.npz") as f:
            for key, color, marker, label in [
                ("s_l2", BLUE, "o", "FMLM depth"),
                ("t_l2", ORANGE, None, "FLM solver step"),
            ]:
                rho = reference_distance(f[key])
                mean = rho.mean(0)
                rng = np.random.default_rng(24601)
                ids = rng.integers(len(rho), size=(2000, len(rho)))
                low, high = np.quantile(rho[ids].mean(1), [0.025, 0.975], axis=0)
                x = np.linspace(0, 1, len(mean))
                ax.fill_between(x, low, high, color=color, alpha=0.17, linewidth=0)
                ax.plot(
                    x, mean, color=color, marker=marker, lw=1.35, ms=2.75, label=label
                )
        base(ax)
        ax.set(
            title=title,
            xlabel="Normalized depth or solver index",
            xlim=(-0.008, 1.01),
            ylim=(-0.035, 1.06),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            xticklabels=["0", ".25", ".50", ".75", "1"],
            yticks=[0, 0.25, 0.5, 0.75, 1],
        )
    axes[0].set_ylabel("Remaining distance \u03c1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.015)
    )
    finish(fig, "trajectory_curves")


def sample_and_readout():
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.66), width_ratios=(1.72, 1))
    fig.subplots_adjust(left=0.017, right=0.98, bottom=0.23, top=0.83, wspace=0.29)
    archive = load("onestep/text.json")
    rows = [(f"d={d}", archive["student"][d][1], BLUE) for d in [0, 6, 7, 12]]
    rows.extend((f"q={q}", archive["teacher"][str(q)][1], ORANGE) for q in [0, 16, 127])
    a.set_axis_off()
    a.set_title("(a) One LM1B sample at matched noise", loc="left")
    for k, (stage, line, color) in enumerate(rows):
        y = 0.93 - 0.132 * k
        if k == 4:
            a.plot(
                [0, 1],
                [y + 0.069, y + 0.069],
                transform=a.transAxes,
                color=GRID,
                lw=0.6,
            )
        a.text(
            0,
            y,
            stage,
            transform=a.transAxes,
            color=color,
            fontsize=6.9,
            fontweight="bold",
        )
        view = textwrap.shorten(line, width=42, placeholder="…")
        a.text(
            0.142,
            y,
            view,
            transform=a.transAxes,
            fontsize=6.5,
            family="DejaVu Sans Mono",
        )
    with np.load(RESULTS / "onestep/stats.npz") as f:
        for key, color, style, label in [
            ("s_agree", BLUE, "-", "Native head"),
            ("c_ridge_agree", "#387d68", "--", "Final-trained head"),
            ("c_rand_agree", SLATE, ":", "Random head"),
        ]:
            # The final-trained head used the first 16 sequences. Use the remaining 240 for all arms.
            y = 100 * f[key][16:].mean(0)
            b.plot(np.arange(13), y, color=color, ls=style, lw=1.28, label=label)
    base(b)
    b.set(
        title="(b) Vocabulary-head controls",
        xlabel="Blocks completed",
        ylabel="Own-final agreement (%)",
        xticks=[0, 3, 6, 9, 12],
        yticks=[0, 25, 50, 75, 100],
        ylim=(0, 106),
        xlim=(0, 12),
    )
    b.legend(loc="upper left", fontsize=6.5, handlelength=1.45, borderaxespad=0.18)
    finish(fig, "sample_and_readout")


def shorten_horizon():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.68))
    fig.subplots_adjust(left=0.104, right=0.98, bottom=0.26, top=0.76, wspace=0.32)
    handles = []
    for path, corpus, marker in [
        ("multistep", "LM1B", "o"),
        ("owt/multistep", "OpenWebText", "s"),
    ]:
        with np.load(RESULTS / path / "stats.npz") as f:
            for tau, color in [("0.10", ORANGE), ("1.00", BLUE)]:
                for ax, metric in zip(axes, ["ent", "nll_clean"], strict=True):
                    x = np.arange(13)
                    y = f[f"sweep/s0.00/t{tau}/{metric}"].mean(0)
                    (line,) = ax.plot(
                        x,
                        y,
                        marker=marker,
                        ms=2.75,
                        lw=1.23,
                        color=color,
                        ls="-" if corpus == "LM1B" else "--",
                        label=f"{corpus}  $\\tau={float(tau):g}$",
                    )
                    if metric == "ent":
                        handles.append(line)
    for ax, title, ylabel, ylim in zip(
        axes,
        ["(a) Prediction entropy", "(b) Distance to clean tokens"],
        ["Entropy (nats)", "Clean-token NLL (nats)"],
        [(0, 7.1), (0, 11.1)],
        strict=True,
    ):
        base(ax)
        ax.set(
            title=title,
            xlabel="Blocks completed",
            ylabel=ylabel,
            ylim=ylim,
            xlim=(-0.2, 12.2),
            xticks=[0, 3, 6, 9, 12],
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.0),
        ncol=4,
        handlelength=1.5,
        columnspacing=1.05,
        fontsize=7.1,
    )
    finish(fig, "shorten_horizon")


def commitment_profile():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.65), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.26, top=0.80, wspace=0.15)
    for ax, dataset, title, color, filename, peak in [
        (axes[0], "LM1B", "LM1B", BLUE, "LM1B_fresh128_cpu_61453.npz", 7),
        (axes[1], "OWT", "OpenWebText", ORANGE, "OWT_fresh128_cpu_assembled.npz", 5),
    ]:
        with np.load(RESULTS / "referee_development" / filename) as f:
            ids = f["s_tokens"]
        matches = ids == ids[:, -1:]
        stable = np.logical_and.accumulate(matches[:, ::-1], axis=1)[:, ::-1]
        ordinary = ~np.isin(ids[:, -1], CLEAN[dataset])
        commitment = stable.argmax(1)[ordinary]
        fraction = 100 * np.bincount(commitment, minlength=13) / ordinary.sum()
        assert fraction.argmax() == peak
        colors = [color if i == peak else "#b6c0c8" for i in range(13)]
        ax.bar(np.arange(13), fraction, width=0.70, color=colors)
        ax.text(
            peak,
            fraction[peak] + 1.4,
            f"{fraction[peak]:.1f}%",
            ha="center",
            color=color,
            fontsize=8,
            fontweight="bold",
        )
        base(ax)
        ax.set(
            title=title,
            xlabel="Blocks completed",
            ylim=(0, 34),
            yticks=[0, 10, 20, 30],
            xlim=(-0.65, 12.65),
            xticks=[0, 2, 4, 6, 8, 10, 12],
        )
    axes[0].set_ylabel("Newly committed tokens (%)")
    finish(fig, "commitment_profile")


def tied_progress():
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.80), width_ratios=(1.32, 1))
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.29, top=0.80, wspace=0.36)
    data = load("tied_block_depth/summary.json")
    for key, label, color, style, marker in [
        ("native", "Original", SLATE, "--", "o"),
        ("anchor", "Private block 6", BLUE, "-", "o"),
        ("alternating", "Alternating", ORANGE, ":", "s"),
    ]:
        y = np.asarray(data[key]["original_cumulative"]) * 100
        a.plot(
            np.arange(13),
            y,
            label=label,
            color=color,
            linestyle=style,
            marker=marker,
            lw=1.35,
            ms=3.1,
            zorder=3,
        )
    a.axvspan(6.77, 7.23, color="#e7eef2", zorder=0)
    base(a)
    a.set(
        title="(a) Stable original tokens",
        xlabel="Blocks completed",
        ylabel="Share of original tokens (%)",
        xlim=(-0.2, 12.2),
        ylim=(0, 103),
        xticks=[0, 2, 4, 6, 7, 8, 10, 12],
        yticks=[0, 25, 50, 75, 100],
    )
    a.legend(loc="upper left", borderaxespad=0.12)
    keys = ["native", "anchor", "alternating"]
    vals = [100 * data[k]["own_newly_committed"][7] for k in keys]
    b.bar(np.arange(3), vals, color=[SLATE, BLUE, ORANGE], width=0.61)
    for i, v in enumerate(vals):
        b.text(i, v + 1.55, f"{v:.2f}", ha="center", size=8, weight="bold")
    base(b)
    b.set(
        title="(b) Newly stable at depth 7",
        ylabel="Share of own tokens (%)",
        ylim=(0, 42),
        xticks=np.arange(3),
        yticks=[0, 10, 20, 30, 40],
        xticklabels=["Original", "Private\nblock 6", "Alternating"],
    )
    b.tick_params(axis="x", labelsize=7.4)
    finish(fig, "tied_progress")


def width_sweep():
    fig, axarr = plt.subplots(1, 2, figsize=(5.5, 1.70), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.984, bottom=0.26, top=0.80, wspace=0.18)
    for ax, ds, name, color in zip(
        axarr, CLEAN, ["LM1B", "OpenWebText"], [BLUE, ORANGE], strict=True
    ):
        result = load(f"commitment_policy/width_sweep/{ds}.json")
        scores = result["metrics"]["native"]["scores"]
        k = result["commitment_slot"]
        y = (
            np.array([scores[str(j)]["mean"] - scores["-1"]["mean"] for j in range(12)])
            * 100
        )
        assert k == y.argmax()
        colors = [color if j == k else "#b6c0c8" for j in range(12)]
        ax.bar(np.arange(12), y, color=colors, width=0.69)
        ax.text(k, y[k] + 0.16, f"{k}", color=color, ha="center", fontweight="bold")
        ax.axhline(0, color=SLATE, lw=0.55)
        base(ax)
        ax.set(
            title=name,
            xlabel="Widened block (zero-indexed)",
            xlim=(-0.6, 11.6),
            ylim=(-0.50, 4.22),
            xticks=[0, 2, 4, 6, 8, 10],
            yticks=[0, 1, 2, 3, 4],
        )
    axarr[0].set_ylabel("Gain over uniform width (pp)")
    finish(fig, "width_sweep")


GUIDANCE = "guidance_depth/job_241417"
GREEN = "#387d68"


def sweep_pairs(ds):
    """Paired GPT-2 Large GenPPL ratios to native for every reference depth (selection seed)."""
    paired = load(f"{GUIDANCE}/{ds}/paired.json")
    (key,) = [k for k in paired if k.endswith("sweep_gpt2.json")]
    return paired[key]["pairs"]


def guidance_depth():
    fig, axes = plt.subplots(
        2, 2, figsize=(5.5, 2.45), sharex=True, height_ratios=(1.15, 1)
    )
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.15, top=0.85, wspace=0.2, hspace=0.17
    )
    depths = np.arange(12)
    handles = []
    for col, (ds, name) in enumerate([("LM1B", "LM1B"), ("OWT", "OpenWebText")]):
        pairs = sweep_pairs(ds)
        top, bottom = axes[0, col], axes[1, col]
        for variant, color, style, marker, label in [
            ("raw", BLUE, "-", "o", "Natural update"),
            ("rms", ORANGE, "--", "s", "Equal update budget"),
        ]:
            # The equal-budget convention rescales to the depth-9 update, so d = 9 is shared.
            rows = [
                pairs[f"d{d}_{'raw' if d == 9 else variant}_vs_native"] for d in depths
            ]
            y = np.array([r["ratio"] for r in rows])
            low, high = np.array([r["ci95"] for r in rows]).T
            top.fill_between(depths, low, high, color=color, alpha=0.17, linewidth=0)
            (line,) = top.plot(
                depths, y, color=color, ls=style, marker=marker, lw=1.25, ms=2.7,
                label=label,
            )
            if col == 0:
                handles.append(line)
        top.axhline(1, color=SLATE, lw=0.6)
        top.set_yscale("log")
        ticks = [0.9, 1.0, 1.1] if ds == "LM1B" else [1.0, 1.25, 1.5, 1.75]
        top.set_yticks(ticks)
        top.set_yticklabels([f"{t:.2f}".lstrip("0") if t < 1 else f"{t:.2f}" for t in ticks])
        top.minorticks_off()
        top.set_ylim(*((0.865, 1.15) if ds == "LM1B" else (0.85, 1.97)))
        top.set_title(name)
        summary = load(f"{GUIDANCE}/{ds}/sweep/summary.json")["metrics"]
        for key, color, style, label in [
            ("entropy_native", SLATE, "-", "Native head"),
            ("entropy_token_matched", GREEN, "--", "Token-scale matched"),
        ]:
            ent = np.asarray(summary[key]["mean"])
            (line,) = bottom.plot(
                np.arange(13), ent, color=color, ls=style, lw=1.2, marker="o", ms=2.2,
                label=label,
            )
            m = int(ent.argmin())
            bottom.plot(m, ent[m], marker="v", color=color, ms=4.2, zorder=4)
            if col == 0:
                handles.append(line)
        bottom.set_ylim(0, 10.2 if ds == "OWT" else 6.8)
        for ax in (top, bottom):
            ax.axvspan(8.62, 9.38, color="#e7eef2", zorder=0)
            base(ax)
        bottom.set(xlabel="Reference depth $d$", xlim=(-0.4, 12.4), xticks=range(0, 13, 3))
    axes[0, 0].set_ylabel("GenPPL ratio")
    axes[1, 0].set_ylabel("Entropy (nats)")
    axes[0, 0].text(9, 1.118, "fixed in advance", ha="center", fontsize=6.6, color=SLATE)
    fig.legend(
        handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.0),
        handlelength=1.6, columnspacing=1.1, fontsize=7.1,
    )
    finish(fig, "guidance_depth")


if __name__ == "__main__":
    trajectory_curves()
    sample_and_readout()
    shorten_horizon()
    commitment_profile()
    tied_progress()
    width_sweep()
    guidance_depth()
