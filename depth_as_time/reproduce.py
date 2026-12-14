"""Regenerate all result figures and tables from the archived results in depth_as_time/results.

    python -m depth_as_time.reproduce                # outputs/figures/*.pdf + outputs/tables.md
    python -m depth_as_time.reproduce --only tables  # tables only, printed and written
    python -m depth_as_time.reproduce --results DIR --out DIR

CPU only; needs numpy and matplotlib (fonts: Liberation Sans/Serif, falls back silently).
Figures are drawn at printed two-column size: single-column figures at 3.03 in and full-width
figures at 6.30 in. One color per model or method is shared by all figures: release FMLM
blue, guided magenta, two-step orange, four-step brown, FLM teacher gray, private block 6
purple, alternating teal; the short-query analysis condition is gold. LM1B uses solid
lines with circles, OWT dashed lines with squares.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"  # overridden by --results
OUT = HERE.parent / "outputs"  # overridden by --out

# One color per model or method, used in every figure.
C = {
    "release": "#2563EB",
    "guided": "#D6246E",
    "two_step": "#F28E2B",
    "four_step": "#9C6644",
    "flm": "#7A8594",
    "private": "#7C3AED",
    "alternating": "#0D9488",
    "short": "#D4A017",  # short-query condition (analysis only)
    "other": "#C3CAD3",
}
BAND = {"quality": "#E3ECFB", "readout": "#E4F3E8"}
GRID, SPINE, INK = "#E3E7EC", "#A9B2BD", "#1C2733"
CLEAN = {"LM1B": [0, 100, 101, 102, 103], "OWT": [50256]}
COL, WIDE = 3.03, 6.30  # inches
SANS, SERIF = "Liberation Sans", "Liberation Serif"
plt.rcParams.update(
    {
        "font.family": SANS,
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#3A4654",
        "ytick.color": "#3A4654",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.4,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def load(path):
    return json.loads((RESULTS / path).read_text())


def finish(fig, filename):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / (filename + ".pdf"))
    plt.close(fig)


def style(ax, xgrid=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.6)


def tag(ax, text):
    """Small boxed panel label inside the top-left corner."""
    ax.text(0.035, 0.955, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            zorder=6, bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.15", fc="white",
                                ec="#C9D1DA", lw=0.6))


def band(fig, axes, text, family, offset=0.30, width=0.15):
    """Y-label on a pale rounded band to the left of one or more vertically aligned axes."""
    boxes = [a.get_position() for a in axes]
    y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
    x0 = min(b.x0 for b in boxes)
    fw, _ = fig.get_size_inches()
    left = x0 - (offset + width) / fw
    fig.patches.append(FancyBboxPatch(
        (left, y0), width / fw, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
        transform=fig.transFigure, fc=BAND[family], ec="none", zorder=0))
    fig.text(left + width / fw / 2, (y0 + y1) / 2, text, rotation=90, ha="center",
             va="center", fontsize=8.0)


def sublabel(fig, axes, letter, text, y):
    """'(a) Text' centered under one or more axes, in the serif body font."""
    boxes = [a.get_position() for a in axes]
    x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    packed = HPacker(children=[
        TextArea(f"({letter})", textprops=dict(fontfamily=SERIF, fontweight="bold", fontsize=9)),
        TextArea(text, textprops=dict(fontfamily=SERIF, fontsize=9)),
    ], align="baseline", pad=0, sep=3)
    fig.add_artist(AnchoredOffsetbox(loc="center", child=packed, frameon=False,
                                     bbox_to_anchor=(x, y), bbox_transform=fig.transFigure,
                                     borderpad=0, pad=0))


def ax_in(fig, left, bottom, width, height):
    """Add axes with position given in inches."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([left / fw, bottom / fh, width / fw, height / fh])


def y_in(fig, inches):
    return inches / fig.get_size_inches()[1]


def legend_below(fig, handles, labels, y, ncol, x=0.5):
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(x, y), ncol=ncol,
               handlelength=2.0, columnspacing=1.4, handletextpad=0.5, borderaxespad=0)


def reference_distance(values):
    """Normalize each trajectory by its own maximum over displayed readouts."""
    maximum = values.max(axis=1)
    return values[maximum > 0] / maximum[maximum > 0, None]


CORPUS_STYLE = {"LM1B": dict(ls="-", marker="o"), "OWT": dict(ls="--", marker="s")}


def endpoint_distance():
    """Single column, one panel: both models and both corpora on one normalized axis."""
    fig = plt.figure(figsize=(COL, 2.35))
    ax = ax_in(fig, 0.56, 0.86, 2.40, 1.42)
    handles, labels = [], []
    for path, corpus in [("onestep", "LM1B"), ("owt/onestep", "OWT")]:
        with np.load(RESULTS / path / "stats.npz") as f:
            for key, color, name, every in [("s_l2", C["release"], "FMLM depth", 1),
                                            ("t_l2", C["flm"], "FLM solver", 16)]:
                rho = reference_distance(f[key])
                mean = rho.mean(0)
                rng = np.random.default_rng(24601)
                ids = rng.integers(len(rho), size=(2000, len(rho)))
                low, high = np.quantile(rho[ids].mean(1), [0.025, 0.975], axis=0)
                x = np.linspace(0, 1, len(mean))
                ax.fill_between(x, low, high, color=color, alpha=0.14, linewidth=0)
                (line,) = ax.plot(x, mean, color=color, markevery=every, ms=3.0,
                                  **CORPUS_STYLE[corpus])
                handles.append(line)
                labels.append(f"{name}, {corpus}")
    style(ax)
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.03, 1.05), xticks=[0, 0.25, 0.5, 0.75, 1],
           xticklabels=["0", ".25", ".5", ".75", "1"], yticks=[0, 0.25, 0.5, 0.75, 1],
           yticklabels=["0", ".25", ".5", ".75", "1"],
           xlabel="Normalized depth or solver index")
    band(fig, [ax], "Remaining distance \u03c1", "readout", offset=0.25)
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="center",
               bbox_to_anchor=(0.5, y_in(fig, 0.22)), ncol=2, handlelength=2.0,
               columnspacing=1.0, handletextpad=0.4, fontsize=7.6)
    finish(fig, "endpoint_distance")


def commitment_fraction(dataset, filename):
    with np.load(RESULTS / "fresh_trajectories" / filename) as f:
        ids = f["s_tokens"]
    matches = ids == ids[:, -1:]
    stable = np.logical_and.accumulate(matches[:, ::-1], axis=1)[:, ::-1]
    ordinary = ~np.isin(ids[:, -1], CLEAN[dataset])
    commitment = stable.argmax(1)[ordinary]
    return 100 * np.bincount(commitment, minlength=13) / ordinary.sum()


def readout_trajectories():
    """Full width: (a) entropy, (b) clean-token NLL, (c) commitment cohorts on both corpora."""
    fig = plt.figure(figsize=(WIDE, 2.42))
    bottom, h, w = 0.98, 1.36, 1.13
    lefts = [0.52, 2.06, 3.70, 5.03]
    axes = [ax_in(fig, x, bottom, w, h) for x in lefts]
    handles, labels = [], []
    for path, corpus in [("multistep", "LM1B"), ("owt/multistep", "OWT")]:
        with np.load(RESULTS / path / "stats.npz") as f:
            for tau, color in [("1.00", C["release"]), ("0.10", C["short"])]:
                for ax, metric in zip(axes[:2], ["ent", "nll_clean"], strict=True):
                    y = f[f"sweep/s0.00/t{tau}/{metric}"].mean(0)
                    (line,) = ax.plot(np.arange(13), y, color=color, **CORPUS_STYLE[corpus])
                handles.append(line)
                labels.append(f"{corpus}, $\\tau={float(tau):g}$")
    for ax, ylim, yt in zip(axes[:2], [(0, 7.0), (0, 11.0)], [[0, 2, 4, 6], [0, 5, 10]],
                            strict=True):
        style(ax)
        ax.set(xlim=(-0.4, 12.4), xticks=[0, 3, 6, 9, 12], ylim=ylim, yticks=yt,
               xlabel="Blocks completed")
    for ax, ds, name, filename, peak in [
        (axes[2], "LM1B", "LM1B", "LM1B_fresh128_cpu_61453.npz", 7),
        (axes[3], "OWT", "OWT", "OWT_fresh128_cpu_assembled.npz", 5),
    ]:
        fraction = commitment_fraction(ds, filename)
        assert fraction.argmax() == peak
        colors = [C["release"] if i == peak else C["other"] for i in range(13)]
        ax.bar(np.arange(13), fraction, width=0.72, color=colors, zorder=3)
        ax.text(peak + 0.7, fraction[peak] - 0.6, f"{fraction[peak]:.1f}%", ha="left",
                va="top", color=C["release"], fontsize=7.6, fontweight="bold")
        style(ax, xgrid=False)
        tag(ax, name)
        ax.set(xlim=(-0.7, 12.7), xticks=[0, 3, 6, 9, 12], ylim=(0, 33), yticks=[0, 10, 20, 30],
               xlabel="Blocks completed")
    axes[3].set_yticklabels([])
    band(fig, [axes[0]], "Entropy (nats)", "readout", offset=0.24)
    band(fig, [axes[1]], "NLL (nats)", "readout", offset=0.27)
    band(fig, [axes[2]], "Newly committed (%)", "readout", offset=0.27)
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, y_in(fig, 0.40)),
               ncol=4, handlelength=2.0, columnspacing=1.3, handletextpad=0.4)
    sublabel(fig, [axes[0]], "a", "Prediction entropy", y_in(fig, 0.13))
    sublabel(fig, [axes[1]], "b", "Clean-token NLL", y_in(fig, 0.13))
    sublabel(fig, axes[2:], "c", "Commitment cohorts", y_in(fig, 0.13))
    finish(fig, "readout_trajectories")


GUIDANCE = "guidance_depth/job_241417"


def sweep_pairs(ds):
    """Paired GPT-2 Large GenPPL ratios to native for every reference depth (selection seed)."""
    paired = load(f"{GUIDANCE}/{ds}/paired.json")
    (key,) = [k for k in paired if k.endswith("sweep_gpt2.json")]
    return paired[key]["pairs"]


def guidance_depth():
    """Full width 2x2: GenPPL ratio (top) and readout entropy (bottom) on one depth axis."""
    fig = plt.figure(figsize=(WIDE, 3.02))
    w, x0, gap = 2.62, 0.60, 0.42
    axes = np.array([[ax_in(fig, x0 + c * (w + gap), 1.74, w, 1.20) for c in range(2)],
                     [ax_in(fig, x0 + c * (w + gap), 0.78, w, 0.86) for c in range(2)]])
    depths = np.arange(12)
    handles = []
    for col, (ds, name) in enumerate([("LM1B", "LM1B"), ("OWT", "OWT")]):
        pairs = sweep_pairs(ds)
        top, bottom = axes[0, col], axes[1, col]
        for variant, style_kw, label in [
            ("raw", dict(ls="-", marker="o"), "Guided, natural update"),
            ("rms", dict(ls="--", marker="s", mfc="white"), "Guided, equal update budget"),
        ]:
            # The equal-budget convention rescales to the depth-9 update, so d = 9 is shared.
            rows = [pairs[f"d{d}_{'raw' if d == 9 else variant}_vs_native"] for d in depths]
            y = np.array([r["ratio"] for r in rows])
            low, high = np.array([r["ci95"] for r in rows]).T
            top.fill_between(depths, low, high, color=C["guided"], alpha=0.12, linewidth=0)
            (line,) = top.plot(depths, y, color=C["guided"], label=label, **style_kw)
            if col == 0:
                handles.append(line)
        top.axhline(1, color=C["release"], lw=0.9, ls=":", zorder=2)
        top.set_yscale("log")
        ticks = [0.9, 1.0, 1.1] if ds == "LM1B" else [1.0, 1.25, 1.5, 1.75]
        top.set_yticks(ticks)
        top.set_yticklabels([f"{t:.2f}".lstrip("0") if t < 1 else f"{t:.2f}" for t in ticks])
        top.minorticks_off()
        top.set_ylim(*((0.865, 1.24) if ds == "LM1B" else (0.85, 2.25)))
        tag(top, name)
        summary = load(f"{GUIDANCE}/{ds}/sweep/summary.json")["metrics"]
        for key, style_kw, label in [
            ("entropy_native", dict(ls="-", marker="o"), "Release readout, native head"),
            ("entropy_token_matched", dict(ls="--", marker="s", mfc="white"),
             "Release readout, token-scale matched"),
        ]:
            ent = np.asarray(summary[key]["mean"])
            (line,) = bottom.plot(np.arange(13), ent, color=C["release"], label=label, **style_kw)
            m = int(ent.argmin())
            bottom.plot(m, ent[m], marker="v", color=C["release"], ms=5.0, zorder=5)
            if col == 0:
                handles.append(line)
        bottom.set_ylim(0, 11.8 if ds == "OWT" else 7.7)
        tag(bottom, name)
        for ax in (top, bottom):
            ax.axvspan(8.6, 9.4, color="#F3F5F8", zorder=0)
            style(ax)
            ax.set_xlim(-0.4, 12.4)
            ax.set_xticks(range(0, 13, 3))
        top.set_xticklabels([])
        bottom.set_xlabel("Reference depth $d$")
    axes[0, 0].text(9, 1.21, "fixed in\nadvance", ha="center", va="top", fontsize=7.0,
                    color="#5B6675", linespacing=0.95)
    band(fig, axes[0, :1], "GenPPL ratio", "quality", offset=0.32)
    band(fig, axes[1, :1], "Entropy (nats)", "readout", offset=0.32)
    fig.legend(handles + [plt.Line2D([], [], color=C["release"], lw=0.9, ls=":")],
               [h.get_label() for h in handles] + ["Native release (ratio 1)"], loc="center",
               bbox_to_anchor=(0.5, y_in(fig, 0.20)), ncol=3, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.4)
    finish(fig, "guidance_depth")


def commitment_weight_sharing():
    """Full width: (a) stability on released tokens, (b) new commitments at depth 7,
    (c) width-allocation gain on LM1B and OWT."""
    fig = plt.figure(figsize=(WIDE, 2.42))
    bottom, h = 0.98, 1.36
    ax_a = ax_in(fig, 0.52, bottom, 1.62, h)
    ax_b = ax_in(fig, 2.66, bottom, 0.82, h)
    ax_c = ax_in(fig, 4.00, bottom, 1.10, h)
    ax_d = ax_in(fig, 5.16, bottom, 1.10, h)
    data = load("tied_block_depth/summary.json")
    models = [("native", "Release", C["release"], dict(ls="-", marker="o")),
              ("anchor", "Private block 6", C["private"], dict(ls="-", marker="D", ms=3.0)),
              ("alternating", "Alternating", C["alternating"], dict(ls="--", marker="s"))]
    handles = []
    for key, label, color, kw in models:
        y = np.asarray(data[key]["original_cumulative"]) * 100
        (line,) = ax_a.plot(np.arange(13), y, color=color, label=label, zorder=3, **kw)
        handles.append(line)
    ax_a.axvspan(6.6, 7.4, color="#F3F5F8", zorder=0)
    style(ax_a)
    ax_a.set(xlim=(-0.4, 12.4), ylim=(0, 104), xticks=[0, 3, 6, 9, 12],
             yticks=[0, 25, 50, 75, 100], xlabel="Blocks completed")
    vals = [100 * data[k]["own_newly_committed"][7] for k, *_ in models]
    ax_b.bar(np.arange(3), vals, color=[m[2] for m in models], width=0.62, zorder=3)
    for i, v in enumerate(vals):
        ax_b.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.6, fontweight="bold",
                  color=models[i][2])
    style(ax_b, xgrid=False)
    ax_b.set(ylim=(0, 42), yticks=[0, 10, 20, 30, 40], xticks=np.arange(3),
             xticklabels=["Rel.", "Priv.", "Alt."], xlim=(-0.6, 2.6))
    for ax, ds, name in [(ax_c, "LM1B", "LM1B"), (ax_d, "OWT", "OWT")]:
        result = load(f"commitment_policy/width_sweep/{ds}.json")
        scores = result["metrics"]["native"]["scores"]
        k = result["commitment_slot"]
        y = np.array([scores[str(j)]["mean"] - scores["-1"]["mean"] for j in range(12)]) * 100
        assert k == y.argmax()
        colors = [C["private"] if j == k else C["other"] for j in range(12)]
        ax.bar(np.arange(12), y, color=colors, width=0.72, zorder=3)
        ax.text(k + 0.7, y[k] - 0.05, f"block {k}", color=C["private"], ha="left", va="top",
                fontsize=7.6, fontweight="bold")
        ax.axhline(0, color=SPINE, lw=0.6)
        style(ax, xgrid=False)
        tag(ax, name)
        ax.set(xlim=(-0.7, 11.7), ylim=(-0.5, 4.3), xticks=[0, 3, 6, 9], yticks=[0, 1, 2, 3, 4],
               xlabel="Widened block")
    ax_d.set_yticklabels([])
    band(fig, [ax_a], "Stable tokens (%)", "readout", offset=0.25)
    band(fig, [ax_b], "New at depth 7 (%)", "readout", offset=0.25)
    band(fig, [ax_c], "Agreement gain (pp)", "quality", offset=0.22)
    nominated = plt.Rectangle((0, 0), 1, 1, color=C["private"])
    fig.legend(handles + [nominated], [h.get_label() for h in handles] + ["Nominated block"],
               loc="center", bbox_to_anchor=(0.5, y_in(fig, 0.40)), ncol=4, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.4)
    sublabel(fig, [ax_a], "a", "Stable on released tokens", y_in(fig, 0.13))
    sublabel(fig, [ax_b], "b", "Own commitments", y_in(fig, 0.13))
    sublabel(fig, [ax_c, ax_d], "c", "Width allocation", y_in(fig, 0.13))
    finish(fig, "commitment_weight_sharing")


def sample_and_head_controls():
    fig = plt.figure(figsize=(WIDE, 2.05))
    a = fig.add_axes([0.0, 0.25, 0.60, 0.72])
    b = fig.add_axes([0.70, 0.31, 0.285, 0.62])
    archive = load("onestep/text.json")
    rows = [(f"d={d}", archive["student"][d][1], C["release"]) for d in [0, 6, 7, 12]]
    rows.extend((f"q={q}", archive["teacher"][str(q)][1], C["flm"]) for q in [0, 16, 127])
    a.set_axis_off()
    for k, (stage, line, color) in enumerate(rows):
        y = 0.95 - 0.135 * k
        if k == 4:
            a.plot([0.0, 1.0], [y + 0.07, y + 0.07], transform=a.transAxes, color=GRID, lw=0.8)
        a.text(0.01, y, stage, transform=a.transAxes, color=color, fontsize=7.6,
               fontweight="bold", va="top")
        view = textwrap.shorten(line, width=52, placeholder="…")
        a.text(0.11, y, view, transform=a.transAxes, fontsize=7.4, va="top",
               family="DejaVu Sans Mono")
    with np.load(RESULTS / "onestep/stats.npz") as f:
        for key, color, kw, label in [
            ("s_agree", C["release"], dict(ls="-"), "Native head"),
            ("c_ridge_agree", C["short"], dict(ls="--"), "Final-trained head"),
            ("c_rand_agree", C["flm"], dict(ls=":"), "Random head"),
        ]:
            # The final-trained head used the first 16 sequences. Use the remaining 240 for all arms.
            y = 100 * f[key][16:].mean(0)
            b.plot(np.arange(13), y, color=color, label=label, **kw)
    style(b)
    b.set(xlabel="Blocks completed", ylabel="Own-final agreement (%)", xticks=[0, 3, 6, 9, 12],
          yticks=[0, 25, 50, 75, 100], ylim=(0, 104), xlim=(0, 12))
    sublabel(fig, [a], "a", "One LM1B sample at matched noise", 0.075)
    sublabel(fig, [b], "b", "Vocabulary-head controls", 0.075)
    handles, labels = b.get_legend_handles_labels()
    b.legend(handles, labels, loc="upper left", fontsize=7.4, handlelength=1.8,
             borderaxespad=0.2)
    finish(fig, "sample_and_head_controls")


def logit_scale_matched_nll():
    """Short-query clean-token NLL with the native readout and after per-token
    logit-norm matching (both corpora), from the archived scale-control run."""
    fig = plt.figure(figsize=(WIDE, 2.05))
    axes = [ax_in(fig, 0.62, 0.86, 2.55, 1.08), ax_in(fig, 3.62, 0.86, 2.55, 1.08)]
    handles = []
    for ax, ds in zip(axes, ["LM1B", "OWT"], strict=True):
        m = load(f"late_refinement/logit_scale_b200_241327/{ds}/summary.json")["metrics"]
        for key, kw, label in [
            ("short/native", dict(ls="-", marker="o"), "Native head"),
            ("short/token_matched", dict(ls="--", marker="s", mfc="white"), "Token-scale matched"),
        ]:
            y = np.array([row[1] for row in m[key]["mean"]])
            (line,) = ax.plot(np.arange(13), y, color=C["short"], label=label, **kw)
            k = int(y.argmin())
            ax.plot(k, y[k], marker="v", color=C["short"], ms=5.0, zorder=5)
            if ds == "LM1B":
                handles.append(line)
        style(ax)
        tag(ax, ds)
        ax.set(xlim=(-0.4, 12.4), xticks=[0, 3, 6, 9, 12], ylim=(0, 12.6), yticks=[0, 5, 10],
               xlabel="Blocks completed")
    band(fig, [axes[0]], "Clean NLL (nats)", "readout", offset=0.27)
    fig.legend(handles, [h.get_label() for h in handles], loc="center",
               bbox_to_anchor=(0.5, y_in(fig, 0.22)), ncol=2, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.4)
    finish(fig, "logit_scale_matched_nll")




FIGURES = [endpoint_distance, readout_trajectories, guidance_depth, commitment_weight_sharing,
           sample_and_head_controls, logit_scale_matched_nll]


# ----------------------------------------------------------------------------- tables
# Each function returns (title, caption, header, rows) with values at fixed display precision.


def pp(stat, scale=100, digits=2):
    """'mean [lo, hi]' for a {'mean', 'ci95' | 'ci'} record, scaled (default: fraction to pp)."""
    lo, hi = stat.get("ci95", stat.get("ci"))
    return f"{scale * stat['mean']:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"


def table_solver_query():
    data = load("usable_prefix/matched_clock.json")
    rows = []
    for name, side in [("FMLM", "student"), ("FLM preceding query", "teacher")]:
        row = [name]
        for ds in ["LM1B", "OWT"]:
            t = data[ds]["combined"]["transient"]
            row += [f"{100 * t[side + '_common']['mean']:.2f} -> {100 * t[side + '_timed']['mean']:.2f}",
                    pp(t[side])]
        rows.append(row)
    return ("Solver-query retrieval", "Coverage (%) with a fixed vs query-specific readout; change in pp [95%]",
            ["Readout", "LM1B coverage", "LM1B change", "OWT coverage", "OWT change"], rows)


def table_guidance():
    sources = {"LM1B": ("guidance_depth/job_241417/LM1B/confirm_gpt2.json",
                        "guidance_depth/job_241417/LM1B/confirm_qwen.json"),
               "OWT": ("owt_distribution/job_241421/eval_gpt2.json",
                       "owt_distribution/job_241421/eval_qwen.json")}
    cols = {}
    for ds, (gpt2, qwen) in sources.items():
        cols[ds] = (load(gpt2)["models"], load(qwen)["models"],
                    load(f"guidance_followups/job_242018/guidance_mmd_se_{ds}.json")["mmd2"],
                    load(f"guidance_depth/job_241417/latency/{ds}.json")["median_ms"])
    rows = []
    for name, nfe, key, lat in [("Native FMLM", 1, "native", "native"),
                                ("+ late-update guidance (d=9, a=0.2)", 1, "d9_raw", "guided_d9"),
                                ("Native FMLM, 2 steps", 2, "step2", "step2"),
                                ("Native FMLM, 4 steps", 4, "step4", "step4")]:
        row = [name, str(nfe)]
        for ds in ["LM1B", "OWT"]:
            g, q, m, ms = cols[ds]
            row += [f"{g[key]['ppl']['ppl']:.2f}", f"{q[key]['ppl']['ppl']:.2f}",
                    f"{m[key]:.4f}", f"{ms[lat]:.2f}"]
        rows.append(row)
    return ("Late-update guidance vs multistep sampling", "GenPPL (GPT-2 Large, Qwen3-0.6B), MMD^2 to held-out text, batch-one median ms",
            ["Sampler", "NFE"] + [f"{ds} {c}" for ds in ["LM1B", "OWT"]
                                  for c in ["GPT-2", "Qwen3", "MMD2", "ms"]], rows)


COMPRESS_ROWS = [("Released FMLM", "teacher"), ("Contiguous split", "lm1b_tied2_split_K12"),
                 ("Alternating", "lm1b_tied2_alt_K12"),
                 ("Private block 6", "lm1b_tied_struct_K12_g2b6"),
                 ("One block shared", "lm1b_tied1_K12"),
                 ("Three blocks, early/late", "lm1b_tied_struct_K12_g3"),
                 ("Four untied blocks", "lm1b_untied_K4")]


def table_weight_sharing():
    fidelity = load("compress_eval/lm1b_c.json")["models"]
    genppl = {}
    for path in sorted(RESULTS.glob("genppl_audit/job_241420/rescore_*/summary.json")):
        for run, rec in json.loads(path.read_text())["models"].items():
            if "mean_of_seed_ppl" in rec:  # canonical protocol, mean over the three noise seeds
                genppl[run] = rec["mean_of_seed_ppl"]["clean_strict_fp32"]
    dist, mmd = {}, {}
    for path in sorted(RESULTS.glob("genppl_audit/sharing_distribution/group*_quality_*.json")):
        rec = json.loads(path.read_text())
        for run, m in rec["models"].items():
            dist["teacher" if run == "native" else run] = m["distinct2"]
        for run, m in rec["real_lm1b_mmd"]["models"].items():
            mmd["teacher" if run == "native" else run] = m["mmd2"]
    rows = []
    for name, run in COMPRESS_ROWS:
        f = fidelity[run]
        if run == "teacher":
            params = load("compress/lm1b_tied1_K12/eval.json")["n_teacher"]
        else:
            params = load(f"compress/{run}/eval.json")["n_student"]
        rows.append([name, f"{params / 1e6:.2f}M", "4" if run.endswith("K4") else "12",
                     f"{100 * np.mean(f['agree']):.1f}", f"{np.mean(f['kl']):.2f}",
                     f"{genppl[run]:.1f}", f"{mmd[run]:.3f}", f"{np.mean(f['entropy']):.2f}",
                     f"{dist[run]:.3f}"])
    return ("Weight sharing at matched storage", "LM1B weight sharing: storage, fidelity to the release, sample statistics",
            ["Layout", "Params", "Calls", "Agree (%)", "KL", "GenPPL", "MMD2", "Entropy", "Dist-2"],
            rows)


def table_placement():
    cells = load("placement_factorial/summary.json")["cells"]

    def cell(p, i, s):
        key = f"p{p}_i{i}_s{s}"
        return f"{cells[key]['agree'][0]:.2f}" if key in cells else "--"
    rows = [[str(p)] + [cell(p, i, s) for i in (6, 7) for s in (0, 1)] for p in (6, 7, 9, 3)]
    return ("Private-block position vs inherited weights", f"Same-noise agreement (%); third seed p6/i6: {cell(6, 6, 2)}",
            ["Position", "Block-6 w. s0", "Block-6 w. s1", "Block-7 w. s0", "Block-7 w. s1"], rows)


def table_mlp_factorial():
    lm = load("mlp_sharing/factorial_10000_summary.json")["cells"]
    owt = load("mlp_sharing/owt_identification_summary.json")["quality"]

    def o(file, variant):
        return 100 * owt[file]["models"][variant]["agreement"]
    rows = [["6", f"{100 * lm['slot6_source6']['agreement']:.2f}",
             f"{100 * lm['slot6_source7']['agreement']:.2f}", "4",
             f"{o('owt_quality_seed0_3000', 'anchor4'):.2f}",
             f"{o('owt_source5_slot4_seed0_3000', 'anchor4'):.2f}"],
            ["7", f"{100 * lm['slot7_source6']['agreement']:.2f}",
             f"{100 * lm['slot7_source7']['agreement']:.2f}", "5",
             f"{o('owt_source4_slot5_seed0_3000', 'anchor5'):.2f}",
             f"{o('owt_quality_seed0_3000', 'anchor5'):.2f}"]]
    return ("MLP-only sharing factorial", "MLP-only sharing: agreement (%) by position (rows) and MLP source",
            ["Pos.", "LM1B MLP 6", "LM1B MLP 7", "Pos.", "OWT MLP 4", "OWT MLP 5"], rows)


def table_guidance_strength():
    lm = load("late_refinement/ablation_b200_241129/LM1B_quality.json")
    owt = load("late_refinement/ablation_b200_241129/OWT_quality.json")["models"]
    rows = []
    for alpha, key in [("0 (native)", "native"), ("0.1", "alpha_0.1"), ("0.2", "alpha_0.2"),
                       ("0.3", "alpha_0.3")]:
        m = lm["models"][key]
        rows.append([alpha, f"{m['ppl']['ppl']:.2f}", f"{lm['real_lm1b_mmd']['models'][key]['mmd2']:.5f}",
                     f"{m['distinct2']:.3f}", f"{owt[key]['ppl']['ppl']:.2f}",
                     f"{owt[key]['distinct2']:.3f}"])
    return ("Guidance strength", "Guidance strength at d=9",
            ["alpha", "LM1B GenPPL", "LM1B MMD2", "LM1B Dist-2", "OWT GenPPL", "OWT Dist-2"], rows)


def table_late_update_controls():
    pilot = load("late_refinement/pilot_62300_quality_cpu.json")["models"]
    middle = load("late_refinement/middle_62300_quality_bf16.json")["models"]
    depth9 = load("late_refinement/depth9_62300_quality_cpu.json")["models"]["depth9"]

    def ratio(m):
        r = m["paired_ppl_ratio"]
        lo, hi = r["sequence_bootstrap_ci95"]
        return f"{r['ratio']:.3f} [{lo:.3f}, {hi:.3f}]"
    native = pilot["native"]["ppl"]["ppl"]
    rows = [["Native output after 12 blocks", f"{native:.2f}", "1.000"],
            # The paired interval for early exit is not stored in the archive; the ratio is exact.
            ["Early exit after 9 blocks", f"{depth9['ppl']['ppl']:.2f}",
             f"{depth9['ppl']['ppl'] / native:.3f}"]]
    for name, src, key in [("Amplify depths 9-12", pilot, "late_plus"),
                           ("Amplify depths 11-12", pilot, "penult_plus"),
                           ("Amplify depths 6-9", middle, "middle_plus"),
                           ("Shift 9-12 update between positions", pilot, "shuffled_plus"),
                           ("Reverse 9-12 update", pilot, "late_minus")]:
        rows.append([name, f"{src[key]['ppl']['ppl']:.2f}", ratio(src[key])])
    return ("Late-update controls", "Late-update controls on LM1B (GenPPL; ratio to native [95%])",
            ["Decoding rule", "GenPPL", "Ratio"], rows)


STAGE_A_ROWS = [("Commitment cohort", "commitment cohort (block b -> depth b+1)"),
                ("Adjacent argmax churn", "adjacent argmax churn"),
                ("Local reconstruction error", "local reconstruction error (width-sweep proxy)"),
                ("Skip block: endpoint KL", "single-block skip KL"),
                ("Skip block: argmax damage", "single-block skip argmax damage"),
                ("Donor MLP: endpoint KL", "donor-MLP substitution KL"),
                ("Donor MLP: argmax damage", "donor-MLP substitution argmax damage"),
                ("Swap block: mean KL", "mean swap KL (block b replaced by each other block)"),
                ("Residual update norm", "residual update norm"),
                ("Relative residual update", "relative residual update"),
                ("MLP output norm", "MLP branch output norm"),
                ("Attention output norm", "attention branch output norm"),
                ("Depth: later", "depth heuristic: later block"),
                ("Depth: earlier", "depth heuristic: earlier block"),
                ("Depth: closer to middle", "depth heuristic: closer to middle")]


def table_block_selection():
    data = load("stage_a/stage_a_summary.json")
    rows = []
    for name, prefix in STAGE_A_ROWS:
        row = [name]
        for ds in ["LM1B", "OWT"]:
            crit = data[ds]["criteria"]
            # Donor-MLP criteria carry the excluded donor in their name (5 on LM1B, 3 on OWT).
            (key,) = [k for k in crit if k == prefix or k.startswith(prefix + " (donor")]
            a = crit[key]["agree"]
            row += [f"{a['spearman']:+.2f}", f"{a['selected_block']} ({a['selected_rank']})"]
        rows.append(row)
    return ("Block-selection criteria", "Stage-A criteria: Spearman rho with block utility; picked block (utility rank)",
            ["Criterion", "LM1B rho", "LM1B pick", "OWT rho", "OWT pick"], rows)


def table_guidance_compressed():
    base = "guidance_followups/job_242018"
    sweeps = {}
    for name in ["release", "sbs", "alt"]:
        paired = load(f"{base}/sweep_{name}/paired.json")
        (key,) = [k for k in paired if k.endswith("gpt2.json")]
        sweeps[name] = (paired[key]["pairs"], load(f"{base}/sweep_{name}/gpt2.json"))

    def ratio(name, d, kind):
        # The equal-budget convention rescales to the depth-9 update, so d = 9 is shared.
        return f"{sweeps[name][0][f'd{d}_{kind if d != 9 else 'raw'}_vs_native']['ratio']:.3f}"

    def dist(name, key):
        g = sweeps[name][1]
        mmd = g["real_lm1b_mmd"]["models"]
        return [f"{mmd[key]['mmd2'] - mmd['native']['mmd2']:+.3f}", f"{g['models'][key]['distinct2']:.3f}"]
    rows = [["native"] + ["1"] * 6 + ["0", dist("sbs", "native")[1], "0", dist("alt", "native")[1]]]
    for d in range(12):
        rows.append([str(d)] + [ratio(n, d, k) for n in ["release", "sbs", "alt"] for k in ["raw", "rms"]]
                    + dist("sbs", f"d{d}_raw") + dist("alt", f"d{d}_raw"))
    return ("Guidance on compressed students", "GenPPL ratio to native by reference depth (raw, equal budget); "
            "private and alternating raw-update dMMD^2 and distinct-2",
            ["d", "Release raw", "Release rms", "Private raw", "Private rms", "Alt raw", "Alt rms",
             "Private dMMD2", "Private Dist-2", "Alt dMMD2", "Alt Dist-2"], rows)


def table_teacher_time():
    data = {ds: load(f"fresh_trajectories/{ds}_fresh128_cpu_confirmation.json")
            for ds in ["LM1B", "OWT"]}
    rows = []
    for name, get in [("Monotone - fixed query", lambda d: d["absolute_forward_minus_fixed"]),
                      ("Forward - reverse", lambda d: d["centered_forward_minus_reverse"]),
                      ("Forward - two-stage", lambda d: d["centered_forward_minus_two_stage"]),
                      ("  Fwd-rev, this input", lambda d: d["word"]["paired"]),
                      ("  Fwd-rev, other inputs", lambda d: d["word"]["other_inputs"]),
                      ("  Difference", lambda d: d["word"]["paired_minus_other"]),
                      ("  + visit-count match", lambda d: d["word_and_counts"]["paired_minus_other"])]:
        rows.append([name] + [pp(get(data[ds]), digits=3) for ds in ["LM1B", "OWT"]])
    return ("Teacher-time confirmation on fresh inputs", "Frozen teacher-time confirmation on fresh inputs (pp [95%])",
            ["Statistic", "LM1B", "OWT"], rows)


TABLES = [table_solver_query, table_guidance, table_weight_sharing, table_placement,
          table_mlp_factorial, table_guidance_strength, table_late_update_controls,
          table_block_selection, table_guidance_compressed, table_teacher_time]


def markdown(title, caption, header, rows):
    lines = [f"### {title}", "", caption, "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def main():
    global RESULTS, OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=RESULTS, help="archived results directory")
    p.add_argument("--out", type=Path, default=OUT,
                   help="output directory for figures/*.pdf and tables.md")
    p.add_argument("--only", choices=["figures", "tables"], help="build only figures or only tables")
    args = p.parse_args()
    RESULTS, OUT = args.results.resolve(), args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.only != "tables":
        for make in FIGURES:
            make()
            print(f"figure {make.__name__} -> {OUT / 'figures' / (make.__name__ + '.pdf')}")
    if args.only != "figures":
        text = "\n".join(markdown(*make()) for make in TABLES)
        (OUT / "tables.md").write_text(text)
        print(text)
        print(f"tables -> {OUT / 'tables.md'}")


if __name__ == "__main__":
    main()
