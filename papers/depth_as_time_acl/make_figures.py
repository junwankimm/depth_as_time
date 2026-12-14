"""Rebuild the ACL two-column figures from archived experiment outputs.

Figures are drawn at printed size: single-column figures at the ACL column width
(7.7 cm = 3.03 in) and full-width figures at the text width (16 cm = 6.30 in), so the
font sizes below are printed sizes.

Design (shared with the tables in paper.tex): one color per model or method,
  release FMLM (native) blue, guided magenta, two-step orange, four-step brown,
  FLM teacher gray, private block 6 purple, alternating teal;
analysis conditions use gold (short query) and line style or marker for the corpus
(LM1B solid circles, OWT dashed squares). Panel labels sit inside the top-left of each
axis, y-labels sit on pale tinted bands that mark the metric family (blue: sample
quality or fidelity, green: readout statistics), and one shared legend and the
subfigure labels sit below the panels.
"""

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "depth_as_time/results"

# One color per model or method, used in every figure and table (see paper.tex \definecolor).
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
    fig.savefig(HERE / "figures" / (filename + ".pdf"))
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


def trajectory_curves():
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
    finish(fig, "trajectory_curves")


def commitment_fraction(dataset, filename):
    with np.load(RESULTS / "referee_development" / filename) as f:
        ids = f["s_tokens"]
    matches = ids == ids[:, -1:]
    stable = np.logical_and.accumulate(matches[:, ::-1], axis=1)[:, ::-1]
    ordinary = ~np.isin(ids[:, -1], CLEAN[dataset])
    commitment = stable.argmax(1)[ordinary]
    return 100 * np.bincount(commitment, minlength=13) / ordinary.sum()


def readout_strip():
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
    finish(fig, "readout_strip")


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


def sharing_strip():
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
    finish(fig, "sharing_strip")


def sample_and_readout():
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
    finish(fig, "sample_and_readout")


def matched_short_nll():
    """Appendix: short-query clean-token NLL with the native readout and after per-token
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
    finish(fig, "matched_short_nll")


if __name__ == "__main__":
    trajectory_curves()
    readout_strip()
    guidance_depth()
    sharing_strip()
    sample_and_readout()
    matched_short_nll()
