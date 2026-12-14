"""Poster-resolution figures for the 36 x 48 in poster (papers/depth_as_time_poster).

Adapted from papers/depth_as_time_acl/make_figures.py (imported read-only for its data loaders and
palette; the paper's files are not modified). Every figure is drawn at its placed size on the poster,
read from LAYOUT.json, so font sizes below are printed sizes (ticks 24 pt, labels 26 pt), and saved at
300 dpi with exactly the aspect ratio of its slot.

Run from the repository root (or anywhere):
  PYTHONPATH=/ddn/scratch/nyu/awg4562/tools/analysislib python3 papers/depth_as_time_poster/make_poster_figures.py
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # do not write a .pyc into the paper directory
sys.path.insert(0, str(HERE.parent / "depth_as_time_acl"))
import make_figures as mf  # noqa: E402  (paper figure script: data loaders, palette)

C, RESULTS = mf.C, mf.RESULTS
GRID, SPINE, INK = mf.GRID, mf.SPINE, mf.INK
NAVY, CAPTION = "#1B2A4A", "#5F6B7E"
SLOTS = {e["src"]: e for e in json.loads((HERE / "LAYOUT.json").read_text())["elements"]
         if e["type"] == "image"}
DPI = 300

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 24,
    "axes.labelsize": 26,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 24,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#3A4654",
    "ytick.color": "#3A4654",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 1.6,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "axes.labelpad": 8,
    "legend.frameon": False,
    "lines.linewidth": 4.0,
    "lines.markersize": 11,
    "savefig.facecolor": "white",
})


def new(src):
    """Figure at the slot's exact size (inches) from LAYOUT.json."""
    e = SLOTS[src]
    return plt.figure(figsize=(e["w"], e["h"]))


def save(fig, src, transparent=False):
    out = HERE / src
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=DPI, transparent=transparent)
    plt.close(fig)
    print("wrote", out)


def ax_in(fig, left, bottom, width, height):
    fw, fh = fig.get_size_inches()
    return fig.add_axes([left / fw, bottom / fh, width / fw, height / fh])


def style(ax, xgrid=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1.4)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=1.4)


def tag(ax, text, x=0.03, y=0.96):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=24,
            fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.2", fc="white", ec="#C9D1DA",
                      lw=1.4))


CORPUS = {"LM1B": dict(ls="-", marker="o"), "OWT": dict(ls="--", marker="s")}


# 1. Hero: token readouts across depth --------------------------------------------------------
def hero_tokens(src="figures/hero_tokens.png", sample=150, start=3,
                rows=(0, 2, 4, 6, 7, 8, 9, 10, 12)):
    """Illustrative LM1B sample (onestep archive, index 150, positions from 3): chosen for a readable
    final text and a visible depth-7 cohort; cohort averages are in the commitment panel."""
    vocab_path = glob.glob("/ddn/scratch/nyu/awg4562/.cache/huggingface/hub/"
                           "models--bert-base-uncased/snapshots/*/vocab.txt")[0]
    vocab = Path(vocab_path).read_text().split("\n")
    with np.load(RESULTS / "onestep/stats.npz") as f:
        ids = f["s_tokens"][sample]  # (13 depths, 128 positions)
    final = ids[-1]
    match = ids == final[None]
    stable = np.logical_and.accumulate(match[::-1], axis=0)[::-1]  # final from d onward
    commit = stable.argmax(0)  # commitment depth per position

    fig = new(src)
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fw)
    ax.set_ylim(fh, 0)
    ax.set_axis_off()
    fs = 25
    renderer = fig.canvas.get_renderer()

    def width_in(s, bold=False):
        t = ax.text(0, 0, s, fontsize=fs, fontweight="bold" if bold else "normal")
        w = t.get_window_extent(renderer).width / fig.dpi
        t.remove()
        return w

    def show(tok):
        return "·" if tok == "[CLS]" else tok

    label_w, bracket_w, pad = 1.35, 2.35, 0.26
    avail = fw - label_w - bracket_w - 0.1
    cols, widths = [], []
    for pos in range(start, start + 60):
        w = max(width_in(show(vocab[ids[d, pos]]), True) for d in rows) + pad
        if sum(widths) + w > avail:
            break
        cols.append(pos)
        widths.append(w)
    # Spread leftover space evenly so the grid fills the slot.
    extra = (avail - sum(widths)) / len(widths)
    widths = [w + extra for w in widths]
    legend_h = 0.75
    row_h = (fh - legend_h - 0.08) / len(rows)
    y0 = legend_h
    prev = -1
    for r, d in enumerate(rows):
        y = y0 + r * row_h
        lab = "output" if d == 12 else f"d = {d}"
        ax.text(label_w - 0.2, y + row_h / 2, lab, ha="right", va="center", fontsize=fs,
                fontweight="bold", color=C["release"] if d == 12 else NAVY)
        x = label_w
        for pos, w in zip(cols, widths, strict=True):
            tok = show(vocab[ids[d, pos]])
            c = commit[pos]
            if prev < c <= d:  # became final (and stays final) since the previous shown row
                fc, tc, bold = C["release"], "white", True
            elif c <= prev:
                fc, tc, bold = "#DCE7FD", NAVY, False
            else:
                fc, tc, bold = None, "#8A94A3", False
            if fc:
                ax.add_patch(FancyBboxPatch((x + 0.04, y + 0.06), w - 0.08, row_h - 0.12,
                                            boxstyle="round,pad=0,rounding_size=0.08", fc=fc,
                                            ec="none"))
            ax.text(x + w / 2, y + row_h / 2, tok, ha="center", va="center", fontsize=fs,
                    color=tc, fontweight="bold" if bold else "normal")
            x += w
        prev = d
    # Phase brackets: blur (rows d <= 6), commit (d = 7), refine (d >= 8).
    bx = label_w + sum(widths) + 0.2
    phases = [("blur", [d for d in rows if d <= 6], "#8A94A3"),
              ("commit", [7], C["release"]),
              ("refine", [d for d in rows if d >= 8], "#D6246E")]
    for name, ds, col in phases:
        r0, r1 = rows.index(ds[0]), rows.index(ds[-1])
        ya, yb = y0 + r0 * row_h + 0.1, y0 + (r1 + 1) * row_h - 0.1
        ax.plot([bx, bx + 0.15, bx + 0.15, bx], [ya, ya, yb, yb], color=col, lw=3.5,
                solid_capstyle="round")
        ax.text(bx + 0.35, (ya + yb) / 2, name, ha="left", va="center", fontsize=28,
                fontweight="bold", color=col)
    # Legend row.
    lx = label_w
    for fc, tc, txt in [(C["release"], "white", "becomes final here"),
                        ("#DCE7FD", NAVY, "already final"),
                        (None, "#8A94A3", "will still change")]:
        w = width_in(txt) + 0.5
        if fc:
            ax.add_patch(FancyBboxPatch((lx, 0.1), w, legend_h - 0.22,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=fc,
                                        ec="none"))
        else:
            ax.add_patch(FancyBboxPatch((lx, 0.1), w, legend_h - 0.22,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc="none",
                                        ec="#C3CAD3", lw=2))
        ax.text(lx + w / 2, 0.1 + (legend_h - 0.22) / 2, txt, ha="center", va="center",
                fontsize=24, color=tc)
        lx += w + 0.3
    ax.text(fw - 0.1, 0.1 + (legend_h - 0.22) / 2, "illustrative sample · positions %d–%d" % (cols[0], cols[-1]),
            ha="right", va="center", fontsize=22, color=CAPTION)
    save(fig, src, transparent=True)


# 2. Remaining distance to own endpoint ----------------------------------------------------------
def progress(src="figures/progress.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    ax = ax_in(fig, 1.55, 2.05, fw - 1.85, fh - 2.25)
    handles, labels = [], []
    for path, corpus in [("onestep", "LM1B"), ("owt/onestep", "OWT")]:
        with np.load(RESULTS / path / "stats.npz") as f:
            for key, color, name, every in [("s_l2", C["release"], "FMLM depth", 1),
                                            ("t_l2", C["flm"], "FLM solver", 16)]:
                rho = mf.reference_distance(f[key])
                mean = rho.mean(0)
                rng = np.random.default_rng(24601)
                idx = rng.integers(len(rho), size=(2000, len(rho)))
                low, high = np.quantile(rho[idx].mean(1), [0.025, 0.975], axis=0)
                x = np.linspace(0, 1, len(mean))
                ax.fill_between(x, low, high, color=color, alpha=0.16, linewidth=0)
                (line,) = ax.plot(x, mean, color=color, markevery=every, **CORPUS[corpus])
                handles.append(line)
                labels.append(f"{name}, {corpus}")
    ax.axvline(0.5, color=SPINE, lw=2, ls=":", zorder=1)
    style(ax)
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.03, 1.05), xticks=[0, 0.25, 0.5, 0.75, 1],
           xticklabels=["0", ".25", ".5", ".75", "1"], yticks=[0, 0.5, 1],
           yticklabels=["0", ".5", "1"], xlabel="Normalized depth  |  solver progress",
           ylabel="Remaining distance ρ")
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.2, columnspacing=1.2,
               handletextpad=0.5, fontsize=23)
    save(fig, src)


# 3. Sharpen, then soften -------------------------------------------------------------------------
def entropy(src="figures/entropy.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    ax = ax_in(fig, 1.4, 2.05, fw - 1.7, fh - 2.25)
    handles, labels = [], []
    for path, corpus in [("multistep", "LM1B"), ("owt/multistep", "OWT")]:
        with np.load(RESULTS / path / "stats.npz") as f:
            for tau, color in [("1.00", C["release"]), ("0.10", C["short"])]:
                y = f[f"sweep/s0.00/t{tau}/ent"].mean(0)
                (line,) = ax.plot(np.arange(13), y, color=color, **CORPUS[corpus])
                handles.append(line)
                labels.append(f"{corpus}, τ = {float(tau):g}")
    ax.axvspan(8.6, 9.4, color="#E9EDF3", zorder=0)
    ax.text(9, 6.85, "min at d = 9", ha="center", va="top", fontsize=22, color=CAPTION)
    style(ax)
    ax.set(xlim=(-0.4, 12.4), xticks=[0, 3, 6, 9, 12], ylim=(0, 7.0), yticks=[0, 2, 4, 6],
           xlabel="Blocks completed", ylabel="Entropy (nats)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               handlelength=2.2, columnspacing=1.2, handletextpad=0.5, fontsize=23)
    save(fig, src)


# 4. Commitment cohorts -------------------------------------------------------------------------
def commitment(src="figures/commitment.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    left, bottom, gap = 1.45, 1.35, 0.35
    w = (fw - left - 0.25 - gap) / 2
    axes = [ax_in(fig, left + i * (w + gap), bottom, w, fh - bottom - 0.2) for i in range(2)]
    for ax, ds, filename, peak in [
        (axes[0], "LM1B", "LM1B_fresh128_cpu_61453.npz", 7),
        (axes[1], "OWT", "OWT_fresh128_cpu_assembled.npz", 5),
    ]:
        frac = mf.commitment_fraction(ds, filename)
        assert frac.argmax() == peak
        colors = [C["release"] if i == peak else C["other"] for i in range(13)]
        ax.bar(np.arange(13), frac, width=0.75, color=colors, zorder=3)
        ax.text(peak + 0.75, frac[peak] - 0.3, f"{frac[peak]:.1f}%", ha="left", va="top",
                color=C["release"], fontsize=25, fontweight="bold")
        style(ax, xgrid=False)
        tag(ax, ds)
        ax.set(xlim=(-0.7, 12.7), xticks=[0, 6, 12], ylim=(0, 33), yticks=[0, 10, 20, 30],
               xlabel="Blocks completed")
    axes[0].set_ylabel("Newly committed (%)")
    axes[1].set_yticklabels([])
    save(fig, src)


# 5. Depth is not a solver clock (paper Table 1) --------------------------------------------------
def solver_clock(src="figures/solver_clock.png"):
    # Values from paper.tex Table 1 (tab:clock): change in coverage (pp) and 95% interval when a
    # query-specific readout replaces a fixed one at equal candidate budget.
    data = [("FMLM depth", "LM1B", -0.02, (-0.25, 0.21), C["release"]),
            ("FMLM depth", "OWT", 0.00, (-0.09, 0.09), C["release"]),
            ("FLM solver", "LM1B", 28.21, (27.12, 29.21), C["flm"]),
            ("FLM solver", "OWT", 28.55, (28.09, 29.00), C["flm"])]
    fig = new(src)
    fw, fh = fig.get_size_inches()
    ax = ax_in(fig, 3.6, 1.0, fw - 3.6 - 0.3, fh - 1.1)
    ys = [3.3, 2.5, 1.0, 0.2]
    for (model, corpus, v, (lo, hi), color), y in zip(data, ys, strict=True):
        ax.barh(y, v, height=0.62, color=color, alpha=1.0 if corpus == "LM1B" else 0.55,
                zorder=3)
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=INK, lw=2, capsize=5, zorder=4)
        txt = f"{v:+.2f}" if abs(v) < 1 else f"+{v:.1f}"
        ax.text(max(v, hi) + 0.8, y, txt, va="center", ha="left", fontsize=24,
                fontweight="bold", color=color if v > 1 else C["release"])
        ax.text(-0.03, y, corpus, va="center", ha="right", fontsize=22, color=CAPTION,
                transform=ax.get_yaxis_transform(), clip_on=False)
    for model, y, color in [("FMLM\ndepth", 2.9, C["release"]), ("FLM\nsolver", 0.6, C["flm"])]:
        ax.text(-0.2, y, model, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=24, fontweight="bold", color=color, linespacing=0.95)
    ax.axvline(0, color=SPINE, lw=1.6)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(-0.5, 35), ylim=(-0.35, 3.85), yticks=[], xticks=[0, 10, 20, 30],
           xlabel="Gain from a per-query layer (pp)")
    ax.spines["left"].set_visible(False)
    save(fig, src)


# 6. Guidance: GenPPL ratio vs reference depth ---------------------------------------------------
def guidance_sweep(src="figures/guidance_sweep.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    left, gap, bottom = 1.55, 0.75, 1.95
    w = (fw - left - gap - 0.25) / 2
    axes = [ax_in(fig, left + i * (w + gap), bottom, w, fh - bottom - 0.2) for i in range(2)]
    depths = np.arange(12)
    handles = []
    for ax, ds in zip(axes, ["LM1B", "OWT"], strict=True):
        pairs = mf.sweep_pairs(ds)
        ax.axvspan(-0.5, 6.5, color="#F6F1F4", zorder=0)
        ax.axvspan(8.6, 9.4, color="#E9EDF3", zorder=0)
        for variant, kw, label in [
            ("raw", dict(ls="-", marker="o"), "Natural update"),
            ("rms", dict(ls="--", marker="s", mfc="white", mew=3), "Equal update budget"),
        ]:
            rows = [pairs[f"d{d}_{'raw' if d == 9 else variant}_vs_native"] for d in depths]
            y = np.array([r["ratio"] for r in rows])
            lo, hi = np.array([r["ci95"] for r in rows]).T
            ax.fill_between(depths, lo, hi, color=C["guided"], alpha=0.14, linewidth=0)
            (line,) = ax.plot(depths, y, color=C["guided"], label=label, **kw)
            if ds == "LM1B":
                handles.append(line)
        ax.axhline(1, color=C["release"], lw=2.5, ls=":", zorder=2)
        ax.set_yscale("log")
        ticks = [0.9, 1.0, 1.1] if ds == "LM1B" else [1.0, 1.25, 1.5, 1.75]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:.2f}".lstrip("0") if t < 1 else f"{t:.2f}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(*((0.865, 1.2) if ds == "LM1B" else (0.85, 2.25)))
        style(ax)
        ax.set(xlim=(-0.5, 11.5), xticks=[0, 3, 6, 9, 11], xlabel="Reference depth d")
        ax.text(0.97, 0.96, ds, transform=ax.transAxes, ha="right", va="top", fontsize=24,
                fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.2",
                                                       fc="white", ec="#C9D1DA", lw=1.4))
        ax.text(3.0, 0.035, "early: hurts", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=22, color="#9B4A6B", fontstyle="italic")
    axes[0].set_ylabel("GenPPL ratio")
    fig.legend(handles + [plt.Line2D([], [], color=C["release"], lw=2.5, ls=":")],
               [h.get_label() for h in handles] + ["Native (ratio 1)"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=2.2, columnspacing=1.6,
               handletextpad=0.5, fontsize=23)
    save(fig, src)


# 7. Sharing layouts diagram -------------------------------------------------------------------------
def sharing_layouts(src="figures/sharing_layouts.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fw)
    ax.set_ylim(fh, 0)
    ax.set_axis_off()
    lab_w = 3.6
    n, gap = 12, 0.1
    cell = (fw - lab_w - 0.1 - gap * (n - 1)) / n
    ch = 0.72
    pale_t, pale_p = "#CDEBE7", "#E4DAFB"
    rows = [
        ("Alternating", C["alternating"],
         [("A", C["alternating"], "white") if k % 2 == 0 else ("B", pale_t, NAVY)
          for k in range(n)]),
        ("Private block 6", C["private"],
         [("6", C["private"], "white") if k == 6 else ("S", pale_p, NAVY) for k in range(n)]),
    ]
    top = 0.62
    ax.text(lab_w, 0.28, "application  0", ha="left", va="center", fontsize=20, color=CAPTION)
    for k in [3, 6, 9, 11]:
        ax.text(lab_w + k * (cell + gap) + cell / 2, 0.28, str(k), ha="center", va="center",
                fontsize=20, color=CAPTION)
    for r, (name, col, cells) in enumerate(rows):
        y = top + r * (ch + 0.22)
        ax.text(lab_w - 0.2, y + ch / 2, name, ha="right", va="center", fontsize=25,
                fontweight="bold", color=col)
        for k, (t, fc, tc) in enumerate(cells):
            x = lab_w + k * (cell + gap)
            ax.add_patch(FancyBboxPatch((x, y), cell, ch, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=fc, ec="none"))
            ax.text(x + cell / 2, y + ch / 2, t, ha="center", va="center", fontsize=24,
                    fontweight="bold", color=tc)
    # Arrow to the private slot.
    x6 = lab_w + 6 * (cell + gap) + cell / 2
    yb = top + 2 * ch + 0.22
    ax.text(x6, yb + (fh - yb) / 2 - 0.02, "▲ release's block 6 = largest commitment transition "
            "(depth 6 → 7)", ha="center", va="center", fontsize=22, color=C["private"],
            fontweight="bold")
    save(fig, src, transparent=True)


# 8. Width allocation ------------------------------------------------------------------------------
def width_allocation(src="figures/width_allocation.png"):
    fig = new(src)
    fw, fh = fig.get_size_inches()
    left, bottom, gap = 1.35, 1.2, 0.3
    w = (fw - left - gap - 0.15) / 2
    axes = [ax_in(fig, left + i * (w + gap), bottom, w, fh - bottom - 0.15) for i in range(2)]
    for ax, ds in zip(axes, ["LM1B", "OWT"], strict=True):
        result = mf.load(f"commitment_policy/width_sweep/{ds}.json")
        scores = result["metrics"]["native"]["scores"]
        k = result["commitment_slot"]
        y = np.array([scores[str(j)]["mean"] - scores["-1"]["mean"] for j in range(12)]) * 100
        assert k == y.argmax()
        colors = [C["private"] if j == k else C["other"] for j in range(12)]
        ax.bar(np.arange(12), y, width=0.75, color=colors, zorder=3)
        ax.text(k + 0.7, y[k] - 0.05, f"block {k}", color=C["private"], ha="left", va="top",
                fontsize=23, fontweight="bold")
        ax.axhline(0, color=SPINE, lw=1.6)
        style(ax, xgrid=False)
        tag(ax, ds)
        ax.set(xlim=(-0.7, 11.7), ylim=(-0.4, 4.6), xticks=[0, 4, 8], yticks=[0, 2, 4],
               xlabel="Widened block")
    axes[0].set_ylabel("Gain (pp)")
    axes[1].set_yticklabels([])
    save(fig, src)


if __name__ == "__main__":
    hero_tokens()
    progress()
    entropy()
    commitment()
    solver_clock()
    guidance_sweep()
    sharing_layouts()
    width_allocation()
