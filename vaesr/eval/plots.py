"""Model-vs-bicubic comparison figure: <run dir>/eval_vs_bicubic.svg (and .png).

Written by vaesr.eval.evaluate.run_evaluation whenever metrics are computed; config key
`eval.plot` lists the formats ([svg, png] by default; [] or false = no figure).

    left   one row per split: mean PSNR on the fruit, bicubic (gray dot) -> model mean (blue dot),
           labelled with the gain in dB. Blue to the right of gray = the model is better.
    right  one histogram per split of the per-image gain (model mean - bicubic, dB, fruit only):
           blue bars right of 0 = images where the model wins, red bars left of 0 = bicubic wins.
           Gains beyond the axis range are counted in the outermost bars.
`where` names the pixels the PSNR covers: "the fruit", or "the whole image" for photo datasets.
"""
import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

MODEL, BICUBIC, WORSE = "#257de0", "#a3a3a3", "#ec4647"   # model / context gray / bicubic wins
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {
    "svg.fonttype": "none",            # SVG text stays text (small file, editable, searchable)
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def _dumbbell(ax, results, splits, where="the fruit"):
    y = np.arange(len(splits))[::-1]   # first split on top
    for i, (yi, s) in enumerate(zip(y, splits)):
        r = results[s]
        b, m = r["psnr_fg_bicubic"], r["psnr_fg_mean"]
        ax.plot([b, m], [yi, yi], color=AXIS, lw=2, solid_capstyle="round", zorder=1)
        ax.scatter([b], [yi], s=70, color=BICUBIC, edgecolor="white", linewidth=1.5, zorder=2,
                   label="bicubic" if i == 0 else None)
        ax.scatter([m], [yi], s=70, color=MODEL, edgecolor="white", linewidth=1.5, zorder=3,
                   label="model mean (z = mu_p)" if i == 0 else None)
        ax.annotate(f"{r['gain_fg_mean_vs_bicubic']:+.2f} dB", xy=(max(b, m), yi),
                    xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(y, [f"{s}\n{results[s]['n_images']:,} images" for s in splits])
    ax.set_ylim(-0.6, len(splits) - 0.4)
    ax.margins(x=0.3)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"mean PSNR on {where} (dB, higher is better)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              handletextpad=0.2, borderaxespad=0.2)


def _gain_hist(ax, gains, edges, r, name, show_side_labels):
    counts, _ = np.histogram(np.clip(gains, edges[0], edges[-1]), edges)
    left = edges[:-1]
    ax.bar(left, counts, width=np.diff(edges), align="edge", edgecolor="white", linewidth=1,
           color=np.where(left >= 0, MODEL, WORSE))
    ax.axvline(0, color=INK_2, lw=1)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_ylabel("images")
    ax.set_title(f"{name}: model better on {100 * r['beats_bicubic_fg']:.0f}% of images",
                 loc="left", fontsize=9, color=INK)
    if show_side_labels:   # position (left/right of 0) carries the meaning, not color alone
        for x, ha, text in ((0.01, "left", "← bicubic better"),
                            (0.99, "right", "model better →")):
            ax.text(x, 0.95, text, transform=ax.transAxes, ha=ha, va="top", color=INK_2)


def _bin_edges(gains, bins_per_side=20):
    """Symmetric around 0, so no bar straddles 0; covers 99% of all |gain| values."""
    lim = float(np.percentile(np.abs(np.concatenate(list(gains.values()))), 99)) or 1e-3
    return np.linspace(-lim, lim, 2 * bins_per_side + 1)


def plot_vs_bicubic(results, gains, path_stem, formats=("svg", "png"), dpi=200,
                    where="the fruit"):
    """results: run_evaluation's dict (per-split metrics); gains: {split: per-image gain array}.
    Writes path_stem.<fmt> for each format and returns the written paths."""
    splits = [s for s in gains if s in results]
    if not splits or not formats:
        return []
    n = len(splits)
    with rc_context(STYLE):
        fig = Figure(figsize=(10, 1.2 + 1.5 * n), layout="constrained")
        gs = fig.add_gridspec(n, 2, width_ratios=[1, 1.3])
        _dumbbell(fig.add_subplot(gs[:, 0]), results, splits, where)
        edges, first = _bin_edges(gains), None
        for i, s in enumerate(splits):
            ax = fig.add_subplot(gs[i, 1], sharex=first)
            first = first if first is not None else ax
            _gain_hist(ax, gains[s], edges, results[s], s, show_side_labels=i == 0)
            if i < n - 1:
                ax.tick_params(labelbottom=False)
        ax.set_xlabel(f"per-image gain over bicubic on {where} (dB)")
        fig.suptitle(f"{results['run']} at step {results['step']}: model vs bicubic",
                     x=0.01, ha="left", fontsize=11)
        written = []
        for fmt in formats:
            path = path_stem.with_suffix(f".{fmt}")
            fig.savefig(path, dpi=dpi, facecolor="white")
            written.append(path)
    return written
