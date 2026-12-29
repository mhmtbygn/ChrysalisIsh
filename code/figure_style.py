#!/usr/bin/env python3
"""
Figure style (matplotlib).

House rules: serif text (Times family), panel titles '(a) ...' centred above
each panel in regular weight, top/right spines removed, no grid, frameless
legends outside/below the data, instance level (segment/image/row) = blue
#2F6690, participant level = red #B23A48, instance-level confusion matrices in
'Blues', participant-level ones in 'Reds', cell text 'count\\n(row %)' with
two decimals, 600 dpi PNG placed at 5.7 in in Word.

USAGE
    import house_figstyle as hs
    hs.apply()                                  # once, before plotting
    fig, axes = hs.subplots(1, 2, height=2.6)   # width fixed at 5.7 in
    hs.confusion(axes[0], cm_inst, ["Control", "Case"], level="segment",
                 title="(a) Segment level (n = 2400)")
    hs.confusion(axes[1], cm_part, ["Control", "Case"], level="participant",
                 title="(b) Participant level (n = 120)")
    hs.save(fig, "fig05_confusion.png")         # 600 dpi, tight, white
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ palette
SEGMENT = "#2F6690"        # instance level (segment/image/row) / first series
PARTICIPANT = "#B23A48"    # participant level / second series
NEUTRAL = "#6B6F79"        # third series, balanced accuracy, reference markers
REFLINE = "#000000"        # dotted/dashed reference lines (chance, best single model)
CMAP_SEGMENT = "Blues"
CMAP_PARTICIPANT = "Reds"
CMAP_COUNT = "magma_r"     # count heatmaps (e.g. directed region matrices)
CMAP_DIVERGING = "RdBu_r"  # signed effects (Hedges g), centred at 0
CMAP_SIMILARITY = "Greens" # Jaccard / overlap matrices
CMAP_ACCURACY = "YlGnBu"   # participant accuracy maps
CMAP_TOPO = "YlOrRd"       # scalp topographies of counts

# Fixed colours for a category that recurs across figures (frequency band, class,
# modality, operator family). Assign once per paper and never re-map:
#   FIXED = dict(zip(["Band 1", "Band 2", ...], CATEGORY_FIXED))
CATEGORY_FIXED = ["#4C72B0", "#55A868", "#C9A227", "#C44E52", "#8172B2", "#937860"]
# Categorical fallback for operator families or methods (pastel, legible on white).
CATEGORICAL = ["#D98C8C", "#8FA3C8", "#8CC7A1", "#B7A6D6", "#E3C46F", "#9FD3E0", "#BFA894"]

WIDTH_IN = 5.7             # placement width in Word for every figure
DPI = 600


def apply(base_size=9):
    """Set the house rcParams. base_size is the text size at 5.7 in width."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                       "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.titleweight": "normal",
        "axes.labelsize": base_size + 1,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": base_size,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.linewidth": 0.8,
        "axes.prop_cycle": mpl.cycler(color=[SEGMENT, PARTICIPANT, NEUTRAL] + CATEGORICAL),
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "image.cmap": CMAP_SEGMENT,
    })


def subplots(nrows=1, ncols=1, height=2.6, **kw):
    """Figure at the house placement width (5.7 in) so text is sized for print."""
    return plt.subplots(nrows, ncols, figsize=(WIDTH_IN, height), **kw)


def panel_title(ax, letter, text):
    """'(a) text' centred above the panel, regular weight."""
    ax.set_title(f"({letter}) {text}")


def confusion(ax, cm, labels, level="segment", title=None, fontsize=None):
    """Confusion matrix with 'count\\n(row %)' cells, rows = actual class."""
    cm = np.asarray(cm, dtype=float)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    cmap = CMAP_SEGMENT if level == "segment" else CMAP_PARTICIPANT
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "white" if pct[i, j] > 55 else "black"
            ax.text(j, i, f"{int(cm[i, j])}\n({pct[i, j]:.2f}%)", ha="center", va="center",
                    color=colour, fontsize=fontsize or mpl.rcParams["font.size"])
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels, rotation=90, va="center")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    for s in ax.spines.values():
        s.set_visible(True)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title)
    return ax


def paired_bars(ax, names, seg, par, ylabel="Accuracy (%)", ylim=None):
    """Segment vs participant bars, the most frequent chart of the house style."""
    x = np.arange(len(names))
    w = 0.4
    ax.bar(x - w / 2, seg, w, color=SEGMENT, label="Segment")
    ax.bar(x + w / 2, par, w, color=PARTICIPANT, label="Participant")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(ncols=2, loc="upper right")
    return ax


def reference_line(ax, y, label=None, style=":"):
    ax.axhline(y, color=REFLINE, lw=0.9, ls=style, label=label)


def legend_below(fig_or_ax, ncols=3, y=-0.02, **kw):
    """Frameless legend centred below the plotting area."""
    target = fig_or_ax
    handles, labels = (target.get_legend_handles_labels() if hasattr(target, "get_legend_handles_labels")
                       else ([], []))
    if hasattr(target, "legend") and handles:
        return target.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
                             ncols=ncols, frameon=False, **kw)


def save(fig, path, dpi=DPI):
    """600 dpi PNG with white background; place at 5.7 in width in Word."""
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


if __name__ == "__main__":
    apply()
    fig, ax = subplots(1, 2, height=2.7)
    confusion(ax[0], [[1420, 80], [150, 750]], ["Control", "Case"], "segment", "(a) Segment level (n = 2400)")
    confusion(ax[1], [[68, 2], [5, 45]], ["Control", "Case"], "participant", "(b) Participant level (n = 120)")
    fig.tight_layout()
    save(fig, "house_figstyle_demo.png")
    print("wrote house_figstyle_demo.png")
