"""
abs-derivative
~~~~~~~~~~~~~~

Plot |w| and its derivative, the sign function, for docs/L1-REGULARIZATION.md.

|w| is a V with slope -1 for w < 0 and +1 for w > 0, so its derivative
sgn(w) is -1 on the left and +1 on the right. At w = 0 the V has a corner
and no slope, so the derivative does not exist there: both branches of
sgn(w) end in an open (punctured) circle and no point is drawn at w = 0.

Usage, from any directory, with .venv active:

    python figures/abs-derivative.py

Writes abs-derivative.svg next to this file.
"""

# Standard library
import os

# Third-party libraries
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "abs-derivative.svg")
LIMIT = 2.0            # the w axis runs from -LIMIT to LIMIT
ABS_COLOR = "#D55E00"  # vermillion, for |w|
SGN_COLOR = "#0072B2"  # blue, for sgn(w); the pair is colorblind-safe
AXIS_COLOR = "0.3"


def main():
    plt.rcParams["svg.hashsalt"] = "abs-derivative"   # stable ids, clean diffs
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.patch.set_facecolor("white")   # readable in GitHub's dark theme too

    # |w|: a V with its corner at the origin.
    ax.plot([-LIMIT, 0, LIMIT], [LIMIT, 0, LIMIT], color=ABS_COLOR, lw=2.2,
            label=r"$|w|$")

    # sgn(w), the slope of each half of the V. The vertical jump at w = 0
    # is not drawn: it is not part of the graph.
    ax.plot([-LIMIT, 0], [-1, -1], color=SGN_COLOR, lw=2.2,
            solid_capstyle="butt",
            label=r"$\frac{d\,|w|}{dw} = \mathrm{sgn}(w)$")
    ax.plot([0, LIMIT], [1, 1], color=SGN_COLOR, lw=2.2, solid_capstyle="butt")

    # Open circles: the branches come arbitrarily close to w = 0 but do not
    # include it, so the derivative at w = 0 is undefined.
    for y in (-1, 1):
        ax.plot(0, y, "o", ms=8, mfc="white", mec=SGN_COLOR, mew=2.0, zorder=3)

    # Axes through the origin, as in a textbook plot.
    for side in ("left", "bottom"):
        ax.spines[side].set_position("zero")
        ax.spines[side].set_color(AXIS_COLOR)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.plot(1, 0, ">", color=AXIS_COLOR, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.plot(0, 1, "^", color=AXIS_COLOR, transform=ax.get_xaxis_transform(), clip_on=False)

    ax.set_xlim(-LIMIT - 0.1, LIMIT + 0.45)
    ax.set_ylim(-1.7, LIMIT + 0.3)
    ax.set_xticks([-2, -1, 1, 2])
    ax.set_yticks([-1, 1, 2])
    ax.tick_params(colors=AXIS_COLOR, labelsize=10)
    ax.tick_params(axis="y", pad=12)   # keep -1 and 1 clear of the circles
    # The y labels sit inside the plot, where the sgn line at -1 runs:
    # a white box keeps the line from hiding the minus sign.
    for label in ax.get_yticklabels():
        label.set_bbox(dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_axisbelow(False)   # draw the axes and their labels over the lines
    ax.text(LIMIT + 0.45, -0.12, "$w$", ha="right", va="top", fontsize=13)

    ax.annotate("corner: no slope", xy=(0.03, 0.05), xytext=(0.5, 0.35),
                fontsize=10, color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.4", lw=1))
    ax.annotate("undefined at $w = 0$", xy=(-0.1, -1.06), xytext=(-1.95, -1.5),
                fontsize=10, color="0.25",
                arrowprops=dict(arrowstyle="->", color="0.4", lw=1))

    ax.legend(loc="lower right", fontsize=11, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT, metadata={"Date": None})
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
