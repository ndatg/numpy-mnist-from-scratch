"""
dropout-400-hidden
~~~~~~~~~~~

Plot test and training accuracy per epoch of two [784, 400, 10] networks,
one without dropout and one with dropout p = 0.5, for the README.

Both runs: CrossEntropyCost, default_weight_initializer, eta = 0.1,
lmbda = 5.0, mini-batch 10, 60 epochs, seed 0. The numbers are in
dropout-400-hidden.csv next to this file. Training accuracy is measured on the
first 10,000 training images.

Usage, from any directory, with .venv active:

    python figures/dropout-400-hidden.py

Writes dropout-400-hidden.svg next to this file.
"""

# Standard library
import csv
import os

# Third-party libraries
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dropout-400-hidden.csv")
OUT = os.path.join(HERE, "dropout-400-hidden.svg")
NO_DROPOUT_COLOR = "#0072B2"  # blue
DROPOUT_COLOR = "#D55E00"     # vermillion, the pair is colorblind-safe
Y_LIMITS = (96.0, 100.0)      # the first epochs are below, the story is above


def read_runs():
    """Return the columns of dropout-400-hidden.csv as lists of numbers."""
    with open(DATA) as f:
        rows = list(csv.DictReader(f))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def main():
    # Stable ids in the SVG, so a rebuild gives a clean diff
    plt.rcParams["svg.hashsalt"] = "dropout-400-hidden"
    runs = read_runs()
    epochs = runs["epoch"]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    fig.patch.set_facecolor("white")   # readable in GitHub's dark theme too

    lines = [
        ("train_no_dropout", NO_DROPOUT_COLOR, "--", "no dropout, training"),
        ("test_no_dropout", NO_DROPOUT_COLOR, "-", "no dropout, test"),
        ("train_dropout", DROPOUT_COLOR, "--", "dropout 0.5, training"),
        ("test_dropout", DROPOUT_COLOR, "-", "dropout 0.5, test"),
    ]
    for key, color, style, label in lines:
        values = runs[key]
        ax.plot(epochs, values, color=color, linestyle=style, linewidth=1.6)
        # Label at the end of the line instead of a legend
        ax.annotate(f"{label}  {values[-1]:.2f}%", (epochs[-1], values[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=color)

    ax.set_xlim(1, epochs[-1])
    ax.set_ylim(*Y_LIMITS)
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy, %")
    ax.set_title("[784, 400, 10], λ = 5.0: with and without dropout",
                 fontsize=11)
    ax.grid(True, color="0.9")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
