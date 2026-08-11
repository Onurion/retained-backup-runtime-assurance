"""Create the manuscript architecture diagram as author-controlled vector artwork.

Deterministic by construction: fixed figure size, fixed coordinates, no sampling
and no layout solver. Re-running reproduces the same PDF content.

The diagram is organised around the distinction the paper is about. Its circled
numerals label the *stages* of Algorithm 1 in execution order; they are stage
labels, not algorithm line numbers, because ``algorithmic[1]`` numbers every
line and several stages span more than one. ``ALGORITHM_STAGES`` records the
correspondence explicitly so the figure and the caption cannot drift apart.

* the **assured path** (lower band) is executable at every control sample and
  produces the applied command whatever the planner is doing;
* the **speculative path** (upper band) constructs a candidate incrementally and
  can be abandoned at any point without consequence.

Nothing crosses from the speculative band to the assured band except through the
atomic, fully certified handoff.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/figures"

#: Circled numeral -> what it labels in Algorithm 1. The numerals are stage
#: labels in execution order, not line numbers; ``lines`` records which numbered
#: lines of the algorithm each stage covers.
ALGORITHM_STAGES = {
    "1": {"stage": "receive measurement", "lines": (1,)},
    "2/3": {"stage": "validate against the active tube; optional monotone reset",
            "lines": (2, 3, 4)},
    "4": {"stage": "read the retained command from the active plan", "lines": (5,)},
    "5": {"stage": "advance the candidate by at most q expansions",
          "lines": (6, 7, 8, 9, 10)},
    "6": {"stage": "certify at the future state/action handoff", "lines": (12,)},
    "7": {"stage": "atomically install, or record the rejection and discard",
          "lines": (13, 14, 16)},
    "8": {"stage": "apply the command under zero-order hold", "lines": (17,)},
    "9": {"stage": "terminal continuation once the horizon is reached",
          "lines": (18, 19)},
}

ASSURED = "#DDF4E6"
SPECULATIVE = "#EEE6FF"
SENSING = "#DCEEFF"
PLANT = "#FFE3E0"
NEUTRAL = "#EDF1F3"
EDGE = "#263238"
INK = "#172126"


def band(ax, xy, width, height, *, face, label, label_colour, align="left"):
    ax.add_patch(
        Rectangle(xy, width, height, facecolor=face, edgecolor="none",
                  alpha=0.35, zorder=0)
    )
    x = xy[0] + 0.10 if align == "left" else xy[0] + width - 0.10
    ax.text(
        x, xy[1] + height - 0.13, label, fontsize=9.0,
        color=label_colour, va="top", ha=align, style="italic", zorder=1,
    )


def box(ax, xy, width, height, text, *, face, fontsize=8.6, step=None):
    ax.add_patch(
        FancyBboxPatch(
            xy, width, height,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            facecolor=face, edgecolor=EDGE, linewidth=1.15, zorder=2,
        )
    )
    ax.text(
        xy[0] + width / 2, xy[1] + height / 2, text,
        ha="center", va="center", fontsize=fontsize, color=INK,
        linespacing=1.28, zorder=3,
    )
    if step is not None:
        ax.add_patch(
            plt.Circle((xy[0] + 0.13, xy[1] + height - 0.13), 0.11,
                       facecolor=EDGE, edgecolor="none", zorder=4)
        )
        ax.text(
            xy[0] + 0.13, xy[1] + height - 0.13, str(step),
            ha="center", va="center", fontsize=7.0, color="white",
            fontweight="bold", zorder=5,
        )


def arrow(ax, start, end, *, colour="#455A64", style="-|>", width=1.2,
          connection="arc3,rad=0.0"):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=11,
            color=colour, linewidth=width, shrinkA=0, shrinkB=0,
            connectionstyle=connection, zorder=6,
        )
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 5.9))
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 5.9)
    ax.axis("off")

    band(ax, (0.10, 3.05), 10.80, 2.65, face=SPECULATIVE,
         label="speculative path — may be discarded at any point, changes nothing",
         label_colour="#5E35B1")
    band(ax, (0.10, 0.30), 10.80, 2.75, face=ASSURED,
         label="assured path — executable at every control sample",
         label_colour="#2E7D32", align="right")

    # --- speculative path -------------------------------------------------
    box(ax, (0.35, 3.90), 2.05, 1.15,
        "Route contract\nordered waypoints,\ncohorts, priority", face=NEUTRAL)
    box(ax, (2.75, 3.85), 2.35, 1.25,
        "Incremental candidate\nconstruction\n$\\leq q$ retained horizon\n"
        "expansions per sample", face=SPECULATIVE, step=5)
    box(ax, (5.45, 3.85), 2.45, 1.25,
        "Certification at the $\\mathit{future}$\nstate/action handoff\n"
        "tube, geometry, magnitude,\nslew, terminal set", face=SPECULATIVE, step=6)
    box(ax, (8.25, 3.90), 2.40, 1.15,
        "Atomic install\nor discard\n(stale, late, infeasible)", face=SPECULATIVE,
        step=7)

    arrow(ax, (2.40, 4.47), (2.75, 4.47), colour="#5E35B1")
    arrow(ax, (5.10, 4.47), (5.45, 4.47), colour="#5E35B1")
    arrow(ax, (7.90, 4.47), (8.25, 4.47), colour="#5E35B1")

    # --- assured path -----------------------------------------------------
    box(ax, (0.35, 1.20), 1.90, 1.15,
        "Measurement $\\hat{x}_k$\nand applied\nprevious command", face=SENSING,
        step=1)
    box(ax, (2.55, 1.20), 1.95, 1.15,
        "Active-tube\nmembership check\n(optional monotone\nreset)", face=ASSURED,
        step="2/3")
    box(ax, (4.80, 1.20), 2.05, 1.15,
        "Retained certified plan\ncoordinated prefix +\nstopping suffix", face=ASSURED,
        step=4)
    box(ax, (7.15, 1.20), 1.60, 1.15,
        "Tube-feedback\ncommand\nunder ZOH", face=ASSURED, step=8)
    box(ax, (9.05, 1.20), 1.60, 1.15,
        "Acceleration-command\nmulti-robot plant", face=PLANT)

    arrow(ax, (2.25, 1.77), (2.55, 1.77), colour="#2E7D32")
    arrow(ax, (4.50, 1.77), (4.80, 1.77), colour="#2E7D32")
    arrow(ax, (6.85, 1.77), (7.15, 1.77), colour="#2E7D32")
    arrow(ax, (8.75, 1.77), (9.05, 1.77), colour="#2E7D32")

    # measurement feedback
    ax.plot([9.85, 9.85, 0.18, 0.18], [1.20, 0.62, 0.62, 1.77],
            color="#1565C0", linewidth=1.15, zorder=1)
    arrow(ax, (0.18, 1.77), (0.35, 1.77), colour="#1565C0")
    ax.text(5.0, 0.44, "true state evolves continuously; commands are held for "
            "$T = 0.02$ s", fontsize=8.4, color="#1565C0", ha="center")

    # --- the only crossing -------------------------------------------------
    arrow(ax, (9.45, 3.90), (6.20, 2.35), colour="#2E7D32", width=1.7)
    ax.text(8.35, 3.28,
            "the only crossing: install\nonly after complete certification",
            fontsize=8.2, color="#2E7D32", ha="center")

    arrow(ax, (5.30, 2.35), (3.55, 3.85), colour="#5E35B1",
          connection="arc3,rad=0.12")
    ax.text(4.30, 3.28,
            "the retained plan is the source state\nthe candidate is built from",
            fontsize=8.2, color="#5E35B1", ha="center")

    # the stopping suffix of the retained plan, drawn as what it guarantees
    box(ax, (2.55, 2.48), 1.95, 0.55,
        "Terminal continuation\nif nothing installs", face=ASSURED, fontsize=7.8,
        step=9)
    ax.plot([4.50, 4.68, 4.68], [2.75, 2.75, 2.10],
            color="#2E7D32", linewidth=1.2, zorder=6)
    arrow(ax, (4.68, 2.10), (4.82, 2.10), colour="#2E7D32")

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "figure_0_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figure_0_architecture.png", dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'figure_0_architecture.pdf'}")
    print(f"wrote {OUT / 'figure_0_architecture.png'}")


if __name__ == "__main__":
    main()
