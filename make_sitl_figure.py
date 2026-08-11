"""Compact SITL architecture and result figure (roadmap RM35).

Three panels, each answering one question a reader will have after the RQ7
table: where the lower-level loop sits relative to the certified supervisor,
how much acceleration the airframe fails to deliver, and where the certified
plant's tolerance boundaries lie.

Deterministic: fixed coordinates, data read from the recorded campaign only.

Usage
-----
    python make_sitl_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.sitl import (  # noqa: E402
    MultirotorParams,
    VehicleState,
    step_vehicle,
)

CAMPAIGN = ROOT / "experiments/validation/sitl_validation_v1"
OUT = ROOT / "artifacts/figures"

ASSURED = "#DDF4E6"
AIRFRAME = "#FFE3E0"
SENSING = "#DCEEFF"
EDGE = "#263238"
INK = "#172126"


def _box(ax, xy, width, height, text, face, fontsize=7.6):
    ax.add_patch(
        FancyBboxPatch(
            xy, width, height,
            boxstyle="round,pad=0.015,rounding_size=0.03",
            facecolor=face, edgecolor=EDGE, linewidth=1.0, zorder=2,
        )
    )
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center",
            fontsize=fontsize, color=INK, linespacing=1.25, zorder=3)


def _arrow(ax, start, end, colour=EDGE, style="-|>", width=1.1):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9,
                        color=colour, linewidth=width, shrinkA=0, shrinkB=0,
                        zorder=4)
    )


def panel_architecture(ax) -> None:
    """Two columns, short labels: the axis is narrow, so text must fit boxes."""

    ax.set_xlim(0, 6.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.set_title("(a) where the mismatch enters", fontsize=8.5, loc="left")

    width, height, font = 2.5, 0.80, 6.6
    left, right = 0.25, 3.55

    _box(ax, (left, 3.45), width, height,
         "Certified supervisor\n(frozen) commands $u_k$", ASSURED, font)
    _box(ax, (right, 3.45), width, height,
         "Reference $a_{\\mathrm{ref}}$ the\ncertificate assumes", ASSURED, font)
    _box(ax, (right, 2.05), width, height,
         "Attitude and thrust\ncascade", SENSING, font)
    _box(ax, (right, 0.65), width, height,
         "Rigid-body multirotor", AIRFRAME, font)
    _box(ax, (left, 0.65), width, height,
         "Measured state", SENSING, font)

    _arrow(ax, (left + width, 3.85), (right, 3.85))
    _arrow(ax, (right + width / 2, 3.45), (right + width / 2, 2.85))
    _arrow(ax, (right + width / 2, 2.05), (right + width / 2, 1.45))
    _arrow(ax, (right, 1.05), (left + width, 1.05))
    _arrow(ax, (left + width / 2, 1.45), (left + width / 2, 3.45))

    ax.text(left + width / 2, 2.55,
            "observation delay\ninjected here", fontsize=6.2, color="#B3261E",
            ha="center", va="center")
    ax.text(right + width / 2, 1.72,
            "command lag, mass, thrust\nand drag mismatch here",
            fontsize=6.2, color="#B3261E", ha="center", va="center")
    ax.text(6.35, 0.22,
            "gap:\n$a_{\\mathrm{achieved}}-a_{\\mathrm{ref}}$",
            fontsize=6.4, color="#B3261E", ha="right", va="center")


def panel_tracking(ax, airframe: MultirotorParams) -> None:
    """The transient the certificate does not budget for."""

    period = 0.02
    demand = np.array([1.0, 0.0, 0.0])
    state = VehicleState.hovering(np.zeros(3), np.zeros(3))
    times, achieved = [], []
    for step in range(40):
        state, value, _ = step_vehicle(state, demand, period, airframe)
        times.append(period * (step + 1))
        achieved.append(value[0])

    ax.plot(times, [demand[0]] * len(times), color="#2E7D32", linewidth=1.6,
            label="commanded")
    ax.plot(times, achieved, color="#B3261E", linewidth=1.6, label="achieved")
    ax.fill_between(times, achieved, [demand[0]] * len(times),
                    color="#B3261E", alpha=0.12)
    ax.axhspan(demand[0] - 0.03, demand[0] + 0.03, color="#2E7D32", alpha=0.25,
               label="certified band ($\\pm 0.03$)")
    ax.set_xlabel("time after a step demand (s)", fontsize=8)
    ax.set_ylabel("lateral acceleration (m/s$^2$)", fontsize=8)
    ax.set_title("(b) the airframe cannot deliver it in one sample",
                 fontsize=8.5, loc="left")
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.8, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25, linewidth=0.5)


def panel_tolerance(ax, analysis: dict) -> None:
    order = [
        ("di_nominal", "no perturbation"),
        ("di_delay_1", "delay 20 ms"),
        ("di_delay_2", "delay 40 ms"),
        ("di_delay_4", "delay 80 ms"),
        ("di_lag_20ms", "lag 20 ms"),
        ("di_lag_50ms", "lag 50 ms"),
        ("di_mass_p10", "mass $+10\\%$"),
        ("di_thrust_m10", "thrust $-10\\%$"),
        ("di_drag_bias", "drag 0.30"),
        ("sixdof_nominal", "6-DoF airframe"),
    ]
    labels, fractions, colours = [], [], []
    for key, label in order:
        entry = analysis["conditions"].get(key)
        if entry is None or not entry["executed"]:
            continue
        labels.append(label)
        fraction = entry["completed"] / entry["executed"]
        fractions.append(fraction)
        colours.append(
            "#2E7D32" if fraction == 1.0 else ("#B3261E" if fraction == 0.0 else "#E8A33D")
        )

    positions = np.arange(len(labels))
    ax.barh(positions, fractions, color=colours, height=0.62)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("fraction of cases retaining a certified continuation", fontsize=8)
    ax.set_title("(c) tolerance on the certified plant, and the airframe",
                 fontsize=8.5, loc="left")
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    for position, fraction in zip(positions, fractions):
        ax.text(min(fraction + 0.02, 0.93), position, f"{fraction:.0%}",
                va="center", fontsize=7.0, color=INK)


def main() -> int:
    analysis_path = CAMPAIGN / "analysis.json"
    if not analysis_path.is_file():
        raise SystemExit(
            "run run_sitl_validation.py and analyze_sitl_validation.py first"
        )
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))

    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11.0, 3.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.42)
    panel_architecture(fig.add_subplot(grid[0, 0]))
    panel_tracking(fig.add_subplot(grid[0, 1]), MultirotorParams())
    panel_tolerance(fig.add_subplot(grid[0, 2]), analysis)

    fig.savefig(OUT / "figure_6_sitl.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figure_6_sitl.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'figure_6_sitl.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
