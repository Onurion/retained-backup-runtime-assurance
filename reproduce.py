"""Regenerate reported analysis artifacts from the archived evidence package."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
REPRODUCED = ROOT / "reproduced/protected_primary"


ANALYSIS_SCRIPTS = (
    "analyze_incremental_vs_synchronous.py",
    "analyze_predictive_baseline.py",
    "analyze_public_replication.py",
    "analyze_route_sensitivity.py",
    "analyze_independent_stop_fairness.py",
    "analyze_initial_admission.py",
    "analyze_reset_tradeoff.py",
    "analyze_sitl_validation.py",
    "analyze_retention_faults.py",
    "analyze_replacement_required.py",
    "analyze_protected_ablations.py",
    "audit_numerical_reserve.py",
    "generate_sitl_specification.py",
    "generate_terminal_certificate.py",
    "run_team_size_scaling.py",
    "run_uncertainty_sensitivity.py",
    "make_architecture_figure.py",
    "make_sitl_figure.py",
)


def run(command: list[str]) -> None:
    printable = " ".join(command)
    print(f"\n>>> {printable}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def regenerate() -> None:
    REPRODUCED.mkdir(parents=True, exist_ok=True)
    run(
        [
            sys.executable,
            "analyze_wp2_manuscript_protected_v3.py",
            "--output",
            str(REPRODUCED),
        ]
    )
    figures = ROOT / "artifacts/figures"
    figures.mkdir(parents=True, exist_ok=True)
    for stem in (
        "figure_1_primary_outcomes",
        "figure_2_timing_by_team",
        "figure_3_ablation_goal_completion",
    ):
        for suffix in (".pdf", ".png"):
            source = REPRODUCED / f"{stem}{suffix}"
            if source.is_file():
                shutil.copy2(source, figures / source.name)
    for script in ANALYSIS_SCRIPTS:
        run([sys.executable, script])
    run([sys.executable, "validate_release.py", "--allow-deposit-actions"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--analysis", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        run([sys.executable, "validate_release.py", "--allow-deposit-actions"])
    else:
        regenerate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
