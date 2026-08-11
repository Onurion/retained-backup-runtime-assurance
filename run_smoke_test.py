"""Small end-to-end smoke test for a clean environment.

Runs a two-UAV crossing case and a two-UAV obstacle case on the dedicated smoke
seed band, regenerates one result table and one figure, and verifies the frozen
protected registry. It touches no protected artifact and consumes no holdout,
development or replication seed.

Usage
-----
    python run_smoke_test.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.campaign import (  # noqa: E402
    CaseSpec,
    bounds_from,
    generate_and_preflight,
    load_runtime,
    noise_from,
    route_generation_summary,
    run_row,
)
from ma_revision.planning_modes import arm_definitions, assert_arms_are_matched  # noqa: E402
from ma_revision.provenance import (  # noqa: E402
    PROTECTED_REGISTRY,
    campaign_directory,
    provenance_stamp,
    verify_protected_registry,
    write_json_guarded,
)

CAMPAIGN = "smoke_v1"
TIER = "development"
SEED_DOMAIN = "smoke"

CONTROLLER = {
    "mission_prefix_steps": 25,
    "handoff_lead_steps": 25,
    "expansion_quota_per_sample": 16,
    "terminal_guidance_slack_m": 0.02,
    "route_center_clearance_m": 0.25,
    "terminal_construction_slack_m": 0.02,
    "braking_gain": 3.0,
    "hocbf_robust_margin": 0.01,
}
UNCERTAINTY = {
    "position_error_inf_m": 0.005,
    "velocity_error_inf_mps": 0.01,
    "process_acceleration_inf_mps2": 0.03,
    "sample_period_seconds": 0.02,
}
CASES = (
    CaseSpec("smoke_n2_crossing_79000", 2, "crossing", 79000, 79050, 8.0),
    CaseSpec("smoke_n2_obstacle_79001", 2, "terminal_admissible_obstacle", 79001, 79051, 12.0),
)
ARMS = ("I", "S_DEADLINE")


def _figure(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)
    labels = [f"{row['case_id'].split('_', 2)[-1]}\n{row['condition']}" for row in rows]
    p99 = [row["extended"]["control_time"]["p99_ms"] for row in rows]
    work = [row["extended"]["maximum_uninterrupted_planning_block_ms"] for row in rows]
    axes[0].bar(range(len(rows)), p99, color="#3b6ea5")
    axes[0].set_xticks(range(len(rows)))
    axes[0].set_xticklabels(labels, fontsize=6)
    axes[0].set_ylabel("case p99 online control time (ms)")
    axes[1].bar(range(len(rows)), work, color="#a5553b")
    axes[1].set_xticks(range(len(rows)))
    axes[1].set_xticklabels(labels, fontsize=6)
    axes[1].set_ylabel("longest uninterrupted planning block (ms)")
    figure.suptitle("Smoke test: online computation", fontsize=9)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _table(rows: list[dict]) -> str:
    lines = [
        "# Smoke-test result table",
        "",
        "| Case | Arm | Safe+goal | Backup available | p99 control (ms) | Max plan block (ms) |",
        "| ---- | --- | --------- | ---------------- | ---------------- | ------------------- |",
    ]
    for row in rows:
        extended = row["extended"]
        lines.append(
            f"| {row['case_id']} | {row['condition']} | "
            f"{extended['safe_plus_goal_completion']:.0f} | "
            f"{extended['retained_backup_availability_fraction']:.3f} | "
            f"{extended['control_time']['p99_ms']:.3f} | "
            f"{extended['maximum_uninterrupted_planning_block_ms']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="skip the protected-registry check (offline artifact inspection only)",
    )
    arguments = parser.parse_args(argv)

    failures: list[str] = []

    if not arguments.skip_registry:
        if not PROTECTED_REGISTRY.exists():
            failures.append("protected registry missing; run protect_artifacts.py --build")
        else:
            report = verify_protected_registry()
            if report["missing"] or report["modified"]:
                failures.append(f"protected artifacts changed: {report}")
            else:
                print("protected registry: OK")

    runtime = load_runtime()
    arms = arm_definitions(CONTROLLER)
    assert_arms_are_matched(arms)
    bounds = bounds_from(runtime, UNCERTAINTY)
    noise = noise_from(runtime, UNCERTAINTY)

    records = []
    rows: list[dict] = []
    for case in CASES:
        record, scenario, params = generate_and_preflight(
            runtime,
            case,
            bounds,
            route_center_clearance=CONTROLLER["route_center_clearance_m"],
            terminal_construction_slack=CONTROLLER["terminal_construction_slack_m"],
        )
        records.append(record)
        if not record.admitted:
            failures.append(f"{case.case_id} was not admitted: {record.rejection_reason}")
            continue
        for name in ARMS:
            row = run_row(
                runtime,
                case,
                name,
                arms[name]["simulate"],
                scenario=scenario,
                params=params,
                bounds=bounds,
                noise=noise,
                learning_kwargs=arms[name]["learning"],
            )
            if row.exception:
                failures.append(f"{case.case_id} {name}: {row.exception}")
            rows.append(row.as_dict())
            print(f"{case.case_id} {name}: {'EXCEPTION' if row.exception else 'ok'}")

    directory = campaign_directory(TIER, CAMPAIGN)
    summary = {
        "protocol": "wp2_smoke_v1",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={"controller": CONTROLLER, "uncertainty": UNCERTAINTY},
            seed_domain=SEED_DOMAIN,
            notes="Clean-environment smoke test. Not evidence for any manuscript claim.",
        ),
        "route_generation_summary": route_generation_summary(records),
        "rows": rows,
        "failures": failures,
    }
    write_json_guarded(directory / "summary.json", summary)
    (directory / "smoke_table.md").write_text(_table(rows), encoding="utf-8", newline="\n")
    if rows:
        _figure(rows, directory / "smoke_figure.png")

    print(json.dumps(summary["route_generation_summary"], indent=2))
    print(f"wrote {directory / 'summary.json'}")
    print(f"wrote {directory / 'smoke_table.md'}")
    if rows:
        print(f"wrote {directory / 'smoke_figure.png'}")

    if failures:
        print("\nSMOKE TEST FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("\nsmoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
