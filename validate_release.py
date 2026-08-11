"""Validate the scientific and archival integrity of the release candidate.

Exit 0 means all scientific checks pass. Exit 2 means the archive is
scientifically valid but author/deposition actions remain. Exit 1 means a
scientific or structural check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROTECTED_SUMMARY = ROOT / "results/ma_isrl/wp2/manuscript_protected_v3/summary.json"
PROTECTED_SHA256 = "740d620cbdace0e74a2db6b9889b439d9d47a00912d6bfa274a335ef82a8f98c"
TRAJECTORY_MANIFEST = (
    ROOT
    / "experiments/replication/public_replication_v1/trajectory_manifest.json"
)
REPLACEMENT_SUMMARY = (
    ROOT / "experiments/ablations/replacement_required_v1/summary.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate() -> dict[str, Any]:
    errors: list[str] = []
    deposit_actions: list[str] = []
    required = [
        "README.md",
        "CITATION.cff",
        ".zenodo.json",
        "DATA_DICTIONARY.md",
        "RESULTS_PROVENANCE.md",
        "EXPERIMENT_PROTOCOL.md",
        "REPRODUCIBILITY.md",
        "LICENSE",
        "LICENSE-DATA",
        "requirements-lock.txt",
        "pyproject.toml",
        "artifacts/generated/terminal_certificate.tex",
        "artifacts/figures/figure_1_primary_outcomes.pdf",
        "src/ma_isrl/multi_uav.py",
        "src/ma_revision/provenance.py",
    ]
    missing = [item for item in required if not (ROOT / item).is_file()]
    if missing:
        errors.append("missing required files: " + ", ".join(missing))

    protected = _json(PROTECTED_SUMMARY)
    protected_hash = sha256(PROTECTED_SUMMARY)
    if protected_hash != PROTECTED_SHA256:
        errors.append(
            "protected summary SHA-256 mismatch: "
            f"expected {PROTECTED_SHA256}, got {protected_hash}"
        )
    if protected.get("status") != "complete":
        errors.append("protected V3 status is not complete")
    if len(protected.get("rows", [])) != 1214:
        errors.append("protected V3 does not contain exactly 1214 registered rows")

    manifest = _json(TRAJECTORY_MANIFEST)
    entries = manifest.get("entries", [])
    if manifest.get("entry_count") != 196 or len(entries) != 196:
        errors.append("public trajectory manifest does not contain 196 entries")
    total_bytes = 0
    bad_trajectories: list[str] = []
    base = TRAJECTORY_MANIFEST.parent
    for entry in entries:
        path = base / entry["path"]
        if not path.is_file():
            bad_trajectories.append(f"missing {entry['path']}")
            continue
        actual_bytes = path.stat().st_size
        total_bytes += actual_bytes
        if actual_bytes != entry["bytes"]:
            bad_trajectories.append(f"size mismatch {entry['path']}")
        elif sha256(path) != entry["sha256"]:
            bad_trajectories.append(f"SHA-256 mismatch {entry['path']}")
    if total_bytes != manifest.get("total_bytes"):
        errors.append(
            "public trajectory byte total mismatch: "
            f"expected {manifest.get('total_bytes')}, got {total_bytes}"
        )
    if bad_trajectories:
        errors.append("trajectory integrity failures: " + "; ".join(bad_trajectories))

    replacement = _json(REPLACEMENT_SUMMARY)
    if replacement.get("status") != "complete":
        errors.append("replacement-required campaign status is not complete")
    if len(replacement.get("rows", [])) != 24:
        errors.append("replacement-required campaign does not contain 24 rows")

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    zenodo = (ROOT / ".zenodo.json").read_text(encoding="utf-8")
    public_metadata = citation + "\n" + zenodo + "\n" + (ROOT / "README.md").read_text(encoding="utf-8")
    forbidden_venue_terms = ("Robotics and Autonomous Systems", "RAS reproducibility", "ras-submission")
    for term in forbidden_venue_terms:
        if term.lower() in public_metadata.lower():
            errors.append(f"journal-specific release metadata contains {term!r}")
    if "0000-0002-3392-5523" not in public_metadata:
        errors.append("author ORCID is missing from public metadata")
    if "akgun@tau.edu.tr" not in public_metadata:
        errors.append("author contact email is missing from public metadata")
    if "doi:" not in citation:
        deposit_actions.append("reserve and add the version-specific Zenodo DOI")
    if "repository-code:" not in citation and "url:" not in citation:
        deposit_actions.append("add the public GitHub repository URL")

    return {
        "status": "pass" if not errors else "fail",
        "protected_summary_sha256": protected_hash,
        "protected_rows": len(protected.get("rows", [])),
        "public_trajectory_entries": len(entries),
        "public_trajectory_total_bytes": total_bytes,
        "replacement_rows": len(replacement.get("rows", [])),
        "errors": errors,
        "deposit_actions": sorted(set(deposit_actions)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-deposit-actions",
        action="store_true",
        help="return success when only author/deposition actions remain",
    )
    args = parser.parse_args()
    result = validate()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["errors"]:
        return 1
    if result["deposit_actions"] and not args.allow_deposit_actions:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
