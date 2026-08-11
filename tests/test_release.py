from __future__ import annotations

import json
from pathlib import Path

import validate_release


ROOT = Path(__file__).resolve().parents[1]


def test_release_scientific_integrity() -> None:
    result = validate_release.validate()
    assert result["errors"] == []
    assert result["protected_rows"] == 1214
    assert result["public_trajectory_entries"] == 196
    assert result["replacement_rows"] == 24


def test_live_metadata_contains_no_action_placeholders() -> None:
    for relative in ("CITATION.cff", ".zenodo.json"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "AUTHOR ACTION" not in text
        assert "[" not in text or relative == ".zenodo.json"
    json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))


def test_public_metadata_is_journal_neutral() -> None:
    text = "\n".join(
        (ROOT / relative).read_text(encoding="utf-8")
        for relative in ("README.md", "CITATION.cff", ".zenodo.json")
    ).lower()
    assert "robotics and autonomous systems" not in text
    assert "ras reproducibility" not in text
    assert "ras-submission" not in text
    assert "0000-0002-3392-5523" in text
    assert "akgun@tau.edu.tr" in text


def test_submission_material_is_not_public() -> None:
    assert not (ROOT / "paper").exists()
    assert not (ROOT / "ZENODO_DEPOSITION_CHECKLIST.md").exists()
    assert not list(ROOT.rglob("*.docx"))


def test_release_does_not_ship_development_result_trees() -> None:
    results = ROOT / "results/ma_isrl/wp2"
    assert sorted(path.name for path in results.iterdir()) == [
        "manuscript_protected_v3"
    ]
