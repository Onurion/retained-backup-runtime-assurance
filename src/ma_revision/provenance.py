"""Provenance, seed-domain and protected-artifact protection for campaigns.

The original protected (frozen) evaluation campaign must never be overwritten,
extended, tuned against, or silently mixed with new evidence.  This module is
the single enforcement point for those rules:

* :data:`PROTECTED_PATTERNS` marks the frozen artifacts.
* :func:`assert_writable` fails loudly before any write that would touch them.
* :data:`SEED_DOMAINS` gives every experiment tier a disjoint seed band, and
  :func:`assert_seed_in_tier` refuses a seed that belongs to another tier.
* :func:`provenance_stamp` records where a dataset came from, and
  :func:`assert_no_tier_mixing` lets analysis scripts refuse to combine
  protected and non-protected rows in one table.

Nothing here mutates or deletes an existing artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = ROOT / "experiments"
PROTECTED_REGISTRY = EXPERIMENTS_ROOT / "protected" / "REGISTRY.json"


class ProtectedArtifactError(RuntimeError):
    """Raised when an operation would modify a frozen protected artifact."""


class SeedDomainError(ValueError):
    """Raised when a seed is used outside the declared domain of its tier."""


class ProvenanceMixingError(RuntimeError):
    """Raised when datasets from different tiers are combined for one claim."""


# --------------------------------------------------------------------------
# Protected artifacts
# --------------------------------------------------------------------------

#: Repository-relative glob patterns that identify frozen protected artifacts.
#: These cover the completed V3 campaign, the two terminated earlier campaigns
#: whose partial records must also be preserved, their frozen configurations,
#: their hardware records, and their authorization files.
PROTECTED_PATTERNS: tuple[str, ...] = (
    "results/ma_isrl/wp2/manuscript_protected_v1/**",
    "results/ma_isrl/wp2/manuscript_protected_v2/**",
    "results/ma_isrl/wp2/manuscript_protected_v3/**",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v1.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v2.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v3.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v1.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v2.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v3.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_authorization_v1.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_authorization_v2.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_authorization_v3.json",
    "experiments/protected/**",
)

#: The protected campaign owns this scenario/noise seed range.  It is inherited
#: from ``manuscript_protected_v1.json`` and must never be reused.
PROTECTED_SEED_RANGE: tuple[int, int] = (60000, 64999)


def repo_relative(path: os.PathLike[str] | str) -> str:
    """Return a forward-slash repository-relative path string."""

    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError:
        return resolved.as_posix()
    return relative.as_posix()


def is_protected(path: os.PathLike[str] | str) -> bool:
    """Return whether ``path`` is inside the frozen protected artifact set."""

    relative = PurePathMatch(repo_relative(path))
    return any(relative.matches(pattern) for pattern in PROTECTED_PATTERNS)


class PurePathMatch:
    """Minimal glob matcher that understands the ``**`` suffix form used here."""

    def __init__(self, relative: str) -> None:
        self.relative = relative

    def matches(self, pattern: str) -> bool:
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            return self.relative == prefix or self.relative.startswith(prefix + "/")
        return self.relative == pattern


def assert_writable(path: os.PathLike[str] | str, *, action: str = "write") -> Path:
    """Fail loudly before an operation that would touch a protected artifact.

    Every new experiment runner calls this before opening an output file.  The
    protected campaign is one-way: it is never resumed, rerun, repaired, or
    extended, so there is deliberately no override argument.
    """

    resolved = Path(path)
    if is_protected(resolved):
        raise ProtectedArtifactError(
            f"refusing to {action} protected artifact {repo_relative(resolved)}; "
            "the frozen protected campaign is immutable — direct new output to "
            "experiments/development, experiments/replication, "
            "experiments/sensitivity, experiments/scaling or experiments/ablations"
        )
    return resolved


# --------------------------------------------------------------------------
# Experiment tiers and seed domains
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedDomain:
    """A disjoint scenario/noise seed band owned by one experiment tier."""

    tier: str
    scenario_start: int
    scenario_end: int
    noise_start: int
    noise_end: int

    def contains_scenario(self, seed: int) -> bool:
        return self.scenario_start <= int(seed) <= self.scenario_end

    def contains_noise(self, seed: int) -> bool:
        return self.noise_start <= int(seed) <= self.noise_end

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "scenario_seeds": [self.scenario_start, self.scenario_end],
            "noise_seeds": [self.noise_start, self.noise_end],
        }


#: Disjoint seed bands.  ``protected`` is inherited and frozen.  The remaining
#: bands are introduced by this revision and are chosen to avoid every seed
#: range consumed by the historical development campaigns (50000--59999) and by
#: the protected campaign (60000--64999).
SEED_DOMAINS: dict[str, SeedDomain] = {
    "protected": SeedDomain("protected", 60000, 62499, 62500, 64999),
    "holdout": SeedDomain("holdout", 70000, 70499, 70500, 70999),
    "development": SeedDomain("development", 72000, 72499, 72500, 72999),
    "sensitivity": SeedDomain("sensitivity", 75000, 75499, 75500, 75999),
    "scaling": SeedDomain("scaling", 76000, 76499, 76500, 76999),
    "ablations": SeedDomain("ablations", 77000, 77499, 77500, 77999),
    # Added after the original ablation band had already been consumed.  This
    # separate band prevents the replacement-required study from reusing any
    # protected, holdout, development, sensitivity, scaling or earlier
    # ablation case.
    "replacement_ablation": SeedDomain(
        "replacement_ablation", 85000, 85499, 85500, 85999
    ),
    "smoke": SeedDomain("smoke", 79000, 79049, 79050, 79099),
    "replication": SeedDomain("replication", 80000, 82499, 82500, 84999),
}

#: Directory tiers under ``experiments/``.  ``holdout`` and ``smoke`` datasets
#: are written under ``development`` and ``ablations`` respectively only when a
#: runner says so explicitly; the tier names below are the directory names.
EXPERIMENT_TIERS: tuple[str, ...] = (
    "protected",
    "development",
    "validation",
    "replication",
    "ablations",
    "sensitivity",
    "scaling",
)


def assert_seed_in_tier(seed: int, tier: str, *, kind: str = "scenario") -> int:
    """Refuse a seed that does not belong to ``tier``'s declared band."""

    if tier not in SEED_DOMAINS:
        raise SeedDomainError(f"unknown experiment tier {tier!r}")
    domain = SEED_DOMAINS[tier]
    ok = domain.contains_scenario(seed) if kind == "scenario" else domain.contains_noise(seed)
    if not ok:
        raise SeedDomainError(
            f"{kind} seed {seed} is outside the {tier} domain "
            f"{domain.as_dict()[kind + '_seeds']}"
        )
    low, high = PROTECTED_SEED_RANGE
    if tier != "protected" and low <= int(seed) <= high:
        raise SeedDomainError(
            f"{kind} seed {seed} lies in the protected range {PROTECTED_SEED_RANGE}"
        )
    return int(seed)


def campaign_directory(tier: str, campaign: str, *, create: bool = True) -> Path:
    """Return (and optionally create) the output directory for a campaign.

    Writing into ``experiments/protected`` is refused outright.
    """

    if tier not in EXPERIMENT_TIERS:
        raise ValueError(
            f"unknown experiment tier {tier!r}; expected one of {EXPERIMENT_TIERS}"
        )
    if not campaign or any(character in campaign for character in "\\/:"):
        raise ValueError("campaign name must be a single non-empty path segment")
    directory = EXPERIMENTS_ROOT / tier / campaign
    assert_writable(directory, action="create output directory in")
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


# --------------------------------------------------------------------------
# Hashing and environment capture
# --------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(payload: Any) -> bytes:
    """Serialise ``payload`` so that its hash is stable across runs."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload))


def implementation_hash(files: Sequence[os.PathLike[str] | str] | None = None) -> str:
    """Hash the simulator implementation so a dataset records what produced it."""

    if files is None:
        files = sorted((ROOT / "src" / "ma_isrl").glob("*.py"))
    entries = {repo_relative(path): sha256_file(path) for path in files}
    return sha256_json(entries)


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit or None


def environment_snapshot() -> dict[str, Any]:
    """Record the interpreter and library versions that produced a dataset."""

    snapshot: dict[str, Any] = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for name in ("numpy", "scipy", "matplotlib"):
        try:
            module = __import__(name)
        except ImportError:  # pragma: no cover - dependency always present in CI
            snapshot[name] = None
        else:
            snapshot[name] = getattr(module, "__version__", None)
    return snapshot


def provenance_stamp(
    *,
    tier: str,
    campaign: str,
    configuration: Mapping[str, Any] | None = None,
    configuration_path: os.PathLike[str] | str | None = None,
    seed_domain: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build the provenance block every new dataset must carry."""

    domain_key = seed_domain or tier
    if domain_key not in SEED_DOMAINS:
        raise ValueError(f"unknown seed domain {domain_key!r}")
    stamp: dict[str, Any] = {
        "provenance_version": 1,
        "tier": tier,
        "campaign": campaign,
        "seed_domain": SEED_DOMAINS[domain_key].as_dict(),
        "protected": tier == "protected",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "implementation_sha256": implementation_hash(),
        "environment": environment_snapshot(),
        "notes": notes,
    }
    if configuration is not None:
        stamp["configuration_sha256"] = sha256_json(configuration)
    if configuration_path is not None:
        stamp["configuration_path"] = repo_relative(configuration_path)
        stamp["configuration_file_sha256"] = sha256_file(configuration_path)
    return stamp


def write_json_guarded(path: os.PathLike[str] | str, payload: Any) -> Path:
    """Write JSON only after confirming the target is not protected."""

    target = assert_writable(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


# --------------------------------------------------------------------------
# Analysis-side guards
# --------------------------------------------------------------------------


def dataset_tier(payload: Mapping[str, Any], *, path: str = "<dataset>") -> str:
    """Return the tier recorded in a dataset, or classify a legacy dataset."""

    provenance = payload.get("provenance")
    if isinstance(provenance, Mapping) and "tier" in provenance:
        return str(provenance["tier"])
    # Legacy protected datasets predate this module.  They are identified by
    # the protocol name that the frozen runners wrote.
    protocol = str(payload.get("protocol", ""))
    if protocol.startswith("wp2_safety_manuscript_protected"):
        return "protected"
    raise ProvenanceMixingError(
        f"{path} carries no provenance block and is not a recognised protected "
        "dataset; regenerate it with a runner that stamps provenance"
    )


def assert_no_tier_mixing(
    datasets: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    claim: str,
) -> str:
    """Refuse to build one manuscript table from more than one tier."""

    tiers = {}
    for path, payload in datasets:
        tiers.setdefault(dataset_tier(payload, path=path), []).append(path)
    if len(tiers) > 1:
        detail = "; ".join(f"{tier}: {sorted(paths)}" for tier, paths in sorted(tiers.items()))
        raise ProvenanceMixingError(
            f"claim {claim!r} would mix experiment tiers ({detail}); protected, "
            "replication, development and sensitivity results must be reported "
            "separately"
        )
    if not tiers:
        raise ProvenanceMixingError(f"claim {claim!r} received no datasets")
    return next(iter(tiers))


# --------------------------------------------------------------------------
# Protected registry
# --------------------------------------------------------------------------


def _protected_files() -> list[Path]:
    files: list[Path] = []
    for pattern in PROTECTED_PATTERNS:
        if pattern.endswith("/**"):
            base = ROOT / pattern[:-3]
            if base.is_dir():
                files.extend(
                    item
                    for item in sorted(base.rglob("*"))
                    if item.is_file() and item.name != "REGISTRY.json"
                )
        else:
            candidate = ROOT / pattern
            if candidate.is_file():
                files.append(candidate)
    return files


def build_protected_registry() -> dict[str, Any]:
    """Hash every protected artifact that currently exists on disk."""

    entries = []
    for path in _protected_files():
        entries.append(
            {
                "path": repo_relative(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    entries.sort(key=lambda item: item["path"])
    return {
        "registry_version": 1,
        "description": (
            "SHA-256 inventory of the frozen protected campaign. These files are "
            "immutable: they are never resumed, rerun, repaired, or extended."
        ),
        "protected_seed_range": list(PROTECTED_SEED_RANGE),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entry_count": len(entries),
        "entries": entries,
    }


def verify_protected_registry(
    registry_path: os.PathLike[str] | str | None = None,
) -> dict[str, list[str]]:
    """Compare the on-disk protected artifacts against the recorded hashes."""

    path = Path(registry_path or PROTECTED_REGISTRY)
    registry = json.loads(path.read_text(encoding="utf-8"))
    recorded = {entry["path"]: entry["sha256"] for entry in registry["entries"]}
    present = {repo_relative(item): item for item in _protected_files()}
    report: dict[str, list[str]] = {"missing": [], "modified": [], "unregistered": []}
    for relative, digest in sorted(recorded.items()):
        if relative not in present:
            report["missing"].append(relative)
        elif sha256_file(present[relative]) != digest:
            report["modified"].append(relative)
    for relative in sorted(present):
        if relative not in recorded:
            report["unregistered"].append(relative)
    return report


__all__ = [
    "EXPERIMENTS_ROOT",
    "EXPERIMENT_TIERS",
    "PROTECTED_PATTERNS",
    "PROTECTED_REGISTRY",
    "PROTECTED_SEED_RANGE",
    "ProtectedArtifactError",
    "ProvenanceMixingError",
    "ROOT",
    "SEED_DOMAINS",
    "SeedDomain",
    "SeedDomainError",
    "assert_no_tier_mixing",
    "assert_seed_in_tier",
    "assert_writable",
    "build_protected_registry",
    "campaign_directory",
    "canonical_json",
    "dataset_tier",
    "environment_snapshot",
    "implementation_hash",
    "is_protected",
    "provenance_stamp",
    "repo_relative",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "verify_protected_registry",
    "write_json_guarded",
]
