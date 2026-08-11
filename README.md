# Retained-Backup Runtime Assurance: reproducibility package

This repository contains the code, configurations, data, tests, and analysis
artifacts accompanying the manuscript:

> Onur Akgün, “Retained-Backup Runtime Assurance with State–Action-Aligned
> Replanning for Acceleration-Controlled Multi-Robot Systems.”

The repository is intentionally independent of any journal or review venue.
Publication metadata can therefore be updated after the article is accepted
without changing the identity of this archived software release.

The package is narrower than the development repository. It contains the files
needed to inspect the implementation, verify the frozen claims, regenerate the
reported numerical tables and figures, and repeat the public experiments. It
excludes manuscript sources, submission correspondence, author photographs,
declaration forms, internal submission checklists, caches, obsolete drafts, and
development campaigns that are not evidence for the reported results.

## Scientific scope

The software implements a centralized sampled-data runtime-assurance
architecture for acceleration-controlled multi-robot systems. The executed
controller retains an immutable, robustly certified continuation ending in an
invariant hover. New coordinated candidates are constructed incrementally and
installed only at a reserved future handoff after state-and-previous-command
alignment, whole-interval tube, separation, actuation, slew, and terminal
checks.

The guarantee and experiments apply to the acceleration-command plant class
under the assumptions documented in the source and experiment protocol. They
do **not** establish a full-airframe multirotor guarantee. The included
six-degree-of-freedom harness is a scope test and reports violation of the
assumed acceleration-tracking bound.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/ma_isrl/` | controller, plant, safety certificate, simulator, and protected-protocol implementation |
| `src/ma_revision/` | provenance, retained-continuation, planning, analysis, and validation utilities |
| `configs/ma_isrl/wp2_coordinated_backup/` | frozen experiment and hardware-assumption configurations |
| `experiments/replication/public_replication_v1/` | independent public replication with raw trajectories and SHA-256 manifest |
| `experiments/ablations/` | matched mechanism-isolation campaigns |
| `experiments/sensitivity/` | uncertainty, route, admission, and handoff sensitivity campaigns |
| `experiments/scaling/` | team-size operating-envelope campaign |
| `experiments/validation/` | numerical-reserve and simulation-in-the-loop validation artifacts |
| `results/ma_isrl/wp2/manuscript_protected_v3/` | frozen confirmatory aggregate; protected seeds are not disclosed or rerun |
| `artifacts/generated/` | regenerated numerical tables |
| `artifacts/figures/` | regenerated analysis figures |
| `tests/` | mathematical, safety-critical, provenance, and release-integrity tests |
| `reproduce.py` | one-command regeneration from archived data |
| `validate_release.py` | archive-integrity and evidence gate |

`RESULTS_PROVENANCE.md` maps each numerical claim to one evidence class and
documents invalid or superseded results. Evidence classes are never pooled.

## Install

Python 3.10 or newer is required. From a clean virtual environment:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

## Verify the archive

```bash
python validate_release.py --allow-deposit-actions
python -m pytest
```

The first command verifies the protected-result checksum, registered row
counts, public trajectory sizes and SHA-256 hashes, license files, required
source files, and journal-neutral release metadata. The optional flag allows
the check to succeed before the public repository URL and Zenodo DOI exist; it
does not suppress scientific failures.

## Regenerate reported analyses, tables, and figures

```bash
python reproduce.py --analysis
```

This reads only archived results, regenerates the protected aggregate analysis
under `reproduced/protected_primary/`, updates `artifacts/generated/` and
`artifacts/figures/`, and reruns the integrity gate. It does not consume
protected seeds or execute a new confirmatory campaign.

For the fast integrity check only:

```bash
python reproduce.py --check
```

## Repeat the public experiments

Public campaigns use fixed configurations, disjoint seed domains, explicit
failure accounting, and guarded provenance. Each runner defaults to validation;
execution requires the explicit `--execute` flag. Examples:

```bash
python run_public_replication.py --validate
python run_public_replication.py --execute
python run_incremental_vs_synchronous.py --validate
python run_incremental_vs_synchronous.py --execute
python run_team_size_scaling.py --validate
python run_uncertainty_sensitivity.py --validate
```

Campaign execution can be computationally expensive. Run extensions in a clean
clone or select a new output directory; do not overwrite frozen confirmatory
evidence.

## Data interpretation

- `P` is the proposed retained-backup architecture.
- `N` is the nominal controller without the proposed assurance layer.
- `D0` is the independent-stopping reference; construction exceptions are
  counted separately from conceptual task failures.
- `L_DR` and `L_CE` are adapted acceleration-level comparison conditions, not
  source-faithful reproductions of cited methods.
- Completion, safety, construction failure, deadlock, and exception are
  distinct outcomes. Missing or failed trials are never silently discarded.
- The 211-case protected campaign and 40-case public replication are reported
  separately and are never pooled.

Read `DATA_DICTIONARY.md`, `EXPERIMENT_PROTOCOL.md`, `REPRODUCIBILITY.md`, and
`RESULTS_PROVENANCE.md` before reusing a metric.

## Citation

Use `CITATION.cff` to cite this software release. After the GitHub release is
archived, add its version-specific Zenodo DOI and repository URL to the CFF and
Zenodo metadata. The associated article citation can be added after acceptance;
no target journal is encoded in this release candidate.

## Author and contact

Onur Akgün  
Mechatronics Engineering, Faculty of Engineering  
Turkish-German University  
Şahinkaya Cad. No:106, 34820 Beykoz, Istanbul, Türkiye  
Email: akgun@tau.edu.tr  
ORCID: https://orcid.org/0000-0002-3392-5523

## License

Source code is licensed under the BSD 3-Clause License in `LICENSE`. Data,
generated figures/tables, and documentation are licensed under Creative
Commons Attribution 4.0 International as stated in `LICENSE-DATA`.
