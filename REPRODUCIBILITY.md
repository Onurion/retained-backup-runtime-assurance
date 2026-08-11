# Reproducibility

## 1. Clean-environment install

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

Recorded environment (the host that produced every artifact under
`experiments/`):

| Component | Version |
| --------- | ------- |
| Python | 3.12.4 (CPython) |
| Platform | Windows-10-10.0.19045-SP0 |
| numpy | 1.26.4 |
| scipy | 1.11.4 |
| matplotlib | 3.8.2 |
| pytest | 9.0.3 |

Every runner pins `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`
before importing the simulator, so BLAS thread count does not vary results.

## 2. Smoke test

```bash
python run_smoke_test.py
```

This verifies the frozen protected registry, runs one two-UAV crossing case and
one two-UAV obstacle case in both a matched incremental and a matched
synchronous arm, regenerates a result table
(`experiments/development/smoke_v1/smoke_table.md`) and a figure
(`experiments/development/smoke_v1/smoke_figure.png`), and exits non-zero on any
failure. It runs in well under a minute and consumes only the dedicated smoke
seed band (79000–79099).

## 3. Tests

```bash
python -m pytest
```

`pyproject.toml` directs pytest's temporary and cache directories into
`.pytest_tmp/` inside the repository. This is a fix for a host-environment
fault, not a code change: on the recording host the user-wide `%TEMP%` tree and
an inherited read-only `.pytest_cache` both denied directory creation, which
made twelve `tmp_path` tests error during setup for reasons unrelated to the
software.

The default suite is deterministic: it asserts nothing about wall-clock speed.
One check measured the host rather than the algorithm --- that the 99th
percentile solve time stays under the control budget --- and on a loaded machine
it failed roughly once in fifteen hundred runs. A public command that fails
intermittently teaches its reader to disregard failures, so that assertion is
now opt-in:

```bash
MA_ISRL_HOST_TIMING=1 python -m pytest tests/test_multi_uav.py
```

What the check was really guarding is asserted unconditionally and without a
clock: no sample fell back, none missed its deadline, and every applied command
is finite. The reported timing figures in the paper come from the recorded
campaigns, not from the test suite.

## 4. Regenerating results

| Output | Command |
| ------ | ------- |
| Protected registry | `python protect_artifacts.py --build` |
| Protected verification | `python protect_artifacts.py --verify` |
| Matched planning holdout | `python run_incremental_vs_synchronous.py --execute` |
| Matched planning tables | `python analyze_incremental_vs_synchronous.py` |
| Handoff-tolerance sensitivity | `python run_handoff_tolerance_sensitivity.py --execute` |
| Team-size scaling | `python run_team_size_scaling.py --execute` |
| Predictive-safe baseline | `python run_predictive_baseline.py --execute` |
| Predictive-baseline tables | `python analyze_predictive_baseline.py` |
| Public replication campaign | `python run_public_replication.py --execute` |
| Public replication tables and figure | `python analyze_public_replication.py` |
| Frozen protected V3 tables (unchanged) | `python analyze_wp2_manuscript_protected_v3.py` |

The protected V3 campaign itself is **never** rerun. `protect_artifacts.py`
records the SHA-256 of all 32 frozen protected artifacts, and every new runner
calls `assert_writable()` before opening an output file, which raises
`ProtectedArtifactError` on any protected path.

## 5. What is deterministic

For a fixed `(scenario_seed, noise_seed)` pair on the pinned library stack, the
following are bitwise reproducible and are covered by
`tests/test_reproducibility.py`:

- true, measured and control states;
- nominal and applied commands;
- tube radii and every certificate margin;
- planner decisions: expansions per sample, candidate outcomes, handoff
  installation, prefix reuse, terminal-phase entry;
- every derived metric that is not a wall-clock quantity;
- all statistical outputs — bootstraps use a seeded `numpy.random.default_rng`
  (`bootstrap_seed = 20260804`), so re-running the analysis reproduces the
  intervals exactly.

The blocking synchronous protocol `S_BLOCKING` is also bitwise reproducible,
because raising the per-sample planning budget removes the wall-clock dependence
from its planning decisions.

## 6. What is not deterministic, and why

**Wall-clock timing.** Online control time, planning time and startup time
depend on the host, its load, thermal state, and library build. Timing numbers
must always be read together with the declared host. The manuscript reports
*"no observed control sample exceeded the stated reporting threshold on the
declared host"* — an empirical observation, not a real-time guarantee.

**The deadline-limited synchronous protocol `S_DEADLINE`.** This arm abandons a
construction that has not finished within the remaining control-period budget,
returning the reason `planning deadline exceeded`. Because that decision reads
the wall clock, `S_DEADLINE` trajectories can differ between runs on the same
seed when a construction finishes near the budget boundary. This is a genuine
property of the deployable synchronous protocol, not a defect in the
implementation, and it is one reason the matched comparison also reports
`S_BLOCKING`, which has no such dependence.

**Cross-platform floating point.** Bitwise equality is claimed only for the
pinned versions on the recorded platform. Different BLAS builds may change the
last bits of `scipy.optimize` solutions, which can move a certificate margin
across a tolerance boundary in rare cases. Qualitative conclusions are not
expected to change; exact digits may.

## 6a. Trajectory archives

The public replication campaign writes one compressed archive per executed row
under `experiments/replication/public_replication_v1/trajectories/`, together
with a git-tracked `trajectory_manifest.json` holding a per-file SHA-256.

The archives themselves are **not** git-tracked: they are the archival-deposit
payload and run to hundreds of megabytes. Two consequences, both intended:

- A fresh clone can verify the manifest's structure but not the archives'
  contents until the deposit is restored or the campaign is re-run.
  `analyze_public_replication.py` detects this and says so rather than silently
  skipping the check.
- Re-running `python run_public_replication.py --execute` regenerates archives
  whose *contents* are deterministic for the recorded seeds. Their compressed
  bytes, and therefore their SHA-256 values, may differ, because compression is
  not guaranteed byte-identical across library versions. Verify the recomputed
  physical quantities, not the archive digests, across environments.

Arrays are stored as float32. Positions are of order metres and the smallest
quantity any claim depends on is a clearance of order millimetres, so about seven
significant digits is ample. Exact bitwise state reproduction comes from
re-running the recorded seed, which is deterministic and covered by
`tests/test_reproducibility.py`.

## 7. Seed hygiene

Seed bands are disjoint by construction and enforced in code
(`ma_revision.provenance.assert_seed_in_tier`). See `experiments/README.md` for
the table. The protected band 60000–64999 is refused for every non-protected
tier, and historical development seeds 50000–59999 are retired and never
reissued.

## 8. Known environment issues

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `PermissionError: [WinError 5] ... pytest-of-<user>` | user-wide `%TEMP%` denies directory creation | already fixed by the repository-local `--basetemp` in `pyproject.toml` |
| `PytestCacheWarning: could not create cache path .pytest_cache` | inherited read-only cache directory | already fixed by the repository-local `cache_dir` |
| `ModuleNotFoundError: ma_isrl` / `ma_revision` | package not installed and `src/` not on the path | `python -m pip install -e .`, or run the root-level runners, which insert `src/` themselves |
