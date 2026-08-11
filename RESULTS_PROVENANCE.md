# Results provenance

Which dataset supports which claim, and which datasets may never be combined.

## 1. Evidence classes

| Class | Directory | May be tuned on | Role in the manuscript |
| ----- | --------- | --------------- | ---------------------- |
| **Protected confirmatory** | `results/ma_isrl/wp2/manuscript_protected_v3/` | never | primary confirmatory evidence, frozen |
| **Public replication** | `experiments/replication/public_replication_v1/` | never after freeze | independent repeat of the qualitative conclusions, with raw trajectories |
| **Matched ablation** | `experiments/ablations/` | never after freeze | mechanism isolation (RQ3) |
| **Sensitivity** | `experiments/sensitivity/` | never after freeze | robustness envelope, outside the guarantee |
| **Scaling** | `experiments/scaling/` | never after freeze | computational operating envelope |
| **Development** | `experiments/development/` | yes | never cited as evidence for a claim |

These classes are **never merged**. `ma_revision.provenance.assert_no_tier_mixing`
raises `ProvenanceMixingError` if one table is assembled from datasets of more
than one tier, and it is called by every analysis script.

## 2. Provenance stamp

Every dataset produced by the revision carries a `provenance` block recording:
tier; campaign; seed domain; configuration SHA-256; implementation SHA-256 over
`src/ma_isrl/*.py`; git commit; creation time; and the interpreter, platform and
library versions. Legacy protected datasets predate this block and are
identified by their `protocol` field
(`wp2_safety_manuscript_protected_*`) — `dataset_tier()` handles both and
refuses anything it cannot classify.

## 3. Claim-to-dataset map

| Claim | Dataset | Notes |
| ----- | ------- | ----- |
| 211/211 protected cases completed with zero safety, fallback, backup or deadline events | `manuscript_protected_v3/summary.json` | frozen; not rerun; SHA-256 in the registry |
| Nominal control unsafe in 81 cases; independent stopping deadlocked in 95 | same | same campaign, same cases |
| Circulation-embedded comparison | same | **adapted** acceleration-level transfer, not a source-faithful reproduction |
| Incremental vs synchronous planning | `experiments/ablations/incremental_vs_synchronous_holdout_v1/` | replaces the invalid protected `A_SYNC`; separate seeds; never merged with the protected campaign |
| Handoff alignment is exact; tolerance is not load-bearing | `experiments/sensitivity/handoff_tolerance_v1/` | 18/18 handoffs with residual exactly 0 |
| Computational operating envelope, N = 2…16 | `experiments/scaling/team_size_scaling_v1/` | describes the envelope; does not claim scalability. Coordination fails before computation: N = 10, 12 deadlock safely; N = 16 is refused at terminal preflight |
| Uncertainty magnitude and worst-case realisations | `experiments/sensitivity/uncertainty_sensitivity_v1/` | complete at 0.5x–1.5x under all four realisations; liveness (not safety) degrades at 2.0x |
| All five primary conclusions replicate on independent seeds | `experiments/replication/public_replication_v1/` | 40 cases x 5 conditions; reported beside the protected campaign, never pooled |
| The safety claim is recomputable from raw data | same, `trajectories/` + `trajectory_manifest.json` | separation recomputed from the archived true state agrees case for case with the reported metrics |
| Proposed architecture vs a predictive-safe baseline | `experiments/ablations/predictive_baseline_v1/` | receding-horizon robust tube MPC with a terminal safe set; ties on completion and safety; differs in computation and mission time |
| Route-generation denominators | route-generation blocks of every revision campaign | attempts, admissions and rejection reasons |
| The independent-stopping exceptions are construction failures, not task failures | `experiments/ablations/independent_stop_fairness_v1/` | 12 cases x 3 arms x 3 repeats; establishes the claim on three grounds and is not merged with the protected campaign it explains |
| The deployed independent-stopping baseline is not run-to-run reproducible | same | 10 of 12 cases vary across repeats; the unbounded-budget variant and the proposed architecture do not |
| Safety does not depend on the route contract | `experiments/sensitivity/route_sensitivity_v1/` | 113 rows over 10 settings: zero safety violations, zero uncertified fallbacks, zero lost certified continuations, including a contract carrying no waypoints at all |
| Progress does depend on the route contract | same | 0/14 route-free and 0/14 singleton cohorts against 14/14 at the baseline, all failing by safe deadlock. Clearance, cohort partition and waypoint resolution bind; engagement priority does not move completion at all |
| Admission succeeds at the deployed uncertainty and is fail-closed when it does not | `experiments/sensitivity/initial_admission_v1/` | 96/96 initial states admitted at the deployed bound; a rejected state produces no trajectory at all |
| The binding admission gate is the terminal hover set, not the initial state | same, plus `initial_admission_refinement_v1/` | every rejection observed came from terminal-set certification; the transition is uniform across initial states (all admitted at 3.2x, none at 3.4x) |
| Startup construction cannot be performed online | same | median 7.6 ms at N=2 rising to 45.7 ms at N=8, worst 63.8 ms, against a 20 ms control period |
| Reset tightness versus planning work | `experiments/ablations/reset_tradeoff_v1/` | derived from `predictive_baseline_v1`; both arms come from one campaign and one tier. Returns a null: the reset never fired, so it bounds idle cost rather than measuring benefit |

## 4. Superseded and invalid results

| Result | Status | Disposition |
| ------ | ------ | ----------- |
| Protected `A_SYNC` ablation (12 rows) | **invalid** — every row raised before simulation because the synchronous condition still enabled the incremental-only measurement tube reset | retained in the frozen campaign as an execution record; removed from every performance claim; replaced by the matched holdout campaign |
| Protected V1 campaign | terminated incomplete after 182 rows (concurrent-reader checkpoint fault) | not manuscript evidence; preserved |
| Protected V2 campaign | stopped correctly at 426/1214 rows on a frozen 20 ms maximum-time rule | not manuscript evidence; preserved |
| Manuscript handoff tolerance stated as `1e-10` | **incorrect** | the code uses `1e-12` for alignment and `1e-10` as a separate certificate arithmetic slack; the manuscript must distinguish them |

## 4a. Measurement defects found and corrected during this revision

Recorded because both would have produced misleading published numbers.

| Defect | Where | Effect | Correction |
| ------ | ----- | ------ | ---------- |
| Allocation tracing active during a timed run | first execution of `team_size_scaling_v1` | inflated six-vehicle p99 to 36.1 ms against 3.7 ms in the frozen campaign; two-vehicle p99 fell from 36 ms to 1.19 ms once removed | timing and memory are now measured in separate passes; the campaign was re-run and only the corrected run is reported |
| Frozen radial generator refuses N outside {6, 8} | first execution of `team_size_scaling_v1` | every N = 2, 4 case failed generation and N = 10, 12, 16 were unreachable | small teams use the matching frozen generators; larger teams use `ma_revision.scaling_scenarios.radial_case`, proven bit-identical to the frozen generator at N in {6, 8} by 17 tests |
| Unescaped underscore in a generated LaTeX table | `generated/scaling.tex` | `terminal_preflight_failure` would have failed to typeset | `_latex_escape()` applied to every generated cell |
| LaTeX `\ref` mangled into a carriage return by a scripted edit | `main.tex` | four cross-references would have typeset as literal text | repaired; `validate_artifacts.py` now fails on bare ref/label/input/cite fragments and stray carriage returns, verified against an injected defect |
| A certified *margin* plotted on a distance axis | first draft of the mechanism timeline | certified markers sat below the separation line and read as violations | converted to distance units and relabelled; the true minimum separation is drawn alongside |
| Instrumentation wrapper perturbing the quantity it measured | first `D0` reproducibility probe | some of the apparent run-to-run variation was induced by the tracing wrapper | re-measured uninstrumented; the finding survives at 2/12 cases reproducible |
| Replication verification reported as a single aggregate | `analyze_public_replication.py` | 179/196 conflated the deliberately unsafe nominal baseline with a verification failure | reported per condition; the test asserting a clean aggregate was itself wrong and was replaced |

## 4b. Replication outcome

All five conclusions registered before the campaign ran replicated on
independently drawn public seeds. Proportions, not counts, are comparable
because the denominators differ by design (211 protected cases against 40
replication cases), and the two are never pooled.

| Condition | Protected safe+goal | Replication safe+goal |
| --------- | ------------------- | --------------------- |
| P | 211/211 (100%) | 40/40 (100%) |
| N | 130/211 (61.6%) | 24/40 (60.0%) |
| D0 | 90/211 (42.7%) | 18/36 (50.0%) |
| L_DR | 158/211 (74.9%) | 34/40 (85.0%) |
| L_CE | 57/211 (27.0%) | 10/40 (25.0%) |

**A known defect also replicated.** The protected campaign recorded 13 of 211
`D0` rows raising a slew-box exception during baseline construction. The
replication recorded 4 of 40, with the identical message
(`candidate command violates the current slew box`). This confirms the
independent-stopping baseline's construction failure is a reproducible property
of that stopping law under the componentwise rate box, not an artefact of one
campaign. It is reported as a baseline-construction failure, separately from
conceptual task failure. A dedicated audit
(`experiments/ablations/independent_stop_fairness_v1/`) later established that
classification on three independent grounds rather than by assertion, and
localised the defect to the composition of the reactive filter with the
one-command admission plan. Repairing it requires unfreezing `src/ma_isrl` and
remains a stated author action.

**Where the replication differs.** `D0` and `L_DR` complete a somewhat larger
proportion of cases in the replication than in the protected campaign. With 36
to 40 cases the sampling uncertainty is wide enough to contain the protected
proportions, and no parameter was changed between the campaigns, so the
difference is reported as sampling variation rather than explained away.

## 5. Discrepancies between campaigns

Any qualitative difference between the protected campaign and the public
replication is reported and explained, never suppressed. Quantitative
differences in wall-clock timing between campaigns are expected whenever the
host, its load, or the library build differ, and are not evidence about the
algorithm.

## 6. Archival

The repository is prepared for archival deposit: pinned environment
(`requirements-lock.txt`), frozen configurations, scenario generators, complete
raw rows, planner-attempt telemetry, deterministic analysis scripts and figure
scripts. **Minting the DOI requires author action and is marked
`requires-author-review`. No DOI is invented here.**
