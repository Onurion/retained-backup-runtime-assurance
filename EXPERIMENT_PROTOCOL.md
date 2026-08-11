# Experiment protocol

This document governs every experiment added by the `Analysis.pdf` revision. It
does not modify, reinterpret, or reopen the frozen protected campaign.

## 1. Standing rules

1. **The protected campaign is immutable.** Campaigns V1, V2 and V3 under
   `results/ma_isrl/wp2/manuscript_protected_*` are never resumed, rerun,
   repaired or extended. Their SHA-256 inventory is
   `experiments/protected/REGISTRY.json`; `python protect_artifacts.py --verify`
   checks it. Every new runner calls `assert_writable()` before opening an
   output file, which raises `ProtectedArtifactError` on any protected path.
2. **`src/ma_isrl/` is frozen.** The protected campaign binds its implementation
   identity to the SHA-256 of every file matched by `src/ma_isrl/*.py`. Editing
   or adding a file there would invalidate a completed campaign's recorded
   identity. All revision code lives in `src/ma_revision/`.
3. **Seed domains are disjoint and enforced in code.** See
   `experiments/README.md`. Non-protected tiers may not use 60000–64999.
   Historical development seeds 50000–59999 are retired.
4. **No tuning on protected or replication sets.** Development tuning happens
   only in `experiments/development/`. A replication or holdout configuration is
   frozen before its first row runs and is not adjusted afterwards.
5. **Denominators are reported.** Every route-generation attempt is recorded,
   whether or not the case reaches simulation. A reported success rate always
   discloses the attempted denominator.
6. **Timing claims name their host.** Wall-clock numbers are empirical
   observations on a declared host, never real-time guarantees.
7. **Timing campaigns run alone.** Two CPU-bound campaigns are never executed
   concurrently, because that would distort the wall-clock measurements of both.
8. **Negative results are retained.** A result that weakens the paper is
   reported, not removed.

## 2. Campaign register

| Campaign | Tier | Seeds | Purpose | Status |
| -------- | ---- | ----- | ------- | ------ |
| `manuscript_protected_v3` | protected | 60000–64999 | frozen confirmatory campaign, 211 cases | complete, immutable |
| `incremental_vs_synchronous_holdout_v1` | ablations | 70000–70999 | matched incremental vs synchronous (RQ3) | frozen, executed |
| `handoff_tolerance_v1` | sensitivity | 75000–75999 | alignment audit and predefined tolerance sweep | frozen, executed |
| `team_size_scaling_v1` | scaling | 76000–76999 | computational envelope, N = 2…16 | frozen |
| `predictive_baseline_v1` | ablations | 77000–77999 | proposed architecture vs receding-horizon robust tube MPC | frozen, executed |
| `uncertainty_sensitivity_v1` | sensitivity | 75100–75605 | uncertainty magnitude and worst-case realisations | frozen, executed |
| `public_replication_v1` | replication | 80000–84999 | independently seeded replication of the five primary conditions, with complete raw trajectories | frozen, executed |
| `independent_stop_fairness_v1` | ablations | 77300–77323 | whether the independent-stopping exceptions are construction or task failures | frozen, executed |
| `route_sensitivity_v1` | sensitivity | 77400–77423 | one-factor-at-a-time route-contract sweep | frozen, executed |
| `reset_tradeoff_v1` | ablations | derived from `predictive_baseline_v1` | reset tightness versus planning work | analysis only, no new rows |
| `initial_admission_v1` | sensitivity | 77204–77299 | pre-takeoff admission rate, timing and fail-closed behaviour over an uncertainty ladder | frozen, executed |
| `initial_admission_refinement_v1` | sensitivity | 77204–77299 | narrows the admission boundary the first ladder located; never pooled with it | frozen, executed |
| `smoke_v1` | development | 79000–79099 | clean-environment smoke test | not evidence |

Three campaigns draw from the shared `ablations` seed domain (77000–77999) and
occupy disjoint blocks within it: `predictive_baseline_v1` 77000–77203,
`independent_stop_fairness_v1` 77300–77323, `route_sensitivity_v1` 77400–77423,
`initial_admission_v1` and its refinement 77204–77299.
`route_sensitivity_v1` is filed under the `sensitivity` tier because it maps a
robustness envelope, while its seeds come from the `ablations` domain; the
runner declares both explicitly (`TIER`, `SEED_DOMAIN`) so the distinction is
visible rather than implicit. No seed is shared with the protected, holdout,
scaling or replication domains.

## 3. Matched incremental-versus-synchronous comparison

### 3.1 Why the predecessor was invalid

`run_wp2_manuscript_protected.py:463` built the synchronous condition with
`_proposed_kwargs(config, incremental=False)`. That helper drops the incremental
quota and handoff lead but leaves `coordinated_measurement_tube_reset_enabled=True`,
and `simulate_multi_uav` rejects that combination at `multi_uav.py:2916` with
*"measurement tube reset requires incremental planning"*. All 12 rows raised
`ValueError` before any simulation. No performance effect was estimable.

The protected campaign is not repaired. The replacement below is a separate,
clearly labelled dataset.

### 3.2 Matched design

The measurement-conditioned suffix reset is an incremental-only repair with no
synchronous counterpart, so it is disabled in **every** matched arm.

Shared across all matched arms (`ma_revision.planning_modes.MATCHED_KEYS`,
asserted by `assert_arms_are_matched` and by
`tests/test_incremental_vs_synchronous_matched.py`):

- dynamics, plant parameters, wind bias and control effectiveness;
- route contracts, scenarios and initial states;
- control period (20 ms) and horizon (`maximum_steps = 300`);
- uncertainty bounds and injected noise sequences;
- acceleration magnitude and slew limits;
- coordinated prefix length (25 samples) and terminal guidance slack (0.02 m);
- certification rules, safety filter kind and solver settings;
- compute environment (single-threaded BLAS, one process);
- evaluation metrics.

The only permitted differences
(`ma_revision.planning_modes.DIFFERENTIATING_KEYS`) are when planning work is
performed.

| Arm | Protocol |
| --- | -------- |
| `I` | Incremental: at most 16 retained horizon expansions per control sample; the retained certified suffix stays executable; installation only at the exact future state/action handoff. |
| `S_DEADLINE` | Synchronous, deployable: when the certified prefix is exhausted, the equivalent full plan is built in one blocking call at the current measurement, inside the same 20 ms control period. An unfinished construction is abandoned (`planning deadline exceeded`) and the retained suffix shifts. |
| `S_BLOCKING` | Synchronous, strongest: identical, except the per-sample planning budget is effectively unbounded, so no construction is ever abandoned for lack of time. The cost is measured as uninterrupted blocking time. |
| `I_UNBOUNDED` | Identity check: `I` with the same unbounded deadline bookkeeping as `S_BLOCKING`, used to confirm the incremental arm's execution does not depend on the budget. |
| `P_REFERENCE` | Deployed proposed controller (incremental **with** the reset). Reported separately; explicitly **not** part of the matched pair. |

### 3.3 Measured quantities

Task completion; safe-plus-goal completion; retained-backup availability; time
without an executable certified continuation; candidate acceptance and rejection
counts with reasons; per-sample planning work distribution; maximum uninterrupted
planning block; total expansions; maximum expansions per sample; control-loop
execution time with tails; exceedances of the declared 20 ms reporting
threshold; path length; time to goal; failure categories.

### 3.4 Interpretation rules, fixed in advance

- If incremental is better, quantify where and why.
- If the arms are similar, emphasise bounded per-sample work and preservation of
  an executable certified continuation — **not** general superiority.
- If a synchronous arm is better on some metric, retain the result and explain
  the architectural trade-off.
- Never claim incremental planning is always faster or more successful.

## 3a. Predictive-safe baseline

The comparators in the frozen campaign are reactive filters and an independent
stopping law. The predictive-safe comparator added here is a **centralised
receding-horizon robust tube predictive controller with a terminal safe set**,
selected over finite-horizon CBF planning because the repository already
certifies finite-horizon plans with exactly the constraint set a robust tube MPC
needs, and because finite-horizon CBF comparators already exist in the frozen
campaign as `L_DR` and `L_CE`.

**It is not a straw man.** It enforces whole-interval tube propagation under the
declared uncertainty, whole-interval pairwise and obstacle geometry, the velocity
envelope, acceleration-magnitude limits, acceleration-slew limits carried through
the certificate, and termination in the robust invariant hover set — the same
constraints the proposed method enforces. Two budgets are run, one of them
effectively unbounded, so "the baseline was starved of compute" is answerable.

The variable under study is the **commitment horizon**: how long the controller
executes an already-certified plan before re-solving. Setting it to the minimum
admissible two samples turns the shared machinery into a receding-horizon
controller re-solving every 40 ms.

Mismatches, all disclosed in `ma_revision.predictive_baseline.MISMATCHES`, in the
campaign summary, and in the manuscript: the replanning period is two samples not
one; the baseline shares the proposed method's certification code and is not an
independent optimiser-based MPC; it inherits a retained fallback, so fallback
availability is unity by construction in both arms and the counterfactual is
measured instead; episode durations are doubled for every arm so a slower
comparator is not truncated by a horizon tuned to its competitor; and the
measurement-conditioned reset, which exists only in the incremental path, is
bracketed by running the proposed controller both with and without it.

**Counterfactual accounting is asymmetric and is reported that way.** The number
of attempted plan constructions that did not install is a genuine counterfactual
for the predictive arm — its certified command *is* the fresh solve, so those are
samples at which it would have had none. For the proposed architecture the same
integer means a speculative candidate was correctly discarded, which by
construction never threatens its certified continuation. The two are not
tabulated as if comparable.

## 3b. Public replication campaign

Closes the protected campaign's largest artifact gap: it retains metrics and
planner telemetry but **not** state trajectories, so its results can be trusted
but not independently recomputed.

**Fidelity.** The five primary condition definitions are imported *verbatim* from
`run_wp2_manuscript_protected.py::_condition_kwargs`, not reimplemented, so the
replication cannot drift from the campaign it replicates. Controller settings,
uncertainty bounds and episode durations are identical. Only the seeds differ,
drawn from the disjoint public domain 80000–84999.

**Archived per executed row:** true and measured state sequences, applied
commands, the simulator's barrier values, raw per-sample online timing, and the
per-sample record of retained-continuation availability, uncertified fallback,
deadline events and candidate installation. A `trajectory_manifest.json` records
a per-file SHA-256.

Trajectories are float32: positions are of order metres and the smallest quantity
any claim depends on is a clearance of order millimetres, so about seven
significant digits is ample for verification. Exact bitwise reproduction comes
from re-running the recorded seed, which is deterministic and tested. The
archives themselves are the archival-deposit payload and are not git-tracked; the
manifest is, so integrity stays verifiable.

**Independent recomputation.** `analyze_public_replication.py` recomputes minimum
true pairwise separation directly from the archived true state, independently of
the simulator's reported barrier values, and cross-checks the two. This is what
distinguishes an archive from a log.

**Process discipline.** The configuration was frozen before execution. The
harness was smoke-tested on *development* seeds so no replication seed was
consumed during debugging. The runner refuses to re-run a completed replication.
No parameter was adjusted in response to any replication outcome.

**No pooling, ever.** Protected and replication results are reported side by
side. No denominator, interval or effect is computed across both campaigns;
`assert_no_tier_mixing` guards the replication's own statistics and a test
asserts the two keep separate denominators. Pre-registered qualitative
conclusions are scored individually, and any that fails to replicate is reported.

## 4. Handoff-tolerance sensitivity

Predefined sweep `{0, 1e-15, 1e-14, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6}` and
predefined perturbations `{0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4}` over six cases
(N = 2, 4, 6; both families) and three handoff leads (10, 25, 40 samples). The
sweep is fixed before execution and is not adjusted afterwards. The tolerance is
never tuned on the protected or replication sets.

## 5. Team-size scaling

N ∈ {2, 4, 6, 8, 10, 12, 16}, two seeds each, radial intersection and radial
obstacle families. Mission success is reported per size and is **not** claimed
for every size. The analytic work model in `ma_revision.planner_semantics` is
reported alongside the measurements so that growth in pairwise checks and
retained memory is attributable to code structure rather than inferred.

## 5a. Independent-stopping fairness audit

Twelve cases (N = 4, 6, 8; both families), three arms, **three repeats each**.
The repeats exist because the baseline's planning budget is derived from a
measured solve time, so a single run cannot distinguish a property of the
baseline from host jitter. The arms differ in exactly one respect:
`D0` runs at the deployed deadline, `D0_UNBOUNDED` at 10^6 ms, and `P` is the
deployed proposed controller at the deployed deadline as a control.

Fixed before execution: an exception whose message matches the slew-box
construction failure is classified `baseline_construction_failure` and excluded
from task outcomes; safety outranks liveness in the classification; and
reproducibility is judged on a signature that deliberately excludes wall-clock
quantities, which vary by design.

## 5b. Route-contract sensitivity sweep

One factor at a time from a fixed baseline, over four factors: obstacle
inflation used to place waypoints, cohort partition, engagement priority carried
by the start delays, and route resolution — the last including a **route-free**
setting in which the contract carries no waypoints at all.

Fixed before execution: every attempted contract is recorded with its admission
outcome, and a setting that cannot produce an admissible contract is reported as
such rather than replaced by one that can. Settings a scenario family cannot
express are marked *inapplicable* rather than counted as failures, so they do not
depress the wrong denominator. The route-free setting is a stress test, not a
proposed operating mode, and is interpreted as such.

## 5c. Initialisation and pre-takeoff admission

Ninety-six initial states (four team sizes, both families, twelve seeds each),
each offered to the deployed controller at every rung of a predefined
uncertainty ladder. Each row runs only long enough to build the startup plan and
apply the first command, because the mission is not what is being measured.

Fixed before execution: the ladder `{1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`; the seven
admission gates and their messages; and the rule that a seed whose route
contract cannot be generated is reported as `contract_not_generated`, never as
an admission failure. A rejection matching no declared gate is reported as
`unclassified_admission_failure` rather than folded into a neighbouring
category — the first execution found an undeclared gate this way.

A **second** ladder `{3.0, 3.2, 3.4, 3.6, 3.8, 4.0}` was declared after the
first located the boundary between 3.0 and 4.0, and runs as its own campaign.
The two are reported side by side and are never pooled.

## 6. Statistical protocol

- The **case** is the experimental unit. Control-sample counts are exposure.
- Zero-event intervals are exact Clopper–Pearson at case level.
- Paired comparisons use genuinely paired cases: a case enters a pairing only if
  every arm executed it without an exception.
- Effect sizes and 95 % percentile-bootstrap intervals accompany every p-value;
  bootstraps are seeded (`bootstrap_seed = 20260804`) and therefore deterministic.
- Multiplicity is controlled with Holm at familywise α = 0.05.
- A small p-value with many paired cases is never presented as evidence of
  general algorithmic superiority.

## 7. Failure categories

Reported separately and never merged:

| Category | Meaning |
| -------- | ------- |
| `safety_violation` | true pairwise or obstacle barrier became negative |
| `uncertified_fallback` | an uncertified emergency command was applied |
| `lost_certified_continuation` | no executable certified continuation at some sample |
| `deadlock` | motion stalled without completing the task |
| `goal_incomplete` / `waypoint_incomplete` | liveness failures |
| `actuation_magnitude_infeasible` / `actuation_slew_infeasible` | actuator limits exceeded |
| `simulator_exception` | the row raised before or during simulation |

Baseline construction failures, solver failures and implementation exceptions
are reported separately from conceptual task failures.
