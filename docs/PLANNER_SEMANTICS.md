# Planner semantics: what one horizon expansion is

This document formalises the unit of bounded online planning work used
throughout the manuscript. Every statement below is tied to a line in the
frozen implementation, and every count is verified by
`tests/test_planner_semantics.py`.

Reference code:

- `src/ma_isrl/wp2_backup_plan.py::_nominal_admission_plan_generator` (line 1076)
- `src/ma_isrl/wp2_backup_plan.py::IncrementalCoordinatedHandoffBuilder` (line 2132)
- `src/ma_isrl/multi_uav.py::simulate_multi_uav`, incremental branch (line 3579)

Work model: `src/ma_revision/planner_semantics.py`.

## 1. One expansion

**One expansion is one iteration of the loop `for step in range(maximum_steps)`
at `wp2_backup_plan.py:1341`, ending at the `yield None` on line 1544 (or at the
early `yield None; break` on lines 1542–1543 when terminal containment is first
achieved).**

An expansion performs exactly this work for a team of `N` agents and `M`
spherical obstacles:

| Operation | Line | Element count |
| --------- | ---- | ------------- |
| Acceleration reserve for the affine feedback | 1342 | `3N` |
| Route or braking desired command | 1375–1398 | `3N` |
| Pairwise stopping-point repulsion (dense difference tensor) | 1403–1410 | `N²` |
| Obstacle deficit and repulsion | 1420–1440 | `NM` |
| Slew box, clip, and clearance | 1441–1468 | `3N` |
| Tube-centre propagation by one sample | 1472–1480 | `6N` |
| Terminal containment / rate / geometry probe | 1498–1543 | `6N + N(N−1)/2 + NM` |

The per-expansion cost is therefore **quadratic in the team size**, because the
implementation forms the full `N × N` difference tensor and does not exploit any
neighbour structure. No asymptotic class is claimed beyond this element count.

`IncrementalCoordinatedHandoffBuilder.advance` (line 2241) calls `next()` on the
generator at most `expansion_quota` times per control sample. That is the
deterministic bound: **at most `q` retained horizon expansions per control
sample**, with `q = 16` in the evaluated configuration.

`tests/test_planner_semantics.py::test_expansion_count_is_the_plan_horizon`
confirms that a construction performs exactly one expansion per generated plan
step (98 expansions for a 98-step plan in the two-UAV crossing case).

## 2. What is retained across samples

The generator is a suspended Python coroutine. Between control samples it keeps:

| Array | Shape | float64 entries (N agents, `maximum_steps = 300`) |
| ----- | ----- | ------------------------------------------------- |
| `centers` | `(maximum_steps+1, N, 6)` | `1806 N` |
| `radii` (tube P-radii) | `(maximum_steps+1, N, 3)` | `903 N` |
| `actions` | `(maximum_steps, N, 3)` | `900 N` |
| `action_clearance` | `(maximum_steps, N, 3)` | `900 N` |
| `slew_clearance_values` | `(maximum_steps, N, 3)` | `900 N` |

Total retained planner state is `5409 N` float64 entries, i.e. about
`42.3 N` kilobytes — 84.5 kB for two vehicles, 338.1 kB for eight. Memory grows
linearly in both team size and `maximum_steps`.

Also retained: the immutable source plan reference, the frozen route request
(`targets`, `next_targets`, `active_agents`, `target_generation`), the handoff
step, and the running counters.

## 3. What is recomputed

**Nothing.** Resuming a suspended construction recomputes no previous step. This
is verified directly:
`tests/test_planner_semantics.py::test_retained_state_survives_between_advances_without_recomputation`
asserts that a construction spread over many `advance()` calls with `q = 3`
produces *bitwise identical* centres, actions, horizon and reason to a
single-shot construction of the same replacement.

A construction is discarded and started afresh only when the execution loop
detects that its premise no longer holds (`multi_uav.py:3582–3628`):

| Trigger | Recorded outcome |
| ------- | ---------------- |
| the active plan was replaced | `stale` — "source backup plan changed" |
| the handoff sample has already passed | `late` — "aligned handoff window missed" |
| the route request changed (cohort, waypoint indices, targets) | `stale` — "coordinated route request changed" |

## 4. Where certification happens

Certification is **not** spread across samples. Lines 1546 onwards run once,
vectorised over every generated step, in the same `advance()` call in which the
generator finishes. The quota bounds expansions; it does not bound
certification. This is stated explicitly in the code docstring
(`wp2_backup_plan.py:2136–2138`) and must be stated in the manuscript.

Exact certification check counts for a plan of `H` steps:

| Check | Count |
| ----- | ----- |
| Whole-interval pairwise clearance | `H · N(N−1)/2` |
| Whole-interval obstacle clearance | `H · N · M` |
| Whole-interval velocity envelope | `3 H N` |
| Acceleration magnitude clearance | `3 H N` |
| Acceleration slew clearance | `3 H N` |
| Terminal ellipsoid containment | `3 H N` |
| Terminal rate admissibility | `3 H N` |
| Terminal geometry (pairwise + obstacle) | `H · (N(N−1)/2 + N·M)` |

Geometry checks scale as `H·N²`; terminal checks scale as `H·N²` for geometry
and `H·N` for containment and rate.

## 5. Why an expansion or a candidate fails

Every reason string the construction can return, verbatim from the source:

| Reason | Meaning |
| ------ | ------- |
| `affine feedback exhausts the acceleration limit` | the tube radius consumes the whole acceleration authority |
| `admitted first action violates the acceleration reserve` | the inherited handoff command no longer fits the reserve |
| `feedback leaves no slew authority after the admitted command` | no rate budget remains for the affine correction |
| `planning deadline exceeded` | only reachable when a `computation_budget_ms` is supplied, i.e. in the synchronous protocol |
| `maximum horizon reached before terminal containment` | 300 steps produced no terminal-admissible tail |
| `backup tube violates pairwise clearance` | whole-interval inter-agent separation failed |
| `backup tube violates obstacle clearance` | whole-interval obstacle separation failed |
| `backup tube violates the velocity envelope` | component velocity bound failed |
| `backup tube violates the acceleration limit` | magnitude certification failed |
| `backup tube violates the acceleration slew limit` | rate certification failed |

Execution-level attempt outcomes recorded per candidate
(`multi_uav._coordinated_attempt_record`): `installed`, `invalid`, `late`,
`stale`, `handoff_rejected`, plus the reset outcomes `suffix_reset_installed`,
`suffix_reset_rejected`, `suffix_reset_invalid`.

## 6. Solver, tolerances and threading

- **Solver.** The coordinated planner itself contains no numerical optimiser: it
  is a deterministic affine-feedback rollout with interval arithmetic. The
  safety filter uses `scipy.optimize` (`multi_uav.py:2570`,
  `options={"ftol": 1e-10, "maxiter": 160}`) plus a structured witness/LP
  projection, and the terminal certificate is solved once offline per case.
- **Warm starting.** A retained construction is its own warm start: it resumes
  rather than restarting. Across candidates there is no warm transfer.
- **Infeasibility handling.** An invalid candidate is discarded; the retained
  suffix is unaffected and shifts by one sample.
- **Threading.** Candidate planning runs in the **same thread and process** as
  the control loop. "Asynchronous" here means *spread across control samples*,
  not concurrent, and not networked. Every runner pins
  `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`.
- **"Late".** A candidate is late when the execution loop reaches a sample index
  strictly greater than its reserved handoff step before the construction
  finished. Late candidates are discarded, never installed.

## 7. Initialisation

Before the first sample the execution loop builds a stopping plan and, in the
coordinated configuration, a coordinated pre-takeoff plan
(`multi_uav.py:3397–3445`). If either is invalid the run raises
`RobustAdmissionError` and no motion occurs. Startup construction time is
recorded separately as `coordinated_startup_plan_ms` and is excluded from online
timing.
