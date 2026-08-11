# Claim–evidence audit

Re-audited at commit `87e23dd` against `analysis_v3.pdf`. Supersedes the v2
audit.

Evidence classes: *formal proof*, *direct experiment*, *matched comparison*,
*ablation*, *sensitivity study*, *qualitative observation*, *assumption only*,
*unsupported*.

Ordered by (importance × evidential weakness).

| # | Principal claim | Where stated | Evidence provided | Evidence quality | Missing evidence | Risk | Recommended action |
| -: | --------------- | ------------ | ----------------- | ---------------- | ---------------- | ---- | ------------------ |
| 1 | Retention raises completion by 0.75 (95 % CI 0.64–0.86) over 64 paired cases | Abstract, RQ8, Table `tab:retention` | Matched ablation, 128 rows | **Matched comparison with an invalid interval.** The 64 pairs are 16 base scenarios × 4 fault rates; the bootstrap treated them as independent, so the interval answered the wrong question and "64 paired cases" misstates the unit | A cluster-aware interval, or per-rate paired effects reported separately | **Critical** — the number is in the abstract | Re-analyse clustering on base scenario. Report per-rate effects. Only then finalise the abstract. |
| 2 | Tube exit is a detected loss of assurance, not safe fail-closed behaviour | RQ7 prose (corrected) **and** `generated/sitl.tex` (stale) | Both interpretations are printed | **Self-contradictory in the compiled PDF** | Nothing new; the stale generated text must be regenerated | **Critical** | Fix `analyze_sitl_validation.py`, regenerate, verify the retracted phrases are absent everywhere. |
| 3 | Three ablation effects | `tab:ablations` | Frozen campaign, hand-transcribed | **Invalid** — three entries read `0.0 (0.0, 0.0)` | Exact bounds or an explicit "not estimable" | **Critical** | Generate the table from the analysis rather than by hand (also fixes the reproducibility-claim contradiction). |
| 4 | Retention preserves certified executability when a fresh plan is unavailable | Contribution 1, RQ8, abstract | Matched ablation with replayed fault schedules; retained arm never loses a certified command | **Matched comparison — genuinely strong for this claim** | Nothing for *this* wording | Low, once worded this way | Retain. This is the defensible version. |
| 5 | Retention enables continued progress through tasks requiring replacement | Implied by RQ8's framing and the abstract's "improves completion" | At fault rate 1.0 the retained arm completes 16/16 with **zero** successful replans | **Unsupported as implied.** These missions complete on the initial plan alone, so the experiment measures the cost of discarding a *sufficient* plan | Multi-stage cases where the initial plan cannot complete | **Major** | Narrow to claim 4's wording, or add multi-stage cases. Narrowing is sufficient and cheap. |
| 6 | The RQ8 fault model injects skipped, late and infeasible attempts | Runner docstring; planned Methods text | `attempt_succeeds = fault == "none"` — all three kinds are the same execution path | **Unsupported** — the taxonomy is cosmetic | Distinct implementations, or an honest single-mechanism description | **Major** | Collapse to one "attempt unavailable" fault and describe it as such. |
| 7 | Novelty relative to tube MPC, Simplex/RTA, backup-plan MPC | Related work, Table 1 | Prose distinctions; the two closest families uncited | **Assumption only** | Primary sources | **Critical** (novelty unassessable) | Author action. Unchanged and still blocking. |
| 8 | Conditional continuous-time safety for the acceleration-command model | Theorem 1, RQ1 | Exact-arithmetic theorem; 211 frozen cases; replication; recomputation from raw state; numerical reserve ≥5.15×10⁴ | **Formal proof + matched campaign — the paper's strongest evidence** | Floating-point bound (declined as disproportionate) | Low | Retain unchanged. |
| 9 | Safety does not depend on the route contract; progress does | RQ4 | 113-row one-factor sweep; zero safety violations under every setting including route-free | **Matched comparison + ablation — the paper's best experiment** | Broader map classes | Low | Retain unchanged. |
| 10 | Scheduling differs in placement, not amount, of work | RQ3 | Exact expansion counts, identical across arms (365,825; quota 16) | **Direct experiment — exact and host-independent** | Certification/solver operations uncounted | Moderate | Keep the precise wording ("bounds retained horizon expansions"). |
| 11 | The acceleration-command abstraction does not transfer to the modelled multirotor | RQ7 | 6-DoF harness, 0/32, tracking error ≈32× the declared bound | **Direct experiment — decisive for the interface question** | Nothing for this claim; it is a negative result correctly scoped | Low, once V-01 is fixed | Retain; shorten by ~⅓ as the report suggests. |
| 12 | Tube exits occur at exactly sample five for every team size | RQ7 prose | Constant across all 32 runs | **Direct experiment** — but `generated/sitl.tex` still calls it a median | Consistent wording | Minor | Same fix as claim 2. |
| 13 | The paper's scope is acceleration-controlled multi-robot systems | Title | Keyword says "multi-UAV safety"; contribution 1 says "A multi-UAV execution architecture" | **Internally inconsistent** | Nothing; wording only | Major | Fix keyword and contribution 1. Leave prior-work descriptions. |
| 14 | Jerk compatibility `j ≤ ε_a/τ` | RQ7 | Constant-jerk calibration, origin-constrained fit | **Direct experiment, first-order regime — already labelled as such** | Nonlinear validity | Low, as labelled | Retain. |
| 15 | Reproducibility: no table or figure value is transcribed by hand | Data and code availability | `reproduce.py --analysis` 14/14 | **Contradicted by `tab:ablations`**, which is hand-authored | Either generate that table or narrow the claim | Major | Generate it. |
| 16 | Reproducibility: full re-execution | Data and code availability | `--analysis` verified; `--all` disclosed as unverified | **Correctly bounded** | An end-to-end run | Moderate | Retain the honest wording. |
| 17 | Incremental planning improves completion | — | **Explicitly declined** | n/a | n/a | None | Retain the refusal. |
| 18 | Superiority over predictive control or runtime assurance | — | **Explicitly declined**; comparator is an internal ablation | n/a | Independent comparator | None while declined | Retain the refusal. |
| 19 | Hard real-time execution | — | **Explicitly disclaimed** | n/a | RTOS/WCET | None | Retain. |
| 20 | Scalability | RQ6 | Two cases per size, labelled illustrative | **Exploratory, properly bounded** | ≥10 per size | Low | Optional. |

## Summary

**Strongest evidence, unchanged:** the safety theorem plus frozen campaign (8),
the route-contract sweep (9), deterministic work counts (10), and the negative
6-DoF transfer result (11).

**The four claims now carrying the most risk are all recent additions or
oversights:** the RQ8 interval (1), the printed contradiction (2), the
hand-authored zero-width intervals (3), and the implied progression claim (5).

**Net position.** Items 2, 3, 6, 12, 13 and 15 are corrections costing no new
evidence. Item 1 needs re-analysis of existing data, not a new campaign. Item 5
can be discharged by narrowing the wording; adding multi-stage cases is optional
upside. Item 7 remains the only genuinely blocking gap and is author-only.

## Correction after implementation (2026-08-06)

Item 1 above says the row-level interval is "too narrow". Once the clustered
analysis was actually run, the corrected interval came out **+0.66 to +0.84**
against the row-level **+0.64 to +0.86** — that is, slightly *narrower*. Every
scenario behaves alike, so between-scenario variance is small and clustering
does not widen the interval here. The defect was real and the correction was
necessary, because the row-level interval assumed an independence that does not
hold and misnamed the experimental unit; but the direction of the change was not
what this audit predicted, and the claim's numerical strength is unaffected.

A second degeneracy, missed by this audit and by the report, surfaced during the
same work: at fault rate one every pair is discordant in the same direction, so
a percentile bootstrap returns a zero-width interval for the opposite reason to
item 3. It is now handled by an exact bound.

A third defect surfaced in claim 12. The manuscript stated that every 6-DoF case
exits at "exactly the fifth sample" and called that "a constant, not a median".
The recorded data show 26 of 32 at sample five and six at sample six. This audit
accepted the invariance claim because the report and the manuscript agreed on
it; neither had checked it against the campaign. It is corrected in the
manuscript, and the analyser now prints a constant only when the data are
constant.
