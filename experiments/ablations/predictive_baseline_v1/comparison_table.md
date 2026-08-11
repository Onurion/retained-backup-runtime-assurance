# Proposed architecture versus a receding-horizon robust predictive baseline

Campaign `wp2_predictive_baseline_v1`, tier `ablations`, 16 paired cases.


## Documented mismatches

- Replanning period is two control samples (40 ms), not one: the frozen simulator rejects a commitment horizon below two samples, and the prefix length is the replanning period.
- The baseline shares the proposed method's plan parameterisation and certification code; it is not an independently implemented optimiser-based MPC, and no claim is made about one.
- The baseline inherits a retained fallback, because the frozen execution loop always shifts the retained suffix when a fresh candidate is unavailable and offers no switch to disable it. Fallback availability is therefore 1.0 by construction in both arms; the counterfactual is measured instead.
- Episode durations are doubled for every arm, because the protected durations were chosen for the proposed controller and a slower comparator would otherwise be truncated by a horizon tuned to its competitor.
- The measurement-conditioned suffix reset exists only in the incremental path, so the campaign runs the proposed controller both with it (P) and without it (P_NORESET) rather than leaving it as an uncontrolled difference.

## Comparison

| Metric | P | P_NORESET | RH_RMPC | RH_RMPC_UNBOUNDED |
| ---- | ---- | ---- | ---- | ---- |
| Cases | 16 | 16 | 16 | 16 |
| Safe + goal | 16/16 | 16/16 | 16/16 | 16/16 |
| Dense safe + goal | 4/4 | 4/4 | 4/4 | 4/4 |
| Plan constructions attempted | 796 | 796 | 14430 | 14420 |
| Constructions not installed | 148 | 148 | 1 | 0 |
| Counterfactual uncertified samples (predictive arms only) | n/a by design | n/a by design | 1 | 0 |
| Median case p99 (ms) | 1.689 | 1.685 | 4.036 | 3.758 |
| Worst sample (ms) | 5.640 | 16.635 | 17.530 | 59.139 |
| Samples > 20 ms | 0 | 0 | 0 | 3 |
| Planner-active fraction | 0.099 | 0.099 | 0.217 | 0.217 |
| Total planning work (ms, median) | 563.1 | 557.8 | 1862.8 | 1935.7 |
| Time to goal (s, median) | 25.92 | 25.92 | 40.32 | 40.32 |
| Path length (m, median) | 21.09 | 21.09 | 21.35 | 21.35 |

## Failure categories (case counts)

| Category | P | P_NORESET | RH_RMPC | RH_RMPC_UNBOUNDED |
| ---- | ---- | ---- | ---- | ---- |
| actuation_magnitude_infeasible | 0 | 0 | 0 | 0 |
| actuation_slew_infeasible | 0 | 0 | 0 | 0 |
| deadlock | 0 | 0 | 0 | 0 |
| goal_incomplete | 0 | 0 | 0 | 0 |
| lost_certified_continuation | 0 | 0 | 0 | 0 |
| safety_violation | 0 | 0 | 0 | 0 |
| simulator_exception | 0 | 0 | 0 | 0 |
| uncertified_fallback | 0 | 0 | 0 | 0 |
| waypoint_incomplete | 0 | 0 | 0 | 0 |
