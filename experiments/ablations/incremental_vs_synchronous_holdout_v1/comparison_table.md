# Incremental versus synchronous coordinated planning

Holdout campaign `wp2_incremental_vs_synchronous_holdout_v1`, tier `ablations`, 64 paired cases.

> This dataset replaces the procedurally invalid protected `A_SYNC` ablation. The protected campaign is frozen and is not rerun; these results are reported separately and are never merged with it.


## Route-generation denominator

| Quantity | Value |
| -------- | ----- |
| Route-generation attempts | 64 |
| Admitted | 64 |
| Rejected | 0 |
| Generator failures | 0 |
| Terminal-preflight failures | 0 |
| Route-clearance failures | 0 |
| Manual exclusions | 0 |

## Planning comparison

| Metric | I | I_UNBOUNDED | P_REFERENCE | S_BLOCKING | S_DEADLINE |
| ---- | ---- | ---- | ---- | ---- | ---- |
| Cases | 64 | 64 | 64 | 64 | 64 |
| Safe + goal completion | 64/64 [0.944, 1.000] | 64/64 [0.944, 1.000] | 64/64 [0.944, 1.000] | 64/64 [0.944, 1.000] | 64/64 [0.944, 1.000] |
| Retained backup always available | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| Time without certified continuation (s) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Candidates accepted | 2495 | 2495 | 2495 | 2580 | 2579 |
| Candidates rejected | 708 | 708 | 708 | 0 | 16 |
| Total expansions | 365825 | 365825 | 365825 | 0 | 0 |
| Max expansions per sample | 16 | 16 | 16 | 0 | 0 |
| Case p99 control time (ms), median [max] | 1.665 [4.344] | 1.723 [4.216] | 1.723 [3.952] | 3.372 [10.821] | 3.455 [11.784] |
| Worst single control sample (ms) | 8.723 | 40.474 | 6.289 | 24.418 | 19.200 |
| Longest uninterrupted planning block (ms), median [max] | 3.729 [8.723] | 3.434 [40.474] | 3.504 [6.289] | 8.729 [24.418] | 9.219 [19.200] |
| Median per-sample planning work (ms), all samples | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Median planning work when the planner is active (ms) | 1.2003 | 1.2143 | 1.1985 | 4.9251 | 4.8357 |
| Planner-active fraction, median | 0.098 | 0.098 | 0.098 | 0.015 | 0.015 |
| Control samples above 20 ms | 0 (0 cases) | 1 (1 cases) | 0 (0 cases) | 6 (2 cases) | 0 (0 cases) |
| Time to goal (s), median | 18.23 | 18.23 | 18.23 | 16.01 | 16.02 |
| Total path length (m), median | 21.04 | 21.04 | 21.04 | 21.15 | 21.15 |

## Failure categories (case counts)

| Category | I | I_UNBOUNDED | P_REFERENCE | S_BLOCKING | S_DEADLINE |
| ---- | ---- | ---- | ---- | ---- | ---- |
| actuation_magnitude_infeasible | 0 | 0 | 0 | 0 | 0 |
| actuation_slew_infeasible | 0 | 0 | 0 | 0 | 0 |
| deadlock | 0 | 0 | 0 | 0 | 0 |
| goal_incomplete | 0 | 0 | 0 | 0 | 0 |
| lost_certified_continuation | 0 | 0 | 0 | 0 | 0 |
| safety_violation | 0 | 0 | 0 | 0 | 0 |
| simulator_exception | 0 | 0 | 0 | 0 | 0 |
| uncertified_fallback | 0 | 0 | 0 | 0 | 0 |
| waypoint_incomplete | 0 | 0 | 0 | 0 | 0 |

## Paired case-level effects (incremental minus comparator)

Negative differences favour the incremental arm. Effect sizes and intervals are reported beside p-values; a small p-value with many paired cases does not establish general algorithmic superiority.


### I minus I_UNBOUNDED

| Metric | Median paired difference | 95% CI | Improved/worsened | Wilcoxon p |
| ---- | ---- | ---- | ---- | ---- |
| case_p99_control_ms | -0.0025 | [-0.0253 to +0.0146] | 33/31 | 0.407 |
| case_max_planning_block_ms | 0.1560 | [+0.0032 to +0.3469] | 24/40 | 0.071 |
| time_to_goal_s | 0.0000 | [—] | 0/0 | n/a |
| total_path_length_m | 0.0000 | [—] | 0/0 | n/a |

Safe+goal completion risk difference: +0.0000 [-0.0457, +0.0457] over 64 paired cases.


### I minus P_REFERENCE

| Metric | Median paired difference | 95% CI | Improved/worsened | Wilcoxon p |
| ---- | ---- | ---- | ---- | ---- |
| case_p99_control_ms | -0.0145 | [-0.0315 to +0.0273] | 34/30 | 0.644 |
| case_max_planning_block_ms | 0.2186 | [+0.0034 to +0.3687] | 24/40 | 0.0179 |
| time_to_goal_s | 0.0000 | [—] | 0/0 | n/a |
| total_path_length_m | 0.0000 | [—] | 0/0 | n/a |

Safe+goal completion risk difference: +0.0000 [-0.0457, +0.0457] over 64 paired cases.


### I minus S_BLOCKING

| Metric | Median paired difference | 95% CI | Improved/worsened | Wilcoxon p |
| ---- | ---- | ---- | ---- | ---- |
| case_p99_control_ms | -1.6189 | [-2.1864 to +0.1148] | 40/24 | 0.000559 |
| case_max_planning_block_ms | -5.1072 | [-8.3219 to -4.2008] | 63/1 | 4.47e-12 |
| time_to_goal_s | 1.7200 | [+1.6200 to +1.9600] | 0/64 | 3.52e-12 |
| total_path_length_m | -0.0949 | [-0.1069 to -0.0708] | 64/0 | 3.53e-12 |

Safe+goal completion risk difference: +0.0000 [-0.0457, +0.0457] over 64 paired cases.


### I minus S_DEADLINE

| Metric | Median paired difference | 95% CI | Improved/worsened | Wilcoxon p |
| ---- | ---- | ---- | ---- | ---- |
| case_p99_control_ms | -1.5000 | [-2.3331 to +0.2419] | 40/24 | 0.000545 |
| case_max_planning_block_ms | -5.4997 | [-7.9936 to -4.0862] | 63/1 | 7.85e-12 |
| time_to_goal_s | 1.7200 | [+1.6200 to +1.9400] | 0/64 | 3.52e-12 |
| total_path_length_m | -0.0949 | [-0.1069 to -0.0708] | 64/0 | 3.53e-12 |

Safe+goal completion risk difference: +0.0000 [-0.0457, +0.0457] over 64 paired cases.

