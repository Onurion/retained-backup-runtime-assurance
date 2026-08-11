# Independent-stopping baseline fairness audit

## Diagnosis

- **filter_respects_rate_box**: _dynamic_bounds returns previous +/- rate*T intersected with the magnitude box, and the emergency path projects through project_action against the same previous command.
- **executed_commands_respect_rate_box**: Over the surviving prefix of a failing case, zero applied-command steps exceed the rate box and the largest observed step is exactly 1.0000 of the allowance.
- **not_compute_starvation**: The failure reproduces identically with an effectively unbounded planning budget, with the same clearance value.
- **originating_path**: Neither the terminal-hover path nor the emergency fallback is active at the failure. The observed overshoot is about 2.6 times the single-step allowance, consistent with an action that is rate-feasible with respect to the predicted next command rather than the command being applied now.
- **characterisation**: A baseline-construction defect in how the reactive filter is composed with the one-command admission plan, not evidence that slew-feasible independent stopping is impossible. It occurs before execution, so it never produces an unsafe or actuation-infeasible trajectory.
- **repair_blocked_because**: The composition lives inside simulate_multi_uav, and src/ma_isrl is frozen because the protected campaign binds its implementation identity to the SHA-256 of that directory.

## Failure categories, reported separately

| Category | D0 | D0_UNBOUNDED | P |
|  --- | --- | --- | --- |
| baseline_construction_failure | 5 | 6 | 0 |
| conceptual_task_failure | 4 | 0 | 0 |
| safety_failure | 0 | 0 | 0 |
| actuation_infeasibility | 0 | 0 | 0 |
| deadlock | 20 | 21 | 0 |
| other_exception | 0 | 0 | 0 |
| completed | 7 | 9 | 36 |

## Reproducibility across three repeats

| Arm | Cases | Reproducible | Varying |
| --- | --- | --- | --- |
| D0 | 12 | 2 | 10 |
| D0_UNBOUNDED | 12 | 12 | 0 |
| P | 12 | 12 | 0 |

D0 varying cases: is_n4_obstacle_77301, is_n4_obstacle_77303, is_n4_rrs_intersection_77300, is_n6_radial_intersection_77310, is_n6_radial_intersection_77312, is_n6_radial_obstacle_77313, is_n8_radial_intersection_77320, is_n8_radial_intersection_77322, is_n8_radial_obstacle_77321, is_n8_radial_obstacle_77323
