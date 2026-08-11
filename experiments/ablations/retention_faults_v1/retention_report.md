# Retention fault injection

> Every pair shares a case, an unavailability rate and a replayed schedule, so the comparison is genuinely paired. Rows sharing a base scenario are clustered, and the pooled interval accounts for that.

> Control condition holds: False

> The pre-registered control required both arms to complete every case at a zero unavailability rate. It did not hold: the solve-dependent arm lost its certified command in 4 cases with no injected fault. The cause is intrinsic replanning infeasibility, not the injection mechanism, and it is reported rather than reinterpreted.


| Rate | Arm | Completed | Executed | Loss causes | Faults absorbed (median) |
| --- | --- | --- | --- | --- | --- |
| 0 | retained | 16 | 16 | - | 0.0 |
| 0 | solve_dependent | 12 | 16 | {'intrinsic_infeasibility': 4} | 0.0 |
| 0.25 | retained | 16 | 16 | - | 2.0 |
| 0.25 | solve_dependent | 3 | 16 | {'injected_fault': 13} | 0.0 |
| 0.5 | retained | 16 | 16 | - | 2.5 |
| 0.5 | solve_dependent | 1 | 16 | {'injected_fault': 15} | 0.0 |
| 1 | retained | 16 | 16 | - | 4.0 |
| 1 | solve_dependent | 0 | 16 | {'injected_fault': 16} | 0.0 |

## Intrinsic infeasibility

```
{
  "cases": [
    "rf_n2_crossing_77462",
    "rf_n2_crossing_77463",
    "rf_n2_crossing_77464",
    "rf_n2_crossing_77465"
  ],
  "families": [
    "crossing"
  ],
  "meaning": "Replanning from the state reached at the first replanning point was genuinely infeasible, with nothing injected. An architecture that discards its suffix therefore loses the ability to act even when nothing goes wrong with the planner."
}
```
