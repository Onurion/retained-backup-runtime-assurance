# Initialisation and pre-takeoff admission

> The two ladders are separate campaigns and are never pooled. The first was pre-registered; the second was declared afterwards solely to narrow the boundary the first located.


## initial_admission_v1

| Scale | Offered | Not offered | Admitted | Gates |
| --- | --- | --- | --- | --- |
| x1 | 96 | 0 | 96 | - |
| x1.5 | 96 | 0 | 96 | - |
| x2 | 96 | 0 | 96 | - |
| x3 | 96 | 0 | 96 | - |
| x4 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |
| x6 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |

## initial_admission_refinement_v1

| Scale | Offered | Not offered | Admitted | Gates |
| --- | --- | --- | --- | --- |
| x3 | 96 | 0 | 96 | - |
| x3.2 | 96 | 0 | 96 | - |
| x3.4 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |
| x3.6 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |
| x3.8 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |
| x4 | 84 | 12 | 0 | {'terminal_set_inadmissible': 84} |

## Declared gates

- **terminal_set_inadmissible**: the goal hover terminal set cannot be certified under the declared uncertainty: the terminal dynamics or the actuator bounds fail, so there is no invariant set for a stopping continuation to end in
- **measurement_outside_certified_set**: the initial measurement, inflated by the measurement-error bound, does not lie inside the robust certified set
- **input_polytope_infeasible**: no command satisfies the barrier rows together with the magnitude and rate boxes at the initial state
- **outside_predecessor_set**: no admissible command keeps the successor inside the certified set for one sample
- **no_stopping_plan**: no finite-horizon stopping continuation exists from the initial state; this is the plan the coordinated prefix is later built on
- **no_backup_plan**: the non-coordinated backup configuration could not build its startup plan
- **no_coordinated_plan**: a stopping continuation exists but no coordinated prefix could be certified on top of it, usually because the terminal hover geometry cannot be separated

Observed: ['terminal_set_inadmissible']

