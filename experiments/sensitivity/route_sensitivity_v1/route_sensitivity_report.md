# Route-contract sensitivity

> Every attempted contract is recorded with its admission outcome. A setting that cannot produce an admissible contract is reported as such; it is not replaced by one that can.


| Factor | Setting | Attempts | Admitted | Rejected | Safe+goal | Unsafe | Fallback | Lost cont. | Deadlock | Waypts/agent |
|  --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | baseline | 14 | 14 | 0 | 14/14 | 0 | 0 | 0 | 0 | 3.0 |
| clearance | clearance_legacy | 5 | 5 | 0 | 4/5 | 0 | 0 | 0 | 1 | 2.0 |
| clearance | clearance_015 | 5 | 5 | 0 | 5/5 | 0 | 0 | 0 | 0 | 2.0 |
| clearance | clearance_035 | 5 | 5 | 0 | 5/5 | 0 | 0 | 0 | 0 | 2.0 |
| cohorts | cohorts_singleton | 14 | 14 | 0 | 0/14 | 0 | 0 | 0 | 14 | 3.0 |
| cohorts | cohorts_single_team | 14 | 14 | 0 | 14/14 | 0 | 0 | 0 | 0 | 3.0 |
| priority | priority_reversed | 14 | 14 | 0 | 14/14 | 0 | 0 | 0 | 0 | 3.0 |
| priority | priority_uniform | 14 | 14 | 0 | 14/14 | 0 | 0 | 0 | 0 | 3.0 |
| waypoints | waypoints_coarse | 14 | 14 | 0 | 5/14 | 0 | 0 | 0 | 9 | 1.0 |
| waypoints | waypoints_direct | 14 | 14 | 0 | 0/14 | 0 | 0 | 0 | 14 | 0.0 |

## Rejection reasons


## Settings not applicable to every family

- **clearance_legacy**: 9 rows skipped (the frozen generator for that family accepts no clearance parameter)
- **clearance_015**: 9 rows skipped (the frozen generator for that family accepts no clearance parameter)
- **clearance_035**: 9 rows skipped (the frozen generator for that family accepts no clearance parameter)
