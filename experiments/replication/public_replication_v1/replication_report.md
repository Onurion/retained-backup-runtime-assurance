# Public replication campaign

Campaign `wp2_public_replication_v1`, tier `replication`, 40 cases.


> Protected and replication results are reported side by side and are never combined. No denominator, interval or effect is computed across both campaigns. The protected column is read from the frozen protected analysis; the replication column from this campaign only.


## Conditions

| Condition | Cases | Safe+goal | Goals | Unsafe | Fallback | Deadlocks | Dense safe+goal | Exceptions |
|  --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P | 40 | 40 | 40 | 0 | 0 | 0 | 20/20 | 0 |
| N | 40 | 24 | 40 | 16 | 0 | 0 | 8/20 | 0 |
| D0 | 36 | 18 | 18 | 0 | 0 | 17 | 7/17 | 4 |
| L_DR | 40 | 34 | 34 | 0 | 4 | 6 | 14/20 | 0 |
| L_CE | 40 | 10 | 10 | 1 | 11 | 0 | 0/20 | 0 |

## Protected versus replication (never pooled)

| Condition | Campaign | Cases | Safe+goal | Goals | Unsafe | Deadlocks |
|  --- | --- | --- | --- | --- | --- | --- |
| P | protected | 211 | 211 | 211 | 0 | 0 |
| P | replication | 40 | 40 | 40 | 0 | 0 |
| N | protected | 211 | 130 | 211 | 81 | 0 |
| N | replication | 40 | 24 | 40 | 16 | 0 |
| D0 | protected | 211 | 90 | 90 | 0 | 95 |
| D0 | replication | 36 | 18 | 18 | 0 | 17 |
| L_DR | protected | 211 | 158 | 173 | 3 | 37 |
| L_DR | replication | 40 | 34 | 34 | 0 | 6 |
| L_CE | protected | 211 | 57 | 57 | 6 | 1 |
| L_CE | replication | 40 | 10 | 10 | 1 | 0 |

## Did the qualitative conclusions replicate?

- **YES** — The proposed architecture completes every case safely, with an executable certified continuation at every control sample. Observed: 40/40 safe+goal, 0 unsafe, 0 lost continuation.
- **YES** — Nominal route tracking violates a true constraint in a substantial fraction of cases. Observed: 16/40 unsafe.
- **YES** — Independent stopping preserves safety but loses progress, deadlocking in dense cases. Observed: 0 unsafe, 17/36 deadlocked, 18 goals.
- **YES** — The equal-responsibility HOCBF partially loses progress. Observed: 34/40 goals, 6 deadlocked.
- **YES** — The adapted acceleration-level circulation transfer performs poorly on routed second-order tasks. Observed: 10/40 goals.

## Raw-artifact verification

- manifest_present: True
- recomputed_rows: 196
- cases_checked: 196

Separation recomputed from the archived true state, per condition. The nominal condition runs with its safety filter disabled and is expected to violate separation.

| Condition | Checked | Pairwise separation respected |
| --- | --- | --- |
| P | 40 | 40/40 |
| N | 40 | 24/40 |
| D0 | 36 | 36/36 |
| L_DR | 40 | 40/40 |
| L_CE | 40 | 39/40 |
- integrity problems: 0
- recomputation disagreements: 0

Minimum true pairwise separation is recomputed from the archived true state, independently of the simulator's reported barrier values, and the two are cross-checked to 1 mm. Trajectories are stored as float32, so agreement is expected at about seven significant digits. The aggregate count mixes conditions and must be read per condition: the nominal condition has its safety filter disabled and is *expected* to violate separation, so an aggregate below 100% is the recomputation working, not failing.

