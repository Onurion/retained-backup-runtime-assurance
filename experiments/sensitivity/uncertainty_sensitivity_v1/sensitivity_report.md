# Uncertainty magnitude and realisation sensitivity

> Empirical robustness inside the declared uncertainty set. This is sensitivity under worst-case realisations, not a delay-robustness or mismatch-robustness guarantee.


## Completion and safety by scale and realisation

| Scale | Realisation | executed | safe+goal | violations | fallback | deadlocks | lost continuation | exceptions |
|  --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | uniform | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 0.5 | bound_constant | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 0.5 | bound_alternating | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 0.5 | bound_converging | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.0 | uniform | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.0 | bound_constant | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.0 | bound_alternating | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.0 | bound_converging | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.5 | uniform | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.5 | bound_constant | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.5 | bound_alternating | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 1.5 | bound_converging | 6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| 2.0 | uniform | 6 | 3/6 | 0 | 0 | 3 | 0 | 0 |
| 2.0 | bound_constant | 6 | 3/6 | 0 | 0 | 3 | 0 | 0 |
| 2.0 | bound_alternating | 6 | 3/6 | 0 | 0 | 3 | 0 | 0 |
| 2.0 | bound_converging | 6 | 2/6 | 0 | 0 | 4 | 0 | 0 |

## Not measured, and why

- **observation_delay**: No injection point: the simulator forms the measurement as true state plus a bounded additive sequence, and a d-sample delay is a trajectory-dependent transformation, not an additive sequence.
- **command_delay_and_actuator_lag**: No injection point: the applied command is integrated directly; a lag would have to be inserted inside the frozen execution loop.
- **disturbance_bound_mismatch**: Refused by construction: multi_uav.py:2988 rejects any declared or injected uncertainty exceeding the certificate bounds, which is the correct behaviour for the certificate but forecloses a bound-mismatch study through the public interface.
- **plant_planner_model_mismatch**: Not separable: the same UAVParams object supplies both the simulated plant and the certificate, so the two cannot be given different drag, effectiveness or wind values.
- **unblocking_change**: Each of the above needs a new keyword argument inside simulate_multi_uav. That file is frozen because the protected campaign binds its implementation identity to the SHA-256 of src/ma_isrl/*.py. Unblocking requires snapshotting the protected-era package, repointing the protected validators at the snapshot, and then extending the live simulator (requires-author-review).
