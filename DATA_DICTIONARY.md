# Data dictionary

## Evidence-level records

Every campaign `summary.json` contains a protocol identifier, completion or
validation status, provenance, and per-condition rows. Common fields are:

| Field | Meaning |
| --- | --- |
| `case_id` | stable scenario identifier within its campaign |
| `condition` or `arm` | controller or ablation condition |
| `agents` | number of controlled vehicles |
| `goal_reached` / `completed_released_mission` | registered task-completion outcome |
| `safety_violation` | true-state violation under the campaign's registered safety metric |
| `fallback` / `safety_fallback` | uncertified fallback execution indicator |
| `deadlock` | safe failure to make the registered task progress |
| `exception` | explicit construction or runtime exception; never discarded |
| `minimum_pairwise_distance_m` | minimum true-state center-to-center separation in metres |
| `required_pairwise_distance_m` | registered robust separation requirement in metres |
| `maximum_action_limit_ratio` | maximum componentwise action usage divided by its limit |
| `maximum_slew_limit_ratio` | maximum componentwise command-change usage divided by its limit |
| `planning_*_ms`, `safety_solve_ms` | measured computation times in milliseconds |

Campaign-specific definitions and denominators are reported in the adjacent
`analysis.json`, generated LaTeX table, or `RESULTS_PROVENANCE.md`. Nulls are
retained when a metric is not defined; they are not converted to successes.

## Public raw trajectories

`experiments/replication/public_replication_v1/trajectories/*.npz` stores:

| Array | Meaning |
| --- | --- |
| `states` | true simulated state used for independent safety recomputation |
| `measured_states` | state available to the controller after measurement uncertainty |
| `actions_applied` | executed acceleration commands |
| `pairwise_barriers` | simulator pairwise barrier values |
| `obstacle_barriers` | simulator obstacle barrier values |
| `safety_solve_ms` | per-sample online safety computation time |
| `backup_plan_build_ms` | per-sample incremental planning work |
| `backup_plan_available` | retained certified continuation availability |
| `safety_fallback` | uncertified fallback indicator |
| `safety_deadline_miss` | historical field; manuscript claims use registered reporting-threshold language |
| `mission_action_admitted` | candidate-installation indicator |
| `mission_action_plan_certified` | candidate-certification indicator |

Array dtypes, byte sizes, and SHA-256 hashes are authoritative in
`trajectory_manifest.json`. `validate_release.py` checks every entry.

## Units and conventions

- position and distance: metres;
- velocity: metres per second;
- acceleration command: metres per second squared;
- time: seconds, except fields ending in `_ms`;
- angles: radians where present;
- ratios: dimensionless;
- boolean outcomes: explicit true/false, not inferred from missing data.

The controller is acceleration-command level. Steering, throttle, motor PWM,
and full rigid-body actuator dynamics are not represented by these fields.
