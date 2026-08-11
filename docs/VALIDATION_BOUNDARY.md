# Validation boundary

What this work does and does not establish. Written to be read alongside the
manuscript's limitations section, and kept deliberately specific so that a
reviewer can see the edge rather than infer it.

## 1. The plant

The simulated plant is a translational acceleration-command model: a per-axis
double integrator with linear drag `d`, command effectiveness `g`, a constant
modelled wind acceleration `w`, and a bounded process acceleration `δ`
(`main.tex` Eq. 1). Commands are held over a 20 ms zero-order-hold interval and
are limited in magnitude and in rate.

**Not represented anywhere in the codebase:** attitude states, rotor dynamics,
thrust-direction constraints, motor mixing, lower-level attitude or rate
tracking loops, actuator lag, communication, packet loss, and any estimator
other than an additive bounded measurement error at the sample instants.

The theorem's contract is that every one of those omitted effects must fit
inside the declared process-acceleration bound `ε_d = 0.03 m/s²` for the safety
argument to transfer to a physical vehicle. That is a strong requirement and the
paper does not claim it is met by any particular airframe.

## 2. What "software-in-the-loop" would require, and why it is not here

A full multirotor SITL is recorded as **not feasible with the current
repository**. The reasons are structural, not effort-related:

1. The certificate is expressed in acceleration-command coordinates. The tube
   propagation, whole-interval geometry, magnitude, slew and terminal conditions
   in `src/ma_isrl/wp2_backup_plan.py` are all derived from the model above.
   Substituting a multirotor plant changes every certificate constant, so it is
   a new theorem and a new campaign, not a new simulator back end.
2. There is no simulation interface to any multirotor stack. Declared
   dependencies are numpy, scipy and matplotlib. Adding PX4, ArduPilot, Gazebo
   or an equivalent introduces a large external platform dependency.
3. The frozen protected campaign would not transfer, so the confirmatory
   evidence base would have to be rebuilt.

Consequently the manuscript is scoped as an **acceleration-command supervisory
execution module**, and the title, abstract and conclusion say so.

## 3. Robustness studies: implemented, and blocked

### Implemented

| Study | Where | What it establishes |
| ----- | ----- | ------------------- |
| Handoff alignment audit and predefined tolerance sweep | `experiments/sensitivity/handoff_tolerance_v1/` | the alignment residual is exactly zero and the certificate does not depend on near-machine-precision equality |
| Injected misalignment sensitivity | same | a tolerated misalignment costs about 0.32× its own magnitude in pairwise clearance |
| Uncertainty magnitude sweep (bounds and noise scaled together) | `experiments/sensitivity/uncertainty_sensitivity_v1/` | the conservatism-versus-completion trade-off |
| Worst-case realisation patterns at the bound | same | whether the implementation attains the worst case the certificate reasons about, rather than only a random realisation |
| Team-size computational envelope, N = 2…16 | `experiments/scaling/team_size_scaling_v1/` | the measured operating envelope of the centralised architecture |

### Blocked, with the exact reason

| Study | Blocker |
| ----- | ------- |
| Observation delay (1–3 samples) | The simulator forms the measurement as the true state plus a bounded **additive sequence** (`multi_uav.py:3040`). A `d`-sample delay is a trajectory-dependent transformation, not an additive sequence, so there is no injection point. |
| Command delay and actuator lag | The applied command is integrated directly by `_rk4_step_with_process_acceleration`. A lag would have to be inserted inside the frozen execution loop. |
| Dropped measurement updates | Same: requires a branch inside the execution loop. |
| Disturbance-bound mismatch | Refused by construction. `multi_uav.py:2988` raises if declared or injected uncertainty exceeds the certificate bounds. That is correct behaviour for the certificate, and it forecloses a bound-mismatch study through the public interface. |
| Plant/planner model mismatch | Not separable. The same `UAVParams` object supplies both the simulated plant and the certificate, so they cannot be given different drag, effectiveness or wind. |

None of these is approximated by something that is not the effect in question.
An iterative fixed-point emulation of delay was considered and rejected: it does
not reproduce a delayed measurement, it produces a different trajectory whose
error sequence happens to resemble one, and reporting it as delay sensitivity
would be misleading.

**Unblocking path** (`requires-author-review`, because step 2 touches protected
verification code):

1. Snapshot the protected-era `src/ma_isrl/*.py` and the protected runners
   verbatim into `experiments/protected/implementation_v3/`, and register their
   hashes in `experiments/protected/REGISTRY.json`.
2. Repoint `run_wp2_manuscript_protected*.py`'s `IMPLEMENTATION_FILES` at that
   snapshot, documenting the substitution, so the completed campaign's
   implementation identity remains independently verifiable.
3. Extend the live simulator with `observation_delay_samples`,
   `command_delay_samples`, `actuator_time_constant`,
   `measurement_dropout_probability` and a separate `plant_params` argument, and
   add the corresponding tests.

## 4. Language the evidence supports

| Do not write | Write instead |
| ------------ | ------------- |
| "bounded online planning" | "a deterministic bound on retained horizon expansions per control sample" |
| "real-time guarantee" | "no observed control sample exceeded the stated reporting threshold on the declared host" |
| "multi-UAV safety" | "conditional safety for the specified translational acceleration-command model under the stated bounds" |
| "finite progress" | "route-conditioned goal completion in the evaluated task families" |
| "deadlock resolution" | "repair of matched independent-stopping failures in the evaluated dense scenarios" |
| "outperforms circulation-CBF" | "the disclosed acceleration-level transfer performed poorly on the routed second-order tasks; this is not a refutation of the source method" |
| "delay-robust" | "sensitivity under worst-case disturbance and estimator-error realisations" — delay is **not** measured |
| "scalable" | "the measured operating envelope for N = 2…16" |

## 5. Statistical boundary

The experimental unit is the **case**. Control-sample counts are exposure, not
trials: consecutive samples within a trajectory are strongly dependent, so a
sample-denominator zero-event interval is descriptive and is not a safety
probability. Timing comparisons describe one Python implementation on one
declared host and do not establish general algorithmic computational
superiority.
