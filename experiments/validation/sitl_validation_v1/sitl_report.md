# 6-DoF SITL validation and perturbation tolerance

> The 6-DoF and certified-plant conditions answer different questions and are never pooled. Perturbation rows are read only if the certified-plant control completed every case.

> Control clean: True


| Condition | Plant | Completed | Executed | Exit sample | Max tracking err |
| --- | --- | --- | --- | --- | --- |
| sixdof_nominal | sixdof | 0 | 32 | 5 [5--6] | 0.9712309629931904 |
| di_nominal | double_integrator | 32 | 32 | --- | 0.005503062432827541 |
| di_delay_1 | double_integrator | 32 | 32 | --- | 0.005701058172526159 |
| di_delay_2 | double_integrator | 0 | 32 | 7 [7--8] | 0.0031304332126959053 |
| di_delay_4 | double_integrator | 0 | 32 | 5 [5--6] | 0.0022052835383905896 |
| di_lag_20ms | double_integrator | 32 | 32 | --- | 0.005514656988318872 |
| di_lag_50ms | double_integrator | 0 | 32 | 8 [7--9] | 0.0021639253988388063 |
| di_mass_p10 | double_integrator | 12 | 32 | 20 [19--25] | 0.2708145578089913 |
| di_thrust_m10 | double_integrator | 10 | 32 | 19 [18--26] | 0.298248439160998 |
| di_drag_bias | double_integrator | 8 | 32 | 32 [29--43] | 0.26753980634060476 |

## Abstraction gap

- **declared_process_bound_mps2**: 0.03
- **observed_tracking_error_mps2**: {'count': 32, 'mean': 0.960751680698148, 'median': 0.9712309629931904, 'p75': 1.0172733418073436, 'p95': 1.0675422470874683, 'p99': 1.0922173990321322, 'max': 1.1012429179312275, 'min': 0.7164693915440531}
- **ratio_to_declared_bound**: {'count': 32, 'mean': 32.0250560232716, 'median': 32.37436543310635, 'p75': 33.90911139357812, 'p95': 35.58474156958228, 'p99': 36.40724663440441, 'max': 36.70809726437425, 'min': 23.882313051468437}
- **commanded_jerk_mps3**: {'count': 32, 'mean': 14.162535889469021, 'median': 14.48619472749306, 'p75': 14.856229205253884, 'p95': 15.372259021123357, 'p99': 15.46374817148217, 'max': 15.503868447799345, 'min': 10.545862054138619}
- **peak_error_to_peak_jerk_ratio_s**: {'count': 32, 'mean': 0.06791344449473485, 'median': 0.06739912726184534, 'p75': 0.06875413621994016, 'p95': 0.07586505488526125, 'p99': 0.07925416904870362, 'max': 0.0801202286742319, 'min': 0.06132746001942963}
- **airframe_calibration**: {'attitude_time_constant_s': 0.11156951913418454, 'calibration_jerks_mps3': [0.5, 1.0, 2.0, 4.0], 'steady_deficits_mps2': [0.06176136993436868, 0.12267434810020081, 0.23889902424975107, 0.4348748000086335], 'max_fit_residual_mps2': 0.01575998598138198, 'method': 'least squares through the origin of steady acceleration deficit against constant commanded jerk, low-jerk ramps only'}
- **max_trackable_jerk_mps3**: 0.2688906453376305
- **safety_margin_preserved**: True
- **note**: The tracking error is the acceleration the airframe failed to deliver within one sample, not a position error. Physical separation was never lost in these runs; what fails is the certificate's applicability, because the velocity tube is sized for a process bound the airframe exceeds.

## Tolerance boundaries

```
{
  "observation_delay": {
    "largest_fully_tolerated": "di_delay_1",
    "smallest_fully_refused": "di_delay_2"
  },
  "command_lag": {
    "largest_fully_tolerated": "di_lag_20ms",
    "smallest_fully_refused": "di_lag_50ms"
  },
  "graded_mismatch_completions": {
    "di_mass_p10": 12,
    "di_thrust_m10": 10,
    "di_drag_bias": 8
  }
}
```
