# Handoff state/action alignment tolerance

## Specification

| Property | Value |
| -------- | ----- |
| Kind | absolute componentwise (numpy.allclose with rtol=0.0) |
| Code value | 1e-12 |
| Manuscript value | 1e-10 |
| Applies to | first tube centre state, first tube P-radii, first nominal command |
| Code reference | `wp2_backup_plan.py:144 CertifiedBackupHandoff.valid` |

**Discrepancy.** The manuscript reports 1e-10 for the handoff command match; the code uses 1e-12 for alignment and 1e-10 as the separate certificate arithmetic slack. The manuscript text must be corrected to distinguish the two.

**Theorem.** The theorem assumes exact identity of the handed-over state and command. The implementation's tolerance only makes the floating-point comparison well posed.

**Slew reserve.** No. The inherited slew clearance is passed through as certified_first_slew_clearance and is not reduced by the alignment tolerance; the tolerance is a comparison threshold, not a reserved margin.


## Observed alignment

- Handoffs constructed: 18
- Worst observed misalignment: 0.000e+00
- Exactly aligned fraction: 1.0000

## Acceptance across the predefined tolerance sweep

| Alignment atol | Accepted | Rejected | False-rejection indicator |
| ---- | ---- | ---- | ---- |
| 0 | 18 | 0 | False |
| 1e-15 | 18 | 0 | False |
| 1e-14 | 18 | 0 | False |
| 1e-12 | 18 | 0 | False |
| 1e-10 | 18 | 0 | False |
| 1e-08 | 18 | 0 | False |
| 1e-07 | 18 | 0 | False |
| 1e-06 | 18 | 0 | False |

## Perturbed-handoff sensitivity

A perturbation of size delta is injected into the handed-over position and command, and the replacement is re-certified. This measures what a looser tolerance would actually cost.

| delta | replacements | valid | worst pairwise margin change (m) | worst slew margin change (m/s^2) |
| ---- | ---- | ---- | ---- | ---- |
| 0 | 18 | 18 | +0.000e+00 | +0.000e+00 |
| 1e-12 | 18 | 18 | -3.189e-13 | -2.776e-17 |
| 1e-10 | 18 | 18 | -3.172e-11 | +0.000e+00 |
| 1e-08 | 18 | 18 | -3.172e-09 | -2.776e-17 |
| 1e-06 | 18 | 18 | -3.172e-07 | -1.943e-16 |
| 0.0001 | 18 | 18 | -3.172e-05 | +0.000e+00 |
