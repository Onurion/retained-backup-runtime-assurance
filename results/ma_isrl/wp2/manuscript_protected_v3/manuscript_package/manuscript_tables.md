# WP2 V3 Manuscript Tables

Source summary SHA-256: `740d620cbdace0e74a2db6b9889b439d9d47a00912d6bfa274a335ef82a8f98c`

## Table 1. Proposed controller by team size

| UAVs | Cases passed | Goals | Unsafe | Deadlocks | Samples | Deadline misses | Median case p99 | Worst case p99 | Worst sample |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 54/54 | 54/54 | 0 | 0 | 94,500 | 0 | 2.765 ms | 4.131 ms | 6.533 ms |
| 4 | 53/53 | 53/53 | 0 | 0 | 132,500 | 0 | 1.336 ms | 3.662 ms | 5.486 ms |
| 6 | 52/52 | 52/52 | 0 | 0 | 195,000 | 0 | 1.687 ms | 3.741 ms | 13.482 ms |
| 8 | 52/52 | 52/52 | 0 | 0 | 260,000 | 0 | 1.445 ms | 3.873 ms | 5.277 ms |

## Table 2. Primary condition outcomes

| Condition | Rows | Exceptions | Unsafe | Fallback | Goal-complete | Deadlocks | Safe + goal | Deadline-miss samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Proposed | 211 | 0 | 0 | 0 | 211 | 0 | 211 | 0 |
| Nominal | 211 | 0 | 81 | 0 | 211 | 0 | 130 | 0 |
| Independent stop | 211 | 13 | 0 | 0 | 90 | 95 | 90 | 26 |
| Equal-resp. HOCBF | 211 | 0 | 3 | 27 | 173 | 37 | 158 | 199 |
| Circulation HOCBF | 211 | 0 | 6 | 69 | 57 | 1 | 57 | 452 |

## Table 3. Paired baseline effects

Positive binary risk differences favor P; negative timing differences mean P is faster.

| Baseline | Outcome | Pairs | P rate | Baseline rate | Effect | 95% bootstrap CI | Holm p |
|---|---|---:|---:|---:|---:|---|---:|
| Nominal | goal completion | 211 | 100.0% | 100.0% | 0.0% | [0.0%, 0.0%] | -- |
| Nominal | safe goal | 211 | 100.0% | 61.6% | 38.4% | [31.8%, 45.0%] | -- |
| Independent stop | goal completion | 211 | 100.0% | 42.7% | 57.3% | [50.2%, 64.0%] | -- |
| Independent stop | safe goal | 211 | 100.0% | 42.7% | 57.3% | [50.7%, 64.0%] | -- |
| Equal-resp. HOCBF | goal completion | 211 | 100.0% | 82.0% | 18.0% | [12.8%, 23.2%] | -- |
| Equal-resp. HOCBF | safe goal | 211 | 100.0% | 74.9% | 25.1% | [19.4%, 30.8%] | -- |
| Circulation HOCBF | goal completion | 211 | 100.0% | 27.0% | 73.0% | [66.8%, 79.1%] | -- |
| Circulation HOCBF | safe goal | 211 | 100.0% | 27.0% | 73.0% | [66.8%, 78.7%] | -- |
| Nominal | Median paired p99 | 211 | -- | -- | 1.476 ms | [1.434, 1.486] ms | 9.04e-36 |
| Independent stop | Median paired p99 | 198 | -- | -- | -15.679 ms | [-15.760, -14.626] ms | 6.11e-34 |
| Equal-resp. HOCBF | Median paired p99 | 211 | -- | -- | -1.112 ms | [-1.519, -0.800] ms | 2.98e-23 |
| Circulation HOCBF | Median paired p99 | 211 | -- | -- | -2.653 ms | [-3.016, -1.913] ms | 5.69e-35 |

## Table 4. Ablations

| Ablation | Rows | Exceptions | Goal-complete | Deadlocks | Paired P-minus-ablation goal effect | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| No reset | 16 | 0 | 15/16 | 1 | 6.2% | [0.0%, 18.8%] |
| Legacy route | 51 | 0 | 46/51 | 5 | 9.8% | [2.0%, 19.6%] |
| Synchronous | 12 | 12 | 0/12 | 0 | invalid | not estimable |
| Quota 8 | 20 | 0 | 20/20 | 0 | 0.0% | [0.0%, 0.0%] |
| Quota 32 | 20 | 0 | 20/20 | 0 | 0.0% | [0.0%, 0.0%] |
| 0.5x uncertainty | 20 | 0 | 20/20 | 0 | 0.0% | [0.0%, 0.0%] |
| 1.5x uncertainty | 20 | 0 | 19/20 | 1 | 5.0% | [0.0%, 15.0%] |

A_SYNC is not a negative performance result: all rows were rejected by the frozen incremental-reset compatibility check.
