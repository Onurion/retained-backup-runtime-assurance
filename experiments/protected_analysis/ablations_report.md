# Targeted ablations (frozen protected campaign)

> Source: `results/ma_isrl/wp2/manuscript_protected_v3/summary.json` (read only)

> Intervals are the frozen campaign's, except where the frozen interval has zero width. A percentile bootstrap over a sample with no discordant pair returns [0, 0], which claims a precision no experiment supplies; those three are replaced by the exact bound implied by observing no discordant pair in n trials, 1 - alpha**(1/n). No other recorded number is changed, and the point estimates are checked against the frozen values.


| Ablation | Rows | Exceptions | Goals | Deadlocks | Effect |
| --- | --- | --- | --- | --- | --- |
| No reset | 16 | 0 | 15/16 | 1 | 6.2 (0.0, 18.8) pp |
| Legacy route | 51 | 0 | 46/51 | 5 | 9.8 (2.0, 19.6) pp |
| Synchronous (invalid) | 12 | 12 | - | - | Not estimable; see Sec.~\ref{sec:results-rq3} |
| Quota 8 | 20 | 0 | 20/20 | 0 | 0.0; no discordant pair, $|\Delta| < 13.9$ pp |
| Quota 32 | 20 | 0 | 20/20 | 0 | 0.0; no discordant pair, $|\Delta| < 13.9$ pp |
| 0.5 uncertainty | 20 | 0 | 20/20 | 0 | 0.0; no discordant pair, $|\Delta| < 13.9$ pp |
| 1.5 uncertainty | 20 | 0 | 19/20 | 1 | 5.0 (0.0, 15.0) pp |
