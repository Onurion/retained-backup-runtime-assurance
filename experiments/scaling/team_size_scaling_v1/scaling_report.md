# Team-size scaling and runtime decomposition

> Scalability is not claimed merely because the code runs. Only the measured operating envelope is described, and mission success is reported per team size without extrapolation.


| N | cases | safe+goal | worst p99 (ms) | worst max (ms) | worst plan block (ms) | samples >20 ms | pairwise checks/cert | retained state (kB) | peak traced (MB) |
|  --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 2/2 | 1.390 | 2.754 | 2.754 | 0 | 201 | 84.5 | 1.4 |
| 4 | 2 | 2/2 | 1.423 | 2.510 | 2.510 | 0 | 1428 | 169.0 | 2.7 |
| 6 | 2 | 2/2 | 1.502 | 3.359 | 3.359 | 0 | 2415 | 253.5 | 3.9 |
| 8 | 2 | 2/2 | 3.990 | 5.503 | 5.503 | 0 | 4368 | 338.1 | 5.2 |
| 10 | 2 | 0/2 | 4.266 | 7.341 | 7.341 | 0 | 8415 | 422.6 | 7.0 |
| 12 | 2 | 0/2 | 4.595 | 8.705 | 8.705 | 0 | 11154 | 507.1 | 8.3 |
| 16 | 2 | not executed: terminal_preflight_failure | | | | | | | |

## Where the binding constraint is

- Computation is **not** the binding constraint over the executed sizes [2, 4, 6, 8, 10, 12]: worst case-level p99 online control time is 4.595 ms and 0 control samples exceed 20 ms.
- Mission completion holds for N = [2, 4, 6, 8].
- Mission completion **fails** for N = [10, 12]: these teams remain safe and keep an executable certified continuation, but do not complete their routes. The limit at these sizes is liveness, not computation.
- N = [16] is **refused before execution** at terminal preflight: the robust invariant hover tubes around the goal anchors cannot be mutually separated at that ring density. The limit here is terminal geometry, not computation either.

Scalability is therefore not claimed. The centralised architecture's measured computational envelope extends comfortably beyond the team sizes at which its coordination and terminal geometry stop working.

## Runtime decomposition (worst replicate per team size)

| N | planner p99 over active samples (ms) | planner max (ms) | planner-active fraction | filter block | startup plan (ms) |
|  --- | --- | --- | --- | --- | --- |
| 2 | 2.2034 | 2.7542 | 0.273 | zero | 6.135 |
| 4 | 1.7048 | 2.5104 | 0.207 | zero | 10.764 |
| 6 | 2.3726 | 3.3593 | 0.098 | zero | 13.404 |
| 8 | 5.3220 | 5.5029 | 0.104 | zero | 45.183 |
| 10 | 6.6006 | 7.3405 | 0.096 | zero | 54.488 |
| 12 | 7.9086 | 8.7050 | 0.091 | zero | 63.900 |

The frozen simulator times the safety filter and the candidate planner advance as two blocks. In the retained-backup path the applied command is read from the already-certified plan, so no quadratic program is solved and the filter block is exactly zero: online control time is planning work. Finer components are not separately instrumented and are not reported as if they were.


Timing comes from a pass with no allocation tracing. Peak traced allocation comes from a separate 20 s pass, at a fixed duration so that peak allocation is comparable across team sizes. The two must not be measured together: tracemalloc instruments every allocation and materially slows execution.

