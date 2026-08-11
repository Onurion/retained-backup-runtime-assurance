# Route-contract specification

The route contract is an **input** to the architecture, and a reviewer is
entitled to know exactly how much coordination information it supplies. This
document specifies how contracts are produced in the evaluated task families,
what is checked before a case is admitted, what a rejection means, and what the
generation costs. Every statement is tied to the implementation.

Reference code: `src/ma_isrl/multi_uav.py`, generators at lines 479–1230 and
`coordinated_route_cohorts` at line 1231. Telemetry:
`src/ma_revision/campaign.py`.

## 1. What a contract contains

For a team of `N` vehicles a route contract supplies:

1. an **ordered waypoint sequence** per vehicle (possibly empty), each a point in
   `R^3`;
2. a **goal position** per vehicle;
3. a **cohort partition** — an ordered tuple of disjoint agent tuples covering
   all `N` agents;
4. an implicit **priority**: cohorts are activated in the order they appear, and
   `start_delays` staggers entry;
5. a **waypoint tolerance** (0.18 m) that defines waypoint completion.

It does **not** supply a timed trajectory, a velocity profile, or any
inter-agent schedule beyond the cohort order.

## 2. Environment representation

The map is a list of spherical obstacles, each with a centre `q_o`, a physical
radius `r_o`, and a margin `m_o`; `effective_radius = r_o + m_o`. There is no
occupancy grid, no free-space decomposition, and no graph. Vehicles are spheres
of radius `r_v = 0.30 m` with a separation margin of 0.15 m, giving a minimum
inter-vehicle separation of 0.75 m.

## 3. Obstacle inflation and waypoint placement

Waypoints are placed on a circle around the obstacle centre whose radius is the
**vehicle-inflated** obstacle radius plus an explicit route clearance:

```
required_centre_distance = obstacle_effective_radius + vehicle_radius
                         + route_centre_clearance          (0.25 m)
lateral_offset = sqrt(required_centre_distance^2 - waypoint_advance^2)
```

(`_obstacle_lateral_waypoint_offset`, line 513.) Each obstacle contributes an
**entry** and an **exit** waypoint, placed `waypoint_advance` metres before and
after the obstacle centre along the route direction, offset laterally by
`lateral_offset`. Because the waypoint's radial distance from the obstacle
centre is the hypotenuse of the advance and the lateral offset, the construction
guarantees the required clearance rather than assuming it.

This matters. The legacy construction treated the vehicle as a point mass and
omitted `vehicle_radius` from the required distance. That single omission
produced five safe deadlocks in 51 protected cases (manuscript Section RQ4), so
route inflation is a load-bearing admissibility assumption, not a detail.

## 4. Route ordering

A route is a two-waypoint entry/exit pair per obstacle, in traversal order,
followed by the goal. The two-waypoint form replaced a one-turn route that aimed
at the far-side goal immediately after a single lateral waypoint; the one-turn
form deadlocked in four-UAV obstacle cases. Radial exchange cases add a third
waypoint at radius `routed_radius` along the vehicle's own direction, so that
vehicles leave the congested centre before turning toward their goals.

The routed radius in radial cases is
`max(1.4, minimum_separation / sin(pi/N))` — the smallest radius at which `N`
vehicles equally spaced on a circle are at least `minimum_separation` apart —
enlarged to `obstacle_effective_radius + 0.32` when an obstacle is present
(`randomized_radial_uav_case`, line 1096). Route geometry therefore scales
explicitly with team size.

## 5. Cohort construction and priority

`coordinated_route_cohorts` (line 1231) is deterministic:

1. If the scenario declares `coordinated_cohorts`, use them verbatim. All
   six- and eight-vehicle radial cases declare a single cohort containing every
   agent.
2. Otherwise, compute the goal-to-start distance matrix and, for each agent, its
   nearest counterpart.
3. Visit agents in priority order, sorted by `(start_delay, index)`.
4. Pair two agents into a cohort when the nearest-neighbour relation is
   **mutual** and both cross-distances are within `minimum_separation`; this
   detects a genuine mutual exchange. Otherwise the agent forms a singleton
   cohort.

Priority is thus a pure function of start delays and agent indices. There is no
optimisation, no search, and **no human selection** at any point.

## 6. When generation happens, and what it costs

Generation is **offline and pre-takeoff**: the contract is produced with the
scenario, before the first control sample, and is not modified during
execution. The online planner consumes waypoints in order but never creates or
reorders them.

Generation is closed-form — a handful of trigonometric evaluations plus one
terminal-set certification — and takes on the order of a millisecond per case;
`RouteGenerationRecord` records `generation_ms` and `preflight_ms` for every
attempt. It is excluded from online timing.

## 7. Admissibility checks and failure returns

Each attempted seed passes through two gates.

**Gate 1 — construction.** The generator raises rather than re-drawing. For
terminal-admissible families it enlarges the terminal lanes to satisfy the exact
robust goal-spacing requirement
(`terminal_anchor_separation_requirement`) and then verifies the result; if
`certify_hover_terminal_set` still refuses, or the constructed pair clearance
falls below the declared slack, it raises `RuntimeError`. Recorded as
`generator_failure`.

**Gate 2 — preflight.** The case is then checked for

- *terminal admissibility*: the robust invariant hover tubes around all goal
  anchors must be mutually separated and clear of every obstacle
  (`certify_hover_terminal_set`); failure is recorded as
  `terminal_preflight_failure`;
- *route clearance*: the minimum over all waypoints and obstacles of
  `‖waypoint − q_o‖ − effective_radius − vehicle_radius` must be at least
  0.25 m; failure is recorded as `route_clearance_failure`.

A rejected case is **reported, never replaced**. The generators do not filter or
re-draw seeds, and there are no manual exclusions. `route_generation_summary`
emits attempts, admissions, rejections and reason counts, and
`analyze_incremental_vs_synchronous.py` renders them as a manuscript table, so a
reported completion rate always discloses its attempted denominator.

## 8. End-to-end pseudocode

```
function GENERATE_ROUTE_CONTRACT(seed, N, family, bounds):
    rng   <- deterministic generator seeded from (seed, N, family)
    draw obstacle centre, effective radius, and route direction
    draw per-vehicle plant parameters
    # terminal geometry first: goals must admit robust invariant hover tubes
    certs <- certify_agent_hover_invariant(params, bounds)   for each vehicle
    req   <- terminal_anchor_separation_requirement(certs, minimum_separation,
                                                   construction_slack)
    lane  <- max(natural_lane_offset, req / 2)
    starts, goals <- place vehicles on their routes using lane
    # route waypoints outside the vehicle-inflated obstacle
    d     <- effective_radius + vehicle_radius + route_centre_clearance
    off   <- sqrt(d^2 - waypoint_advance^2)
    for each vehicle i:
        waypoints[i] <- (entry_i(off), exit_i(off), [radial_exit_i])
    scenario <- MultiUAVScenario(starts, velocities, goals, waypoints,
                                obstacles, cohorts, delays)
    if not certify_hover_terminal_set(scenario, params, bounds).admitted:
        return REJECT("terminal_preflight_failure", reasons)
    if min_waypoint_obstacle_clearance(scenario) < route_centre_clearance:
        return REJECT("route_clearance_failure")
    return ADMIT(scenario, params)

function COORDINATED_ROUTE_COHORTS(scenario):
    if scenario declares cohorts: return them
    D <- pairwise goal-to-start distances
    for each agent a in order of (start_delay, index), skipping assigned:
        b <- argmin_j D[a, j]
        if b != a and b unassigned and argmin_j D[b, j] == a
                 and D[a,b] <= sep and D[b,a] <= sep:
            emit cohort (a, b)
        else:
            emit cohort (a)
```

## 9. How much coordination the contract supplies — and what remains

The contract supplies **where** to go and **in what order cohorts engage**. It
does not supply when to move, at what speed, how to yield, how to brake, or how
to remain separated. Everything time-dependent — the coordinated prefix, the
stopping suffix, the whole-interval certification, the handoff, and the terminal
continuation — is produced online by the architecture.

The honest boundary is therefore: the paper claims **route-conditioned** goal
completion for the evaluated task families. It does not claim that arbitrary
maps admit admissible contracts, and Section RQ4 of the manuscript quantifies
how much progress depends on the route geometry supplied.
