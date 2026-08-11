"""Radial exchange scenarios for arbitrary team sizes.

The frozen generator ``ma_isrl.randomized_radial_uav_case`` refuses any team
size other than six or eight (``multi_uav.py:1099``), so the 10-, 12- and
16-vehicle points the scaling study needs cannot be produced by it.  This module
reproduces that construction **verbatim** for arbitrary ``N`` by building a
``MultiUAVScenario`` directly.  It does not modify the frozen package.

Fidelity to the frozen generator is not asserted, it is tested: for ``N`` in
``{6, 8}`` this function reproduces the frozen generator's scenario and
parameters exactly (``tests/test_scaling_scenarios.py``).  Every geometric rule
below is the frozen one:

* vehicles are equally spaced on a circle about a jittered centre;
* the routed radius is ``max(1.4, minimum_separation / sin(pi / N))``, the
  smallest radius at which ``N`` equally spaced vehicles stay separated,
  enlarged to ``effective_radius + 0.32`` when an obstacle is present;
* each vehicle receives an entry waypoint, an exit waypoint and a radial exit
  waypoint at a fixed 0.50 m advance;
* the whole team forms a single coordinated cohort;
* start delays stagger the team in two halves at 18 s.
"""

from __future__ import annotations

import numpy as np

from ma_isrl.multi_uav import Obstacle, _randomized_multi_params
from ma_isrl import MultiUAVScenario, UAVParams


def radial_case(
    seed: int, agent_count: int, *, with_obstacle: bool
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Build a routed radial exchange for any team size of at least three.

    For ``agent_count`` in ``{6, 8}`` this is bit-for-bit the frozen generator.
    """

    if agent_count < 3:
        raise ValueError("a radial exchange needs at least three vehicles")
    rng = np.random.default_rng(
        seed + 2_410_033 + 100_003 * agent_count + (50_021 if with_obstacle else 0)
    )
    center = np.array(
        [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(1.4, 2.1)]
    )
    base_angle = float(rng.uniform(-np.pi, np.pi))
    angles = base_angle + 2.0 * np.pi * np.arange(agent_count) / agent_count
    directions = np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros(agent_count)]
    )
    laterals = np.column_stack(
        [-np.sin(angles), np.cos(angles), np.zeros(agent_count)]
    )
    starts = rng.uniform(2.5, 2.9, size=agent_count)
    goals = rng.uniform(2.5, 2.9, size=agent_count)
    positions = center - starts[:, None] * directions
    goal_positions = center + goals[:, None] * directions
    minimum_separation = 0.75
    routed_radius = max(1.4, minimum_separation / np.sin(np.pi / agent_count))
    obstacle: tuple[Obstacle, ...] = ()
    if with_obstacle:
        effective_radius = float(rng.uniform(0.60, 0.68))
        routed_radius = max(routed_radius, effective_radius + 0.32)
        obstacle = (Obstacle(center, effective_radius - 0.15, 0.15),)
    waypoint_advance = 0.50
    waypoints = tuple(
        (
            center
            - waypoint_advance * directions[index]
            + routed_radius * laterals[index],
            center
            + waypoint_advance * directions[index]
            + routed_radius * laterals[index],
            center
            + routed_radius * directions[index]
            + waypoint_advance * laterals[index],
        )
        for index in range(agent_count)
    )
    velocities = rng.uniform(-0.04, 0.04, size=(agent_count, 3))
    velocities[:, 2] *= 0.25
    label = "obstacle" if with_obstacle else "intersection"
    scenario = MultiUAVScenario(
        name=f"randomized_{agent_count}_uav_radial_{label}_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        waypoints=waypoints,
        obstacles=obstacle,
        start_delays=18.0
        * (np.arange(agent_count, dtype=float) % max(1, agent_count // 2)),
        vehicle_radius=0.30,
        separation_margin=0.15,
        coordinated_cohorts=(tuple(range(agent_count)),),
    )
    return scenario, _randomized_multi_params(rng, agent_count)


__all__ = ["radial_case"]
