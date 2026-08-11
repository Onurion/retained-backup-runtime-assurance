"""WP3 shared local fitted-Q learning for safety-filtered multi-UAV data.

The module is deliberately offline-first.  Behavior trajectories are produced
by the tested multi-UAV simulator and centralized HOCBF-QP.  One shared critic
then pools transitions from all homogeneous agents.  The main condition uses
the applied post-QP action; the mechanism control substitutes the proposed
pre-QP action while keeping every other transition field identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from .multi_uav import MultiUAVResult
from .single_uav import IntegralRLCritic, LearningParams, UAVParams, local_lqi_design


Array = NDArray[np.float64]
ActionSource = Literal["applied", "proposed"]
TargetActionMode = Literal["greedy", "replay"]


def _observation_scale(learning: LearningParams, observation_size: int) -> Array:
    # The first 12 entries retain the exact single-UAV schema.  The final six
    # scale one nearest-neighbour relative position and velocity block.
    base = np.concatenate(
        [learning.state_scale, np.array([4.0, 4.0, 2.5, 2.0, 2.0, 1.5])]
    )
    if observation_size == 18:
        return base
    if observation_size == 22:
        # Previous signed intervention uses acceleration scaling; the scalar
        # residual is typically near zero but can be positive when inactive.
        return np.concatenate([base, learning.action_scale, np.array([5.0])])
    obstacle = np.array([4.0, 4.0, 2.5, 1.0, 1.0])
    if observation_size == 23:
        return np.concatenate([base, obstacle])
    if observation_size == 26:
        compact_obstacle = np.array([4.0, 4.0, 2.5, 1.0])
        return np.concatenate(
            [base, compact_obstacle, learning.action_scale, np.array([5.0])]
        )
    if observation_size == 27:
        return np.concatenate(
            [base, obstacle, learning.action_scale, np.array([5.0])]
        )
    raise ValueError("shared observation size must be 18, 22, 23, 26, or 27")


def _quadratic_feature_matrix(vectors: Array) -> Array:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=float))
    first, second = np.triu_indices(vectors.shape[1])
    features = vectors[:, first] * vectors[:, second]
    features[:, first == second] *= 0.5
    return features


def _pack_symmetric(matrix: Array) -> Array:
    first, second = np.triu_indices(matrix.shape[0])
    return matrix[first, second].copy()


def _unpack_symmetric(parameters: Array, size: int) -> Array:
    first, second = np.triu_indices(size)
    matrix = np.zeros((size, size), dtype=float)
    matrix[first, second] = parameters
    matrix[second, first] = parameters
    return matrix


@dataclass(frozen=True)
class SharedReplayDataset:
    observations: Array
    proposed_actions: Array
    applied_actions: Array
    next_observations: Array
    next_proposed_actions: Array
    next_applied_actions: Array
    physical_stage_costs: Array
    intervention_stage_costs: Array
    episode_ids: NDArray[np.int64]
    agent_ids: NDArray[np.int64]

    @property
    def sample_count(self) -> int:
        return int(self.observations.shape[0])

    @property
    def safety_active_fraction(self) -> float:
        difference = np.linalg.norm(
            self.applied_actions - self.proposed_actions, axis=1
        )
        return float(np.mean(difference > 1e-9))

    def actions(self, source: ActionSource) -> Array:
        if source == "applied":
            return self.applied_actions
        if source == "proposed":
            return self.proposed_actions
        raise ValueError("action source must be 'applied' or 'proposed'")

    def next_actions(self, source: ActionSource) -> Array:
        if source == "applied":
            return self.next_applied_actions
        if source == "proposed":
            return self.next_proposed_actions
        raise ValueError("action source must be 'applied' or 'proposed'")


@dataclass(frozen=True)
class SharedCriticDiagnostics:
    action_source: str
    target_action_mode: str
    intervention_cost_weight: float
    safety_active_sample_weight: float
    sample_count: int
    feature_count: int
    rank: int
    condition_number: float
    iterations: int
    ridge: float
    accepted_blend: float
    prior_validation_td_rms: float
    fitted_validation_td_rms: float
    action_hessian_min_eigenvalue: float
    action_hessian_condition: float
    safety_active_fraction: float
    actor_valid: bool


@dataclass(frozen=True)
class SharedCriticFit:
    hessian: Array
    diagnostics: SharedCriticDiagnostics


def build_shared_replay_dataset(
    results: Sequence[MultiUAVResult],
    *,
    transition_horizon_seconds: float | None = None,
) -> SharedReplayDataset:
    """Pool one-step transitions from every agent in every episode."""

    if not results:
        raise ValueError("at least one multi-UAV episode is required")
    if transition_horizon_seconds is not None and (
        not np.isfinite(transition_horizon_seconds)
        or transition_horizon_seconds <= 0.0
    ):
        raise ValueError("transition horizon must be finite and positive")
    observations: list[Array] = []
    proposed: list[Array] = []
    applied: list[Array] = []
    next_observations: list[Array] = []
    next_proposed: list[Array] = []
    next_applied: list[Array] = []
    costs: list[Array] = []
    intervention_costs: list[Array] = []
    episode_ids: list[NDArray[np.int64]] = []
    agent_ids: list[NDArray[np.int64]] = []
    for episode, result in enumerate(results):
        step_count = result.local_observations.shape[0] - 1
        if transition_horizon_seconds is not None:
            step_count = min(
                step_count,
                int(round(transition_horizon_seconds / result.learning.dt)),
            )
        agent_count = result.local_observations.shape[1]
        if step_count <= 0:
            continue
        observation_size = result.local_observations.shape[2]
        if observations and observation_size != observations[0].shape[1]:
            raise ValueError("all shared replay episodes must use one observation schema")
        observations.append(
            result.local_observations[:step_count].reshape((-1, observation_size))
        )
        proposed.append(result.actions_nominal[:step_count].reshape((-1, 3)))
        applied.append(result.actions_applied[:step_count].reshape((-1, 3)))
        next_observations.append(
            result.local_observations[1 : step_count + 1].reshape((-1, observation_size))
        )
        next_proposed.append(
            result.actions_nominal[1 : step_count + 1].reshape((-1, 3))
        )
        next_applied.append(
            result.actions_applied[1 : step_count + 1].reshape((-1, 3))
        )
        costs.append(
            (result.physical_costs[:step_count] * result.learning.dt).reshape(-1)
        )
        normalized_intervention = (
            result.actions_applied[:step_count] - result.actions_nominal[:step_count]
        ) / result.learning.action_scale
        intervention_costs.append(
            (
                result.learning.dt
                * np.sum(normalized_intervention**2, axis=2)
            ).reshape(-1)
        )
        episode_ids.append(
            np.full(step_count * agent_count, episode, dtype=np.int64)
        )
        agent_ids.append(
            np.tile(np.arange(agent_count, dtype=np.int64), step_count)
        )
    if not observations:
        raise ValueError("multi-UAV episodes contain no transitions")
    dataset = SharedReplayDataset(
        observations=np.vstack(observations),
        proposed_actions=np.vstack(proposed),
        applied_actions=np.vstack(applied),
        next_observations=np.vstack(next_observations),
        next_proposed_actions=np.vstack(next_proposed),
        next_applied_actions=np.vstack(next_applied),
        physical_stage_costs=np.concatenate(costs),
        intervention_stage_costs=np.concatenate(intervention_costs),
        episode_ids=np.concatenate(episode_ids),
        agent_ids=np.concatenate(agent_ids),
    )
    arrays = (
        dataset.observations,
        dataset.proposed_actions,
        dataset.applied_actions,
        dataset.next_observations,
        dataset.next_proposed_actions,
        dataset.next_applied_actions,
        dataset.physical_stage_costs,
        dataset.intervention_stage_costs,
    )
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ValueError("shared replay contains non-finite values")
    return dataset


def subset_replay_by_agent(
    dataset: SharedReplayDataset, agent: int
) -> SharedReplayDataset:
    """Return an independent-critic view without changing transition fields."""

    mask = dataset.agent_ids == int(agent)
    if not np.any(mask):
        raise ValueError(f"shared replay contains no rows for agent {agent}")
    return SharedReplayDataset(
        observations=dataset.observations[mask].copy(),
        proposed_actions=dataset.proposed_actions[mask].copy(),
        applied_actions=dataset.applied_actions[mask].copy(),
        next_observations=dataset.next_observations[mask].copy(),
        next_proposed_actions=dataset.next_proposed_actions[mask].copy(),
        next_applied_actions=dataset.next_applied_actions[mask].copy(),
        physical_stage_costs=dataset.physical_stage_costs[mask].copy(),
        intervention_stage_costs=dataset.intervention_stage_costs[mask].copy(),
        episode_ids=dataset.episode_ids[mask].copy(),
        agent_ids=dataset.agent_ids[mask].copy(),
    )


class SharedLocalQuadraticCritic:
    """Quadratic Q critic shared across agents with one neighbour block."""

    action_size = 3

    def __init__(
        self,
        learning: LearningParams,
        nominal_params: UAVParams,
        hessian: Array | None = None,
        observation_size: int = 18,
    ) -> None:
        self.learning = learning
        self.nominal_params = nominal_params
        self.observation_size = int(observation_size)
        self.observation_scale = _observation_scale(learning, self.observation_size)
        self.action_scale = learning.action_scale.copy()
        self.affine_observation_size = self.observation_size + 1
        self.joint_size = self.affine_observation_size + self.action_size
        gain, value = local_lqi_design(nominal_params, learning)
        single = IntegralRLCritic(learning, gain, value, nominal_params)
        self.prior_hessian = np.zeros((self.joint_size, self.joint_size))
        single_state = list(range(12)) + [12]
        shared_state = list(range(12)) + [self.observation_size]
        single_action = list(range(13, 16))
        shared_action = list(
            range(self.observation_size + 1, self.observation_size + 4)
        )
        source_indices = single_state + single_action
        target_indices = shared_state + shared_action
        self.prior_hessian[np.ix_(target_indices, target_indices)] = (
            single.initial_hessian[np.ix_(source_indices, source_indices)]
        )
        self.prior_hessian = self._project_action_block(self.prior_hessian)
        self.hessian = self.prior_hessian.copy()
        if hessian is not None:
            self.load_hessian(hessian)

    def _joint(self, observations: Array, actions: Array) -> Array:
        observations = np.atleast_2d(np.asarray(observations, dtype=float))
        actions = np.atleast_2d(np.asarray(actions, dtype=float))
        if observations.shape[0] != actions.shape[0]:
            raise ValueError("observation and action row counts must match")
        if observations.shape[1] != self.observation_size or actions.shape[1] != 3:
            raise ValueError(
                f"shared critic expects observations (n,{self.observation_size}), actions (n,3)"
            )
        return np.hstack(
            [
                observations / self.observation_scale,
                np.ones((observations.shape[0], 1)),
                actions / self.action_scale,
            ]
        )

    def feature_matrix(self, observations: Array, actions: Array) -> Array:
        return _quadratic_feature_matrix(self._joint(observations, actions))

    def q_values(
        self, observations: Array, actions: Array, hessian: Array | None = None
    ) -> Array:
        matrix = self.hessian if hessian is None else np.asarray(hessian, dtype=float)
        joint = self._joint(observations, actions)
        return 0.5 * np.einsum("ni,ij,nj->n", joint, matrix, joint)

    def actor_batch(
        self, observations: Array, hessian: Array | None = None
    ) -> Array:
        matrix = self.hessian if hessian is None else np.asarray(hessian, dtype=float)
        observations = np.atleast_2d(np.asarray(observations, dtype=float))
        state_features = np.hstack(
            [
                observations / self.observation_scale,
                np.ones((observations.shape[0], 1)),
            ]
        )
        split = self.affine_observation_size
        normalized = -np.linalg.solve(
            matrix[split:, split:],
            matrix[:split, split:].T @ state_features.T,
        ).T
        return normalized * self.action_scale

    def actor_raw(self, observation: Array) -> Array:
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (self.observation_size,):
            raise ValueError(
                f"the shared actor expects one length-{self.observation_size} observation"
            )
        return self.actor_batch(observation[None, :])[0]

    def bounded_actor_batch(
        self, observations: Array, hessian: Array | None = None
    ) -> Array:
        observations = np.atleast_2d(np.asarray(observations, dtype=float))
        raw = self.actor_batch(observations, hessian)
        previous = observations[:, 9:12]
        delta = self.nominal_params.acceleration_rate_limit * self.learning.dt
        lower = np.maximum(-self.nominal_params.acceleration_limit, previous - delta)
        upper = np.minimum(self.nominal_params.acceleration_limit, previous + delta)
        return np.clip(raw, lower, upper)

    def _project_action_block(self, hessian: Array) -> Array:
        hessian = 0.5 * (np.asarray(hessian, dtype=float) + np.asarray(hessian, dtype=float).T)
        split = self.affine_observation_size
        block = hessian[split:, split:]
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (block + block.T))
        eigenvalues = np.clip(
            eigenvalues,
            self.learning.min_action_hessian_eigenvalue,
            self.learning.max_action_hessian_eigenvalue,
        )
        maximum = float(np.max(eigenvalues))
        eigenvalues = np.maximum(
            eigenvalues,
            max(
                self.learning.min_action_hessian_eigenvalue,
                maximum / self.learning.max_action_hessian_condition,
            ),
        )
        hessian[split:, split:] = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        return 0.5 * (hessian + hessian.T)

    def load_hessian(self, hessian: Array) -> None:
        hessian = np.asarray(hessian, dtype=float)
        if hessian.shape != (self.joint_size, self.joint_size) or not np.all(
            np.isfinite(hessian)
        ):
            raise ValueError(
                f"shared critic Hessian must be finite with shape ({self.joint_size},{self.joint_size})"
            )
        self.hessian = self._project_action_block(hessian.copy())

    def action_block_metrics(self, hessian: Array | None = None) -> tuple[float, float]:
        matrix = self.hessian if hessian is None else hessian
        split = self.affine_observation_size
        eigenvalues = np.linalg.eigvalsh(matrix[split:, split:])
        minimum = float(np.min(eigenvalues))
        return minimum, float(np.max(eigenvalues) / max(minimum, 1e-15))

    def actor_is_valid(
        self,
        hessian: Array,
        probe_observations: Array,
        correction_weights: Array | None = None,
    ) -> bool:
        try:
            candidate = self.actor_batch(probe_observations, hessian)
            prior = self.actor_batch(probe_observations, self.prior_hessian)
            hover = self.actor_batch(
                np.zeros((1, self.observation_size)), hessian
            )[0]
            minimum, condition = self.action_block_metrics(hessian)
        except (np.linalg.LinAlgError, ValueError):
            return False
        correction = candidate - prior
        if correction_weights is not None:
            weights = np.asarray(correction_weights, dtype=float)
            if (
                weights.shape != (candidate.shape[0],)
                or np.any(~np.isfinite(weights))
                or np.any(weights < 0.0)
                or np.any(weights > 1.0)
            ):
                return False
            correction = correction * weights[:, None]
        return bool(
            np.all(np.isfinite(candidate))
            and np.all(np.abs(hover) <= self.learning.max_actor_bias)
            and np.all(np.abs(correction) <= self.learning.max_actor_change)
            and minimum >= self.learning.min_action_hessian_eigenvalue * (1.0 - 1e-8)
            and condition <= self.learning.max_action_hessian_condition * (1.0 + 1e-8)
        )


class RiskGatedSharedActor:
    """Use learned corrections chiefly during close, approaching interactions.

    The gate depends only on the shared local observation.  It is therefore
    identical for every agent and does not inspect scenario or agent identity.
    Away from neighbour interaction it stays close to the verified LQI prior.
    """

    def __init__(
        self,
        learned: SharedLocalQuadraticCritic,
        *,
        interaction_blend: float,
        background_blend: float = 0.05,
        close_neighbour_distance: float = 2.2,
        close_obstacle_clearance: float | None = None,
        require_approaching: bool = True,
    ) -> None:
        if not 0.0 <= background_blend <= interaction_blend <= 1.0:
            raise ValueError("actor blends must satisfy 0 <= background <= interaction <= 1")
        if close_neighbour_distance <= 0.0:
            raise ValueError("close-neighbour distance must be positive")
        if close_obstacle_clearance is not None and close_obstacle_clearance <= 0.0:
            raise ValueError("close-obstacle clearance must be positive when enabled")
        self.learned = learned
        self.prior = SharedLocalQuadraticCritic(
            learned.learning,
            learned.nominal_params,
            observation_size=learned.observation_size,
        )
        self.interaction_blend = float(interaction_blend)
        self.background_blend = float(background_blend)
        self.close_neighbour_distance = float(close_neighbour_distance)
        self.close_obstacle_clearance = (
            None
            if close_obstacle_clearance is None
            else float(close_obstacle_clearance)
        )
        self.require_approaching = bool(require_approaching)

    def gate_weight(self, observation: Array) -> float:
        observation = np.asarray(observation, dtype=float)
        relative_position = observation[12:15]
        relative_velocity = observation[15:18]
        close = np.linalg.norm(relative_position) < self.close_neighbour_distance
        approaching = float(relative_position @ relative_velocity) < 0.0
        active = close and (approaching or not self.require_approaching)
        if self.close_obstacle_clearance is not None and observation.size in {23, 26, 27}:
            obstacle_relative_position = observation[18:21]
            obstacle_radius = float(observation[21])
            obstacle_present = (
                float(observation[22]) > 0.5
                if observation.size in {23, 27}
                else obstacle_radius > 0.0
            )
            obstacle_clearance = (
                np.linalg.norm(obstacle_relative_position) - obstacle_radius
            )
            obstacle_approaching = (
                float(obstacle_relative_position @ (-observation[3:6])) < 0.0
            )
            active = active or bool(
                obstacle_present
                and obstacle_clearance < self.close_obstacle_clearance
                and (obstacle_approaching or not self.require_approaching)
            )
        return self.interaction_blend if active else self.background_blend

    def actor_raw(self, observation: Array) -> Array:
        prior_action = self.prior.actor_raw(observation)
        learned_action = self.learned.actor_raw(observation)
        weight = self.gate_weight(observation)
        return prior_action + weight * (learned_action - prior_action)


class CalibratedRiskGatedSharedActor:
    """Normalize deployed residual magnitude across independently fitted critics.

    Calibration uses only replay observations and the fixed observation-only
    risk gate.  The requested quantile magnitude is capped so every calibration
    probe still satisfies the original maximum actor-change trust bound.
    """

    def __init__(
        self,
        learned: SharedLocalQuadraticCritic,
        calibration_observations: Array,
        *,
        target_correction: float,
        correction_quantile: float = 0.99,
        interaction_blend: float,
        background_blend: float = 0.05,
        close_neighbour_distance: float = 2.2,
        close_obstacle_clearance: float | None = None,
        require_approaching: bool = True,
    ) -> None:
        if not np.isfinite(target_correction) or target_correction <= 0.0:
            raise ValueError("target correction must be finite and positive")
        if not 0.5 <= correction_quantile <= 1.0:
            raise ValueError("correction quantile must lie in [0.5, 1]")
        self.gated = RiskGatedSharedActor(
            learned,
            interaction_blend=interaction_blend,
            background_blend=background_blend,
            close_neighbour_distance=close_neighbour_distance,
            close_obstacle_clearance=close_obstacle_clearance,
            require_approaching=require_approaching,
        )
        observations = np.atleast_2d(np.asarray(calibration_observations, dtype=float))
        if observations.shape[1] != learned.observation_size:
            raise ValueError("calibration observations do not match critic schema")
        learned_actions = learned.actor_batch(observations)
        prior_actions = self.gated.prior.actor_batch(observations)
        gate_weights = np.asarray(
            [self.gated.gate_weight(item) for item in observations]
        )
        deployed = np.abs(learned_actions - prior_actions) * gate_weights[:, None]
        component_magnitudes = np.max(deployed, axis=1)
        self.uncalibrated_quantile = float(
            np.quantile(component_magnitudes, correction_quantile)
        )
        self.uncalibrated_maximum = float(np.max(component_magnitudes))
        if self.uncalibrated_quantile <= 1e-12:
            self.correction_scale = 0.0
        else:
            quantile_scale = float(target_correction) / self.uncalibrated_quantile
            trust_scale = (
                learned.learning.max_actor_change / self.uncalibrated_maximum
                if self.uncalibrated_maximum > 1e-12
                else 0.0
            )
            self.correction_scale = float(min(quantile_scale, trust_scale))
        self.target_correction = float(target_correction)
        self.correction_quantile = float(correction_quantile)

    def actor_raw(self, observation: Array) -> Array:
        prior_action = self.gated.prior.actor_raw(observation)
        learned_action = self.gated.learned.actor_raw(observation)
        weight = self.gated.gate_weight(observation)
        return prior_action + self.correction_scale * weight * (
            learned_action - prior_action
        )


@dataclass(frozen=True)
class AdvantageWeightedResidualDiagnostics:
    """Diagnostics for the conservative non-Bellman policy update."""

    action_source: str
    sample_count: int
    training_sample_count: int
    validation_sample_count: int
    feature_count: int
    feature_rank: int
    feature_condition_number: float
    return_scale: float
    weight_minimum: float
    weight_maximum: float
    effective_sample_fraction: float
    prior_validation_residual_rms: float
    fitted_validation_residual_rms: float
    validation_residual_improvement_fraction: float
    calibration_correction_quantile: float
    calibration_correction_maximum: float
    actor_valid: bool


@dataclass(frozen=True)
class AdvantageWeightedResidualFit:
    actor: "AdvantageWeightedResidualActor"
    diagnostics: AdvantageWeightedResidualDiagnostics


def _residual_feature_matrix(observations: Array, observation_scale: Array) -> Array:
    observations = np.atleast_2d(np.asarray(observations, dtype=float))
    observation_scale = np.asarray(observation_scale, dtype=float)
    if observations.shape[1] != observation_scale.size:
        raise ValueError("residual actor observations do not match its schema")
    z = np.clip(observations / observation_scale, -4.0, 4.0)
    relative_position = z[:, 12:15]
    relative_velocity = z[:, 15:18]
    neighbour_products = (
        relative_position[:, :, None] * relative_velocity[:, None, :]
    ).reshape((z.shape[0], -1))
    blocks = [np.ones((z.shape[0], 1)), z, z * z, np.tanh(z), neighbour_products]
    if observation_scale.size in {23, 26, 27}:
        obstacle_position = z[:, 18:21]
        ego_velocity = z[:, 3:6]
        blocks.append(
            (obstacle_position[:, :, None] * ego_velocity[:, None, :]).reshape(
                (z.shape[0], -1)
            )
        )
    return np.hstack(blocks)


class AdvantageWeightedResidualActor:
    """Bounded residual policy fitted from cost-advantaged executed actions.

    The actor is deliberately separate from the quadratic Q critic.  It uses a
    compact nonlinear feature map, predicts a correction to the verified LQI
    prior, smoothly caps every component, and deploys that correction through
    the same observation-only interaction gate used by the earlier WP3 work.
    """

    def __init__(
        self,
        prior: SharedLocalQuadraticCritic,
        coefficients: Array,
        *,
        maximum_correction: float,
        interaction_blend: float,
        background_blend: float = 0.0,
        close_neighbour_distance: float = 2.0,
        close_obstacle_clearance: float | None = 0.25,
        require_approaching: bool = True,
    ) -> None:
        if not np.isfinite(maximum_correction) or maximum_correction <= 0.0:
            raise ValueError("maximum correction must be finite and positive")
        self.prior = prior
        self.coefficients = np.asarray(coefficients, dtype=float).copy()
        expected = self.feature_matrix(
            np.zeros((1, prior.observation_size), dtype=float)
        ).shape[1]
        if self.coefficients.shape != (expected, 3) or not np.all(
            np.isfinite(self.coefficients)
        ):
            raise ValueError("residual coefficients have an invalid shape or value")
        self.maximum_correction = float(maximum_correction)
        self.gate = RiskGatedSharedActor(
            prior,
            interaction_blend=interaction_blend,
            background_blend=background_blend,
            close_neighbour_distance=close_neighbour_distance,
            close_obstacle_clearance=close_obstacle_clearance,
            require_approaching=require_approaching,
        )

    def feature_matrix(self, observations: Array) -> Array:
        return _residual_feature_matrix(
            observations, self.prior.observation_scale
        )

    def correction_batch(self, observations: Array) -> Array:
        features = self.feature_matrix(observations)
        unconstrained = features @ self.coefficients
        return self.maximum_correction * np.tanh(
            unconstrained / self.maximum_correction
        )

    def actor_raw(self, observation: Array) -> Array:
        observation = np.asarray(observation, dtype=float)
        prior_action = self.prior.actor_raw(observation)
        correction = self.correction_batch(observation[None, :])[0]
        return prior_action + self.gate.gate_weight(observation) * correction


def _discounted_replay_returns(
    dataset: SharedReplayDataset, discount: float
) -> Array:
    """Compute one return-to-go sequence per episode and homogeneous agent."""

    returns = np.zeros(dataset.sample_count, dtype=float)
    for episode in np.unique(dataset.episode_ids):
        for agent in np.unique(dataset.agent_ids[dataset.episode_ids == episode]):
            indices = np.flatnonzero(
                (dataset.episode_ids == episode) & (dataset.agent_ids == agent)
            )
            running = 0.0
            for index in indices[::-1]:
                running = float(dataset.physical_stage_costs[index]) + discount * running
                returns[index] = running
    return returns


def fit_advantage_weighted_residual_actor(
    dataset: SharedReplayDataset,
    nominal_params: UAVParams,
    learning: LearningParams,
    *,
    action_source: ActionSource,
    validation_episode_ids: Sequence[int],
    value_ridge: float = 10.0,
    policy_ridge: float = 10.0,
    advantage_temperature_quantile: float = 0.75,
    minimum_weight: float = 0.1,
    maximum_weight: float = 5.0,
    maximum_correction: float = 0.5,
    interaction_blend: float = 1.0,
    background_blend: float = 0.0,
    close_neighbour_distance: float = 2.0,
    close_obstacle_clearance: float | None = 0.25,
    require_approaching: bool = True,
) -> AdvantageWeightedResidualFit:
    """Fit a conservative AWR-style residual policy on executed trajectories.

    A ridge action-value model fits Monte Carlo returns without Bellman
    bootstrapping.  Each behavior action is compared with the verified LQI
    action at the same observation.  Actions with lower predicted cost receive
    more weight in a second ridge regression.  Applied and proposed conditions
    therefore differ through both action conditioning and regression targets.
    """

    if value_ridge <= 0.0 or policy_ridge <= 0.0:
        raise ValueError("value and policy ridge must be positive")
    if not 0.5 <= advantage_temperature_quantile <= 0.95:
        raise ValueError("advantage temperature quantile must lie in [0.5, 0.95]")
    if not 0.0 < minimum_weight <= 1.0 <= maximum_weight:
        raise ValueError("advantage weights must straddle one")
    selected = np.asarray(validation_episode_ids, dtype=int)
    episode_count = int(np.max(dataset.episode_ids)) + 1
    if (
        selected.ndim != 1
        or selected.size == 0
        or np.any(selected < 0)
        or np.any(selected >= episode_count)
    ):
        raise ValueError("validation episode IDs must be valid replay episodes")
    validation_mask = np.isin(dataset.episode_ids, selected)
    training_mask = ~validation_mask
    if not np.any(training_mask) or not np.any(validation_mask):
        raise ValueError("residual fitting requires training and validation episodes")

    prior = SharedLocalQuadraticCritic(
        learning,
        nominal_params,
        observation_size=dataset.observations.shape[1],
    )
    feature_count = _residual_feature_matrix(
        np.zeros((1, prior.observation_size)), prior.observation_scale
    ).shape[1]
    template = AdvantageWeightedResidualActor(
        prior,
        np.zeros((feature_count, 3)),
        maximum_correction=maximum_correction,
        interaction_blend=interaction_blend,
        background_blend=background_blend,
        close_neighbour_distance=close_neighbour_distance,
        close_obstacle_clearance=close_obstacle_clearance,
        require_approaching=require_approaching,
    )
    features = template.feature_matrix(dataset.observations)
    feature_scale = np.maximum(
        np.linalg.norm(features[training_mask], axis=0), 1e-10
    )
    x = features / feature_scale
    returns = _discounted_replay_returns(
        dataset, float(np.exp(-learning.discount_rate * learning.dt))
    )
    actions = dataset.actions(action_source)
    prior_actions = prior.actor_batch(dataset.observations)
    normalized_actions = actions / prior.action_scale
    normalized_prior_actions = prior_actions / prior.action_scale
    normalized_observations = np.clip(
        dataset.observations / prior.observation_scale, -4.0, 4.0
    )
    context_indices = list(range(3, 6)) + list(range(12, 18))
    if prior.observation_size in {23, 26, 27}:
        context_indices += list(range(18, 22))
    if prior.observation_size in {22, 26, 27}:
        context_indices += list(
            range(prior.observation_size - 4, prior.observation_size - 1)
        )
    context = normalized_observations[:, sorted(set(context_indices))]

    def action_value_features(normalized_action: Array) -> Array:
        interactions = (
            context[:, :, None] * normalized_action[:, None, :]
        ).reshape((context.shape[0], -1))
        return np.hstack(
            [x, normalized_action, normalized_action * normalized_action, interactions]
        )

    q_behavior = action_value_features(normalized_actions)
    q_prior = action_value_features(normalized_prior_actions)
    q_scale = np.maximum(
        np.linalg.norm(q_behavior[training_mask], axis=0), 1e-10
    )
    q_train = q_behavior[training_mask] / q_scale
    q_matrix = q_train.T @ q_train + value_ridge * np.eye(q_train.shape[1])
    q_coefficients = np.linalg.solve(
        q_matrix, q_train.T @ returns[training_mask]
    )
    behavior_cost = (q_behavior / q_scale) @ q_coefficients
    prior_cost = (q_prior / q_scale) @ q_coefficients
    advantages = behavior_cost - prior_cost
    x_train = x[training_mask]
    centered = advantages[training_mask] - np.median(advantages[training_mask])
    temperature = float(
        np.quantile(np.abs(centered), advantage_temperature_quantile)
    )
    temperature = max(temperature, 1e-9)
    weights = np.clip(
        np.exp(np.clip(-advantages / temperature, -6.0, 6.0)),
        minimum_weight,
        maximum_weight,
    )
    weights /= max(float(np.mean(weights[training_mask])), 1e-12)

    residual_targets = actions - prior_actions
    sqrt_weights = np.sqrt(weights[training_mask])
    weighted_x = x_train * sqrt_weights[:, None]
    weighted_y = residual_targets[training_mask] * sqrt_weights[:, None]
    policy_matrix = weighted_x.T @ weighted_x + policy_ridge * np.eye(x.shape[1])
    scaled_coefficients = np.linalg.solve(policy_matrix, weighted_x.T @ weighted_y)
    coefficients = scaled_coefficients / feature_scale[:, None]
    actor = AdvantageWeightedResidualActor(
        prior,
        coefficients,
        maximum_correction=maximum_correction,
        interaction_blend=interaction_blend,
        background_blend=background_blend,
        close_neighbour_distance=close_neighbour_distance,
        close_obstacle_clearance=close_obstacle_clearance,
        require_approaching=require_approaching,
    )
    predicted = actor.correction_batch(dataset.observations)
    prior_validation_rms = float(
        np.sqrt(np.mean(residual_targets[validation_mask] ** 2))
    )
    fitted_validation_rms = float(
        np.sqrt(
            np.mean(
                (residual_targets[validation_mask] - predicted[validation_mask]) ** 2
            )
        )
    )
    calibration = np.max(np.abs(predicted[training_mask]), axis=1)
    singular = np.linalg.svd(x_train, compute_uv=False)
    rank = int(np.sum(singular > learning.excitation_rank_tolerance))
    effective_fraction = float(
        np.sum(weights[training_mask]) ** 2
        / (
            np.count_nonzero(training_mask)
            * np.sum(weights[training_mask] ** 2)
        )
    )
    finite = bool(
        np.all(np.isfinite(coefficients))
        and np.all(np.isfinite(predicted))
        and np.max(np.abs(predicted)) <= maximum_correction * (1.0 + 1e-10)
    )
    diagnostics = AdvantageWeightedResidualDiagnostics(
        action_source=action_source,
        sample_count=dataset.sample_count,
        training_sample_count=int(np.count_nonzero(training_mask)),
        validation_sample_count=int(np.count_nonzero(validation_mask)),
        feature_count=int(x.shape[1]),
        feature_rank=rank,
        feature_condition_number=float(np.linalg.cond(x_train)),
        return_scale=temperature,
        weight_minimum=float(np.min(weights[training_mask])),
        weight_maximum=float(np.max(weights[training_mask])),
        effective_sample_fraction=effective_fraction,
        prior_validation_residual_rms=prior_validation_rms,
        fitted_validation_residual_rms=fitted_validation_rms,
        validation_residual_improvement_fraction=float(
            (prior_validation_rms - fitted_validation_rms)
            / max(prior_validation_rms, 1e-12)
        ),
        calibration_correction_quantile=float(np.quantile(calibration, 0.99)),
        calibration_correction_maximum=float(np.max(calibration)),
        actor_valid=finite,
    )
    return AdvantageWeightedResidualFit(actor=actor, diagnostics=diagnostics)


def fit_shared_fitted_q(
    dataset: SharedReplayDataset,
    nominal_params: UAVParams,
    learning: LearningParams,
    *,
    action_source: ActionSource,
    ridge: float = 1000.0,
    iterations: int = 4,
    validation_fraction: float = 0.2,
    target_action_mode: TargetActionMode = "greedy",
    intervention_cost_weight: float = 0.0,
    actor_probe_weights: Array | None = None,
    safety_active_sample_weight: float = 1.0,
    validation_episode_ids: Sequence[int] | None = None,
) -> SharedCriticFit:
    """Fit one shared critic from applied or proposed action fields."""

    if ridge <= 0.0 or iterations <= 0:
        raise ValueError("ridge and iteration count must be positive")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must lie between zero and one half")
    if target_action_mode not in {"greedy", "replay"}:
        raise ValueError("target action mode must be 'greedy' or 'replay'")
    if not np.isfinite(intervention_cost_weight) or intervention_cost_weight < 0.0:
        raise ValueError("intervention cost weight must be finite and non-negative")
    if (
        not np.isfinite(safety_active_sample_weight)
        or safety_active_sample_weight < 1.0
    ):
        raise ValueError("safety-active sample weight must be finite and at least one")
    actions = dataset.actions(action_source)
    critic = SharedLocalQuadraticCritic(
        learning,
        nominal_params,
        observation_size=dataset.observations.shape[1],
    )
    prior = critic.prior_hessian.copy()
    prior_parameters = _pack_symmetric(prior)
    features = critic.feature_matrix(dataset.observations, actions)
    episode_count = int(np.max(dataset.episode_ids)) + 1
    if validation_episode_ids is None:
        validation_count = max(1, int(np.ceil(validation_fraction * episode_count)))
        validation_mask = dataset.episode_ids >= episode_count - validation_count
    else:
        selected_episodes = np.asarray(validation_episode_ids, dtype=int)
        if (
            selected_episodes.ndim != 1
            or selected_episodes.size == 0
            or np.any(selected_episodes < 0)
            or np.any(selected_episodes >= episode_count)
        ):
            raise ValueError("validation episode IDs must be valid replay episodes")
        validation_mask = np.isin(dataset.episode_ids, selected_episodes)
    training_mask = ~validation_mask
    active = np.linalg.norm(
        dataset.applied_actions - dataset.proposed_actions, axis=1
    ) > 1e-9
    sample_weights = np.where(active, safety_active_sample_weight, 1.0)
    training_sqrt_weights = np.sqrt(sample_weights[training_mask])
    x_train = features[training_mask]
    if not np.any(training_mask) or not np.any(validation_mask):
        raise ValueError("shared replay must contain training and validation episodes")
    weighted_x_train = x_train * training_sqrt_weights[:, None]
    column_scale = np.maximum(np.linalg.norm(weighted_x_train, axis=0), 1e-10)
    scaled_x = weighted_x_train / column_scale
    scaled_prior = prior_parameters * column_scale
    gamma = float(np.exp(-learning.discount_rate * learning.dt))
    current = prior.copy()
    accepted_blend = 0.0
    probe_step = max(1, dataset.sample_count // 512)
    probes = dataset.observations[::probe_step]
    probe_weights = None
    if actor_probe_weights is not None:
        all_weights = np.asarray(actor_probe_weights, dtype=float)
        if all_weights.shape != (dataset.sample_count,):
            raise ValueError("actor probe weights must match replay sample count")
        probe_weights = all_weights[::probe_step]

    def td_targets(hessian: Array) -> Array:
        next_actions = (
            critic.bounded_actor_batch(dataset.next_observations, hessian)
            if target_action_mode == "greedy"
            else dataset.next_actions(action_source)
        )
        next_q = critic.q_values(dataset.next_observations, next_actions, hessian)
        stage_costs = (
            dataset.physical_stage_costs
            + intervention_cost_weight * dataset.intervention_stage_costs
        )
        return stage_costs + gamma * next_q

    prior_targets = td_targets(prior)
    prior_residual = (
        features[validation_mask] @ prior_parameters
        - prior_targets[validation_mask]
    )
    prior_validation_rms = float(np.sqrt(np.mean(prior_residual**2)))

    for _ in range(iterations):
        targets = td_targets(current)
        augmented_x = np.vstack(
            [scaled_x, np.sqrt(ridge) * np.eye(scaled_x.shape[1])]
        )
        augmented_y = np.concatenate(
            [
                targets[training_mask] * training_sqrt_weights,
                np.sqrt(ridge) * scaled_prior,
            ]
        )
        scaled_parameters = np.linalg.lstsq(
            augmented_x, augmented_y, rcond=None
        )[0]
        raw = _unpack_symmetric(scaled_parameters / column_scale, critic.joint_size)
        raw = critic._project_action_block(raw)
        chosen = None
        for blend in (1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01):
            candidate = critic._project_action_block(
                (1.0 - blend) * prior + blend * raw
            )
            if critic.actor_is_valid(candidate, probes, probe_weights):
                chosen = candidate
                accepted_blend = float(blend)
                break
        if chosen is None:
            current = prior.copy()
            accepted_blend = 0.0
            break
        current = chosen

    final_targets = td_targets(current)
    final_parameters = _pack_symmetric(current)
    final_residual = (
        features[validation_mask] @ final_parameters
        - final_targets[validation_mask]
    )
    minimum, condition = critic.action_block_metrics(current)
    normalized = scaled_x / np.maximum(
        np.linalg.norm(scaled_x, axis=1, keepdims=True), 1e-12
    )
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.sum(singular > learning.excitation_rank_tolerance))
    diagnostics = SharedCriticDiagnostics(
        action_source=action_source,
        target_action_mode=target_action_mode,
        intervention_cost_weight=float(intervention_cost_weight),
        safety_active_sample_weight=float(safety_active_sample_weight),
        sample_count=dataset.sample_count,
        feature_count=int(features.shape[1]),
        rank=rank,
        condition_number=float(np.linalg.cond(normalized)),
        iterations=int(iterations),
        ridge=float(ridge),
        accepted_blend=accepted_blend,
        prior_validation_td_rms=prior_validation_rms,
        fitted_validation_td_rms=float(np.sqrt(np.mean(final_residual**2))),
        action_hessian_min_eigenvalue=minimum,
        action_hessian_condition=condition,
        safety_active_fraction=dataset.safety_active_fraction,
        actor_valid=critic.actor_is_valid(current, probes, probe_weights),
    )
    return SharedCriticFit(hessian=current, diagnostics=diagnostics)
