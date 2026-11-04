"""PufferDrive structured schemas and final configuration validation.

The dataclasses in this module define the admissible shape, types, and enum
values for configuration input. Required fields use ``MISSING`` so absent YAML
or overlay values fail explicitly. Range, cross-field, and filesystem rules
that cannot be expressed by OmegaConf's structured configs live alongside the
schemas below.

Enum int values mirror the #defines in pufferlib/ocean/drive/drive.h. We enforce
the match via tests via tests/unit_tests/test_config_schema.py. If a python enum
class does not have corresponding int-class entries to the respective C enum
the test fails.

Enums classes are matched to the respective C counterparts via name matching. The
naming convention is CamelCase for python classes, LowerPascalCase for python values
and PascalCase for C class names and values: every C #define is
`<ENUM_CLASS_NAME_IN_SCREAMING_SNAKE>_<MEMBER_NAME_UPPER>`, e.g.
`InfractionBehavior.stop` <-> `INFRACTION_BEHAVIOR_STOP`.
"""

import copy
import inspect
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, get_args

from omegaconf import MISSING, OmegaConf
from omegaconf.errors import OmegaConfBaseException

import pufferlib


POSITIVE_INT_CONSTRAINT = 1
NONNEGATIVE_INT_CONSTRAINT = 2
POSITIVE_NUMBER_CONSTRAINT = 3
NONNEGATIVE_NUMBER_CONSTRAINT = 4
PROBABILITY_CONSTRAINT = 5
NONEMPTY_STRING_CONSTRAINT = 6
FINITE_NUMBER_CONSTRAINT = 7

# Must match pufferlib/ocean/drive/constants.h's SPLINE_CONSISTENCY_MAX_SAMPLES.
SPLINE_CONSISTENCY_MAX_SAMPLES = 64
# Must match constants.h: LANE_WIDTH, LATTICE_DURATION_TOLERANCE, LATTICE_MAX_PLAN_STEPS and the back-up bound
# LATTICE_TRAIL_BEHIND_M - LATTICE_BACKUP_LANDING_M - LATTICE_REVERSE_EMERGENCY_MAX_M - LATTICE_SPAWN_MAX_LENGTH_M / 2.
LATTICE_LANE_WIDTH_M = 3.7
LATTICE_DURATION_TOLERANCE = 1e-4
LATTICE_MAX_PLAN_STEPS = 400
LATTICE_BACKUP_MAX_M = 20.0 - 0.2 - 2.93 - 3.5
LATTICE_STOP_T_MAX_S = 12.0
LATTICE_RAIL_SPACING_M = 0.5
LATTICE_TRAIL_KEEP_M = 30.0  # mirrors lattice.h: the default trail and the extra capacity of the main rail
LATTICE_TRAIL_KEEP_MAX_M = 94.0
LATTICE_URGENCY_MIN_FRAC = 1e-6  # comfort fractions lie in (0, 1]; mirrors lattice.h's LATTICE_CHECK_EPS lower bound
# Must match constants.h LATTICE_BORROW_MIN_D_M = LATTICE_BORROW_FRACTION * LATTICE_NEIGHBOUR_MIN_M.
LATTICE_BORROW_MIN_D_M = 0.5 * 2.5


def _raise_config_error(context, path, message):
    """Raise a config error with separate field-path and validation-context labels."""
    location = "configuration root" if path == "root" else path
    if context == "load":
        context_suffix = " while loading"
    elif context:
        context_suffix = f" during {context}"
    else:
        context_suffix = ""
    raise pufferlib.APIUsageError(f"Invalid PufferDrive configuration at {location}{context_suffix}: {message}")


def _constrained_field(constraint_mode, default=MISSING):
    """Declare a dataclass field carrying a runtime value constraint."""
    return field(default=default, metadata={"constraint_mode": constraint_mode})


def _validate_value_constraint(value, constraint_mode, context, path):
    """Validate one scalar value against its configured constraint."""
    if value is None and constraint_mode in (
        POSITIVE_INT_CONSTRAINT,
        NONNEGATIVE_INT_CONSTRAINT,
        POSITIVE_NUMBER_CONSTRAINT,
        NONNEGATIVE_NUMBER_CONSTRAINT,
    ):
        return

    if constraint_mode == POSITIVE_INT_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, int) and value > 0
        message = "must be a positive integer"
    elif constraint_mode == NONNEGATIVE_INT_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, int) and value >= 0
        message = "must be a non-negative integer"
    elif constraint_mode == POSITIVE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0
        message = "must be positive"
    elif constraint_mode == NONNEGATIVE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        message = "must be non-negative"
    elif constraint_mode == PROBABILITY_CONSTRAINT:
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and 0.0 <= value <= 1.0
        )
        message = "must be in [0, 1]"
    elif constraint_mode == NONEMPTY_STRING_CONSTRAINT:
        valid = isinstance(value, str) and bool(value.strip())
        message = "must be a non-empty string"
    elif constraint_mode == FINITE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
        message = "must be finite"
    else:
        raise RuntimeError(f"Unknown config constraint mode: {constraint_mode}")
    if not valid:
        _raise_config_error(context, path, message)


class SimulationMode(Enum):
    gigaflow = 0
    replay = 1


class ActionType(Enum):
    discrete = 0
    continuous = 1
    spline = 2
    lattice = 3


class DynamicsModel(Enum):
    classic = 0
    jerk = 1
    spline = 2
    spline_werling = 3


class LatticeExitMode(Enum):
    policy = 0
    goal = 1


class InfractionBehavior(Enum):
    ignore = 0
    stop = 1
    remove = 2


class ControlMode(Enum):
    control_vehicles = 0
    control_agents = 1
    control_wosac = 2
    control_sdc_only = 3


class Controller(Enum):
    static = 0
    policy = 1
    replay = 2
    idm = 3


class NonVehicleController(Enum):
    # "auto" is config-side only: drive.py resolves it to a Controller
    # (replay when non_sdc_controller is idm, else non_sdc_controller).
    auto = -1
    static = 0
    policy = 1
    replay = 2
    idm = 3


class InitMode(Enum):
    create_all_valid = 0
    create_only_controlled = 1


class GoalRegen(Enum):
    finite = 0
    rolling = 1


class GoalSource(Enum):
    route = 0
    map = 1
    gt = 2


class PackageName(Enum):
    ocean = 0


class EnvironmentName(Enum):
    puffer_drive = 0


class PolicyName(Enum):
    Drive = 0


class RNNName(Enum):
    Recurrent = 0


class Activation(Enum):
    relu = 0
    tanh = 1
    gelu = 2


class Optimizer(Enum):
    adam = 0
    adamw = 1
    muon = 2


class Precision(Enum):
    float32 = 0
    bfloat16 = 1


class RolloutDtype(Enum):
    float32 = 0
    float16 = 1


class VectorBackend(Enum):
    PufferEnv = 0
    Serial = 1
    Multiprocessing = 2
    Ray = 3


class ActionSelection(Enum):
    sample = 0
    mode = 1
    mean = 2


class ProfileMode(Enum):
    sim = 0
    training = 1
    all = 2


class RenderView(Enum):
    world = 0
    bev = 1
    agent = 2


@dataclass
class VectorConfig:
    backend: VectorBackend = MISSING
    num_envs: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    num_workers: int | str = MISSING
    batch_size: int | str | None = MISSING
    zero_copy: bool = MISSING
    seed: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)


@dataclass
class ProfileConfig:
    mode: ProfileMode = MISSING
    output_dir: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    warmup_cycles: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    trace_cycles: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    perf_frequency_hz: int = _constrained_field(POSITIVE_INT_CONSTRAINT)


@dataclass
class DriveEnvConfig:
    simulation_mode: SimulationMode = MISSING
    num_agents: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    min_agents_per_env: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_agents_per_env: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    action_type: ActionType = MISSING
    dynamics_model: DynamicsModel = MISSING
    reset_accel_on_stop: bool = MISSING
    spline_horizon_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    spline_consistency_lag_count: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    trajectory_baseline: bool = MISSING
    dt: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    base_max_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    spawn_initial_speed: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    collision_behavior: InfractionBehavior = MISSING
    offroad_behavior: InfractionBehavior = MISSING
    traffic_light_behavior: InfractionBehavior = MISSING
    stop_sign_behavior: InfractionBehavior = MISSING
    traffic_lights_enabled: bool = MISSING
    obs_light_facing_only: bool = MISSING
    obs_rail_frame: bool = MISSING
    obs_car_frame: bool = MISSING
    stop_signs_enabled: bool = MISSING
    yield_signs_enabled: bool = MISSING
    use_map_cache: bool = MISSING
    preload_map_cache: bool = MISSING
    use_neighbor_cache: bool = MISSING
    scenario_length: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    resample_frequency: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    termination_mode: bool = MISSING
    inactive_agent_threshold: float = _constrained_field(PROBABILITY_CONSTRAINT)
    terminate_on_goal: bool = MISSING
    init_step: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    init_step_spread: bool = MISSING
    init_step_min_horizon: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    control_mode: ControlMode = MISSING
    sdc_controller: Controller = MISSING
    non_sdc_controller: Controller = MISSING
    non_vehicle_controller: NonVehicleController = MISSING
    init_mode: InitMode = MISSING
    compute_eval_metrics: bool = MISSING
    eval_training_render: bool = MISSING
    goal_regen_mode: GoalRegen = MISSING
    goal_source: GoalSource = MISSING
    obs_goal_lane_distance: bool = MISSING
    goal_radius: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    goal_speed: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    num_goals: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    min_goal_spacing: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    max_goal_spacing: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    reward_conditioning: bool = MISSING
    reward_randomization: bool = MISSING
    reward_log_sampling: bool = MISSING
    reward_goal: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_collision: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_offroad: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_stop_line: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_comfort: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_lane_align: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_vel_align: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_lane_center: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_center_bias: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_velocity: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_velocity_scale: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    reward_speed_bonus: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_speed_bonus_from_mps: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_reverse: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_timestep: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_overspeed: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_overspeed_scale: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_ade: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_trajectory_consistency: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_route_progress: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_wait_penalty_frac: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_wait_full_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    reward_wait_guard: bool = MISSING
    reward_oncoming_penalty_frac: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    lattice_lat_offsets_m: list[float] = MISSING
    lattice_lat_durations_s: list[float] = MISSING
    lattice_low_speed_distances_m: list[float] = MISSING
    lattice_lon_speeds_mps: list[float] = MISSING
    lattice_lon_durations_s: list[float] = MISSING
    lattice_lon_urgency: bool = MISSING
    lattice_lon_urgency_fracs: list[float] = MISSING
    lattice_stop_distances_m: list[float] = MISSING
    lattice_backup_distances_m: list[float] = MISSING
    lattice_low_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    lattice_decision_period_s: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    lattice_exit_mode: LatticeExitMode = MISSING
    lattice_light_in_view: bool = MISSING
    lattice_oncoming_overtake: bool = MISSING
    lattice_turnaround: bool = MISSING
    lattice_overtake_commit: bool = MISSING
    lattice_trail_keep_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    lattice_exit_goal_refresh: bool = MISSING
    map_dir: str = MISSING
    num_maps: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    obs_slots_lane_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_boundary_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_partners_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_traffic_controls_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_dropout_lane: float = _constrained_field(PROBABILITY_CONSTRAINT)
    obs_dropout_boundary: float = _constrained_field(PROBABILITY_CONSTRAINT)
    obs_lane_stride: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    obs_boundary_stride: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    obs_norm_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_goal_offset_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_xy_offset_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_veh_length_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_veh_width_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_road_seg_length_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_road_seg_width_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_z_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    eval_perceived_size_margin_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    obs_range_road_front_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_road_behind_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_road_side_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_partner_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_traffic_control_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    partner_blindness_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    partner_blindness_trigger_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    partner_blindness_duration_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    phantom_braking_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    phantom_braking_trigger_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    phantom_braking_duration_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)

    # Added by benchmark overlays after the base Hydra config is composed.
    eval_mode: bool | int = 0
    max_scenarios_per_batch: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)


@dataclass
class DrivePolicyConfig:
    ego_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    partner_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    lane_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    boundary_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    traffic_control_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    context_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    encoder_activation: Activation = MISSING
    encoder_layer_norm: bool = MISSING
    mask_padded_features: bool = MISSING
    backbone_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    backbone_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    backbone_activation: Activation = MISSING
    backbone_layer_norm: bool = MISSING
    actor_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    actor_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    actor_head_layer_norm: bool = MISSING
    critic_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    critic_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    critic_head_layer_norm: bool = MISSING
    shared_network: bool = MISSING
    action_type: ActionType = MISSING
    lattice_structured_head: bool = MISSING


@dataclass
class RecurrentConfig:
    input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)


@dataclass
class TrainingConfig:
    name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    project: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    seed: int | None = MISSING
    final_model_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    evaluation_interval_epochs: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    evaluation_benchmarks: str | None = MISSING
    torch_deterministic: bool = MISSING
    cpu_offload: bool = MISSING
    device: str | int = MISSING
    optimizer: Optimizer = MISSING
    anneal_lr: bool = MISSING
    precision: Precision = MISSING
    rollout_dtype: RolloutDtype = MISSING
    total_timesteps: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    learning_rate: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    gamma: float = _constrained_field(PROBABILITY_CONSTRAINT)
    gae_lambda: float = _constrained_field(PROBABILITY_CONSTRAINT)
    update_epochs: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    clip_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    vf_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    vf_clip_coef: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    max_grad_norm: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    normalize_rewards: bool = MISSING
    ent_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    ent_coef_anneal_end_step: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    ent_coef_final: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    use_value_bootstrapping: bool = MISSING
    adam_beta1: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adam_beta2: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adam_eps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    adam_weight_decay: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    data_dir: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    resume_state_path: str | None = MISSING
    checkpoint_interval: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    checkpoint_keep_interval: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    batch_size: int | str = MISSING
    min_batch_size: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    minibatch_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_minibatch_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    bptt_horizon: int | str = MISSING
    compile: bool = MISSING
    compile_mode: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    compile_fullgraph: bool = MISSING
    vtrace_rho_clip: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    vtrace_c_clip: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    adv_sampling_prio_alpha: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adv_sampling_prio_beta0: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adv_filter_enabled: bool = MISSING
    adv_filter_ewma_beta: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adv_filter_threshold_scale: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    # Derived by load_config from rnn_name and intentionally absent from YAML.
    use_rnn: bool = MISSING


@dataclass
class EvaluationConfig:
    num_agents: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_sdc_replay_workers: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    benchmark_config: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    benchmarks: Any = MISSING
    output_name: str | None = MISSING
    output_dir_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    render_scenarios: bool = MISSING
    keep_zlib_replays: bool = MISSING
    render_filter: Any = MISSING
    max_rendered_failures: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    failure_replay_csv: str | None = MISSING
    capture_observations: bool = MISSING
    observation_replay_wave_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    observation_replay_writer_count: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    action_selection: ActionSelection = MISSING


@dataclass
class CheckpointRenderConfig:
    interval_checkpoints: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    views: list[RenderView] = MISSING
    benchmark: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    num_scenarios: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    scenario_length: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)


@dataclass
class PufferDriveConfig:
    load_model_path: str | None = MISSING
    load_id: str | None = MISSING
    num_scenarios: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_runs: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    wandb: bool = MISSING
    wandb_project: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    wandb_group: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    run_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    neptune: bool = MISSING
    neptune_name: str = MISSING
    neptune_project: str = MISSING
    tb: bool = MISSING
    local_rank: int = MISSING
    tag: str | None = MISSING
    eval_simulation: bool | None = MISSING
    package: PackageName = MISSING
    env_name: EnvironmentName = MISSING
    policy_name: PolicyName = MISSING
    rnn_name: RNNName | None = MISSING
    trajectory_training: bool = False
    max_suggestion_cost: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    profile: ProfileConfig = MISSING
    vec: VectorConfig = MISSING
    env: DriveEnvConfig = MISSING
    policy: DrivePolicyConfig = MISSING
    rnn: RecurrentConfig = MISSING
    train: TrainingConfig = MISSING
    sweep: dict = MISSING
    eval: EvaluationConfig | None = None
    render: CheckpointRenderConfig | None = None
    controlled_exp: dict = MISSING

    # Known runtime metadata/options are optional and are not materialized in
    # the caller's plain dictionary when absent.
    no_model_upload: bool = False
    git: dict | None = None


MAX_C_SEED = 2**31 - 1


def normalize_puffer_drive_config(config, context="load"):
    """Validate config structure and types, then return a normalized plain dictionary."""
    if not isinstance(config, Mapping):
        _raise_config_error(context, "root", "must be a mapping")
    try:
        validated = OmegaConf.merge(OmegaConf.structured(PufferDriveConfig), dict(config))
        missing_keys = sorted(OmegaConf.missing_keys(validated))
        if missing_keys:
            _raise_config_error(context, missing_keys[0], "is required")
        container = OmegaConf.to_container(
            validated,
            resolve=True,
            enum_to_str=True,
            throw_on_missing=True,
        )
    except (OmegaConfBaseException, TypeError, ValueError) as exc:
        error_path = getattr(exc, "full_key", None) or "root"
        error_message = str(exc).splitlines()[0]
        _raise_config_error(context, error_path, error_message)
    if container["trajectory_training"] and "lattice" in (container["env"]["action_type"], container["policy"]["action_type"]):
        _raise_config_error(context, "trajectory_training", "cannot be combined with the lattice action type")
    if container["trajectory_training"]:
        # trajectory_training is the single user-facing switch for the spline action mode;
        # env.action_type/policy.action_type are internal implementation details forced here
        # rather than independently settable, to remove the cross-field footgun that already
        # exists between them for discrete/continuous. This overrides unconditionally rather
        # than attempting to detect an "explicit conflicting override", since OmegaConf's
        # merge-to-plain-dict here does not preserve whether a value came from the user or a
        # class default. env.dynamics_model in {"jerk", "spline"} is still enforced below, fail-fast.
        container["env"]["action_type"] = "spline"
        container["policy"]["action_type"] = "spline"
    return container


def _validate_field_constraints(config, schema, context):
    """Apply dataclass field constraints recursively across a normalized config."""
    pending_schemas = [(config, schema, "")]
    for current_config, current_schema, schema_path in pending_schemas:
        if not current_config:
            continue
        for schema_field in fields(current_schema):
            field_name = schema_field.name
            field_path = f"{schema_path}.{field_name}" if schema_path else field_name
            field_value = current_config[field_name]
            constraint_mode = schema_field.metadata.get("constraint_mode")
            if constraint_mode is not None:
                _validate_value_constraint(field_value, constraint_mode, context, field_path)
            nested_schema = schema_field.type
            if not is_dataclass(nested_schema):
                nested_schema = next(
                    (candidate for candidate in get_args(nested_schema) if is_dataclass(candidate)),
                    None,
                )
            if nested_schema is not None and field_value is not None:
                pending_schemas.append((field_value, nested_schema, field_path))


def _validate_string_selection(value, context, path, *, allow_none=True):
    """Validate a string or non-empty list of strings used to select inputs."""
    if value is None and allow_none:
        return
    if isinstance(value, str):
        if not value.strip():
            _raise_config_error(context, path, "must not be empty")
        return
    valid_list = isinstance(value, list) and value and all(isinstance(item, str) and item.strip() for item in value)
    if not valid_list:
        _raise_config_error(context, path, "must be a non-empty string or list of non-empty strings")


def _lattice_steps(duration_s, dt):
    ratio = duration_s / dt
    steps = round(ratio)
    if steps < 1 or steps > LATTICE_MAX_PLAN_STEPS or abs(ratio - steps) > LATTICE_DURATION_TOLERANCE * max(1.0, ratio):
        return None
    return steps


def _validate_lattice_list(values, path, context, max_count, low, high, *, ascending=False):
    if not isinstance(values, list) or not 1 <= len(values) <= max_count:
        _raise_config_error(context, path, f"must be a list of 1 to {max_count} numbers")
    for value in values:
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            _raise_config_error(context, path, f"entries must be finite and within [{low}, {high}]")
    if ascending and any(later <= earlier for earlier, later in zip(values, values[1:])):
        _raise_config_error(context, path, "must be strictly ascending")


def _validate_lattice_config(config, context):
    """spline_werling / lattice: pairing rules, menu ranges and whole-step durations (mirrors lattice.h)."""
    env = config["env"]
    policy = config["policy"]
    uses_lattice = env["dynamics_model"] == "spline_werling"
    if uses_lattice != (env["action_type"] == "lattice") or uses_lattice != (policy["action_type"] == "lattice"):
        _raise_config_error(
            context,
            "env.dynamics_model",
            "'spline_werling' requires env.action_type and policy.action_type 'lattice', and vice versa",
        )
    if policy["lattice_structured_head"] and not uses_lattice:
        _raise_config_error(context, "policy.lattice_structured_head", "needs env.dynamics_model 'spline_werling'")
    if env["obs_rail_frame"] and not uses_lattice:
        _raise_config_error(context, "env.obs_rail_frame", "needs env.dynamics_model 'spline_werling'")
    if not env["obs_car_frame"] and not env["obs_rail_frame"]:
        _raise_config_error(context, "env.obs_car_frame", "false needs env.obs_rail_frame")
    if not uses_lattice:
        return
    from pufferlib.ocean.drive import binding

    dt = env["dt"]
    if env["reset_accel_on_stop"]:
        _raise_config_error(context, "env.reset_accel_on_stop", "must be false for spline_werling")
    if env["trajectory_baseline"]:
        _raise_config_error(context, "env.trajectory_baseline", "cannot be combined with spline_werling")
    if config["eval"] is not None and config["eval"]["action_selection"] == "mean":
        _raise_config_error(context, "eval.action_selection", "'mean' is undefined for the lattice action type")
    if env["lattice_exit_mode"] == "goal" and env["goal_source"] == "gt":
        _raise_config_error(context, "env.lattice_exit_mode", "'goal' needs goal lanes, which goal_source 'gt' lacks")
    gamma = config["train"]["gamma"]
    if gamma >= 1.0:
        wait_horizon_steps = env["scenario_length"]
    elif config["train"]["use_value_bootstrapping"]:
        # truncations bootstrap from the value, so a wait the episode end cuts off still counts in full
        wait_horizon_steps = 1.0 / (1.0 - gamma)
    else:
        wait_horizon_steps = (1.0 - gamma ** env["scenario_length"]) / (1.0 - gamma)
    if env["reward_wait_guard"] and env["reward_wait_penalty_frac"] * wait_horizon_steps >= 1.0:
        _raise_config_error(
            context,
            "env.reward_wait_penalty_frac",
            f"a whole episode at standstill would cost {env['reward_wait_penalty_frac'] * wait_horizon_steps:.2f} "
            "of the cheapest infraction penalty; it must stay below 1 so crashing never pays",
        )
    if env["lattice_overtake_commit"] and not env["lattice_oncoming_overtake"]:
        _raise_config_error(context, "env.lattice_overtake_commit", "needs env.lattice_oncoming_overtake")
    trail_keep_m = env["lattice_trail_keep_m"]
    extra_trail_samples = (trail_keep_m - LATTICE_TRAIL_KEEP_M) / LATTICE_RAIL_SPACING_M
    if not LATTICE_TRAIL_KEEP_M <= trail_keep_m <= LATTICE_TRAIL_KEEP_MAX_M or extra_trail_samples != int(
        extra_trail_samples
    ):
        _raise_config_error(
            context,
            "env.lattice_trail_keep_m",
            f"must be a multiple of {LATTICE_RAIL_SPACING_M} m in [{LATTICE_TRAIL_KEEP_M}, {LATTICE_TRAIL_KEEP_MAX_M}]",
        )
    if env["lattice_exit_goal_refresh"] and env["lattice_exit_mode"] != "goal":
        _raise_config_error(context, "env.lattice_exit_goal_refresh", "needs env.lattice_exit_mode 'goal'")
    if env["reward_oncoming_penalty_frac"] > 0.0 and not env["lattice_oncoming_overtake"]:
        _raise_config_error(context, "env.reward_oncoming_penalty_frac", "needs env.lattice_oncoming_overtake")
    standstill_borrowing_cost = (
        env["reward_wait_penalty_frac"] + env["reward_oncoming_penalty_frac"]
    ) * wait_horizon_steps
    if env["reward_wait_guard"] and standstill_borrowing_cost >= 1.0:
        _raise_config_error(
            context,
            "env.reward_oncoming_penalty_frac",
            f"a whole episode standing in a borrowed oncoming lane would cost {standstill_borrowing_cost:.2f} "
            "of the cheapest infraction penalty; wait + oncoming fractions must stay below 1 so crashing never pays",
        )
    offsets = env["lattice_lat_offsets_m"]
    _validate_lattice_list(
        offsets,
        "env.lattice_lat_offsets_m",
        context,
        binding.LATTICE_MAX_LAT_OFFSETS,
        -LATTICE_LANE_WIDTH_M,
        LATTICE_LANE_WIDTH_M,
        ascending=True,
    )
    if 0 not in offsets:
        _raise_config_error(context, "env.lattice_lat_offsets_m", "must contain 0 (the lane centre)")
    if env["lattice_oncoming_overtake"] and not max(offsets) < LATTICE_BORROW_MIN_D_M:
        _raise_config_error(
            context,
            "env.lattice_lat_offsets_m",
            f"must stay below {LATTICE_BORROW_MIN_D_M} m with env.lattice_oncoming_overtake (larger reads as borrowing)",
        )
    duration_lists = (
        ("lattice_lat_durations_s", binding.LATTICE_MAX_LAT_DURATIONS),
        ("lattice_lon_durations_s", binding.LATTICE_MAX_LON_DURATIONS),
    )
    for key, max_count in duration_lists:
        _validate_lattice_list(env[key], f"env.{key}", context, max_count, dt, LATTICE_STOP_T_MAX_S)
        for duration_s in env[key]:
            if _lattice_steps(duration_s, dt) is None:
                _raise_config_error(context, f"env.{key}", f"{duration_s} s is not a whole number of dt={dt} steps")
    _validate_lattice_list(
        env["lattice_low_speed_distances_m"],
        "env.lattice_low_speed_distances_m",
        context,
        binding.LATTICE_MAX_LAT_DURATIONS,
        1.0,
        100.0,
    )
    if len(env["lattice_low_speed_distances_m"]) != len(env["lattice_lat_durations_s"]):
        _raise_config_error(
            context, "env.lattice_low_speed_distances_m", "must have one entry per env.lattice_lat_durations_s entry"
        )
    _validate_lattice_list(
        env["lattice_lon_speeds_mps"],
        "env.lattice_lon_speeds_mps",
        context,
        binding.LATTICE_MAX_LON_SPEEDS,
        0.0,
        env["base_max_speed_mps"],
        ascending=policy["lattice_structured_head"],
    )
    _validate_lattice_list(
        env["lattice_stop_distances_m"],
        "env.lattice_stop_distances_m",
        context,
        binding.LATTICE_MAX_STOP_DISTANCES,
        0.5,
        500.0,
        ascending=policy["lattice_structured_head"],
    )
    _validate_lattice_list(
        env["lattice_lon_urgency_fracs"],
        "env.lattice_lon_urgency_fracs",
        context,
        binding.LATTICE_MAX_LON_DURATIONS,
        LATTICE_URGENCY_MIN_FRAC,
        1.0,
        ascending=True,
    )
    _validate_lattice_list(
        env["lattice_backup_distances_m"],
        "env.lattice_backup_distances_m",
        context,
        binding.LATTICE_MAX_BACKUP_DISTANCES,
        0.1,
        LATTICE_BACKUP_MAX_M,
    )
    if not env["lattice_low_speed_mps"] < env["base_max_speed_mps"]:
        _raise_config_error(context, "env.lattice_low_speed_mps", "must be below env.base_max_speed_mps")
    for grid_s in (env["lattice_decision_period_s"], 1.2, 0.3):
        if _lattice_steps(grid_s, dt) is None:
            _raise_config_error(context, "env.dt", f"must divide {grid_s} s (decision period and plan grids)")


def _validate_cross_field_constraints(config, context):
    """Validate relationships and context-dependent rules spanning config fields."""
    if config["load_id"] is not None and not (config["wandb"] or config["neptune"]):
        _raise_config_error(context, "load_id", "requires wandb or neptune")
    train = config["train"]
    if train["checkpoint_keep_interval"] % train["checkpoint_interval"] != 0:
        _raise_config_error(
            context, "train.checkpoint_keep_interval", "must be 0 or a multiple of train.checkpoint_interval"
        )
    if train["ent_coef_anneal_end_step"] > 0 and train["ent_coef_final"] > train["ent_coef"]:
        _raise_config_error(context, "train.ent_coef_final", "must not exceed train.ent_coef when annealing")

    env = config["env"]
    if env["min_agents_per_env"] > env["max_agents_per_env"]:
        _raise_config_error(context, "env.min_agents_per_env", "must not exceed env.max_agents_per_env")
    if env["num_agents"] < env["min_agents_per_env"]:
        _raise_config_error(context, "env.num_agents", "must be at least env.min_agents_per_env")
    if env["init_step"] >= env["scenario_length"]:
        _raise_config_error(context, "env.init_step", "must be smaller than env.scenario_length")
    if env["spawn_initial_speed"] > env["base_max_speed_mps"]:
        _raise_config_error(context, "env.spawn_initial_speed", "must not exceed env.base_max_speed_mps")
    if env["reward_speed_bonus_from_mps"] >= env["base_max_speed_mps"]:
        _raise_config_error(context, "env.reward_speed_bonus_from_mps", "must be below env.base_max_speed_mps")
    if env["min_goal_spacing"] > env["max_goal_spacing"]:
        _raise_config_error(context, "env.min_goal_spacing", "must not exceed env.max_goal_spacing")
    if env["preload_map_cache"] and not env["use_map_cache"]:
        _raise_config_error(context, "env.preload_map_cache", "requires env.use_map_cache to be true")

    if env["reward_randomization"] and not env["reward_conditioning"]:
        _raise_config_error(context, "env.reward_randomization", "requires env.reward_conditioning")
    if env["init_step_spread"] and env["simulation_mode"] != "replay":
        _raise_config_error(context, "env.init_step_spread", "is only supported in replay mode")
    if env["init_step_spread"] and env["init_step_min_horizon"] >= env["scenario_length"]:
        _raise_config_error(context, "env.init_step_min_horizon", "must be smaller than env.scenario_length")
    if env["goal_source"] == "gt" and env["simulation_mode"] != "replay":
        _raise_config_error(context, "env.goal_source", "'gt' is only supported in replay mode")
    if env["terminate_on_goal"] and (env["simulation_mode"] != "replay" or env["control_mode"] != "control_sdc_only"):
        _raise_config_error(context, "env.terminate_on_goal", "requires replay mode with control_sdc_only")
    if env.get("eval_mode") is not None and (
        not isinstance(env["eval_mode"], (bool, int)) or env["eval_mode"] not in (0, 1)
    ):
        _raise_config_error(context, "env.eval_mode", "must be a boolean or 0/1")
    if env["eval_training_render"] and not env.get("eval_mode"):
        _raise_config_error(context, "env.eval_training_render", "requires env.eval_mode")
    if env["eval_training_render"] and env["simulation_mode"] != "gigaflow":
        _raise_config_error(context, "env.eval_training_render", "is only supported in gigaflow mode")
    single_agent_replay = env["simulation_mode"] == "replay" and env["control_mode"] == "control_sdc_only"
    if env.get("eval_mode") and not single_agent_replay and env["num_agents"] < env["max_agents_per_env"]:
        _raise_config_error(context, "env.num_agents", "must be at least env.max_agents_per_env during evaluation")

    from pufferlib.ocean.drive import binding

    if env["num_goals"] > binding.MAX_GOALS:
        _raise_config_error(context, "env.num_goals", f"must not exceed {binding.MAX_GOALS}")

    policy = config["policy"]
    # Discrete policy outputs can be decoded into continuous controls; the inverse has no defined mapping.
    if env["action_type"] == "discrete" and policy["action_type"] == "continuous":
        _raise_config_error(
            context,
            "policy.action_type",
            "cannot be continuous when env.action_type is discrete",
        )
    # Unlike discrete/continuous, spline has no bridging table between a mismatched env/policy
    # action_type — trajectory_training normally keeps both in lockstep, but env.action_type
    # can still be set to "spline" directly (bypassing that switch), so this is a real
    # reachable state, not just defense-in-depth.
    if (env["action_type"] == "spline") != (policy["action_type"] == "spline"):
        _raise_config_error(
            context,
            "policy.action_type",
            "must be 'spline' if and only if env.action_type is 'spline' (no discrete/continuous "
            "bridging exists for spline)",
        )
    # Gated on env["action_type"]=="spline" itself, not config["trajectory_training"] --
    # these are physical requirements of the C spline decode path (move_dynamics), and
    # env.action_type can reach "spline" by being set directly, bypassing the
    # trajectory_training convenience switch (line 616 above already requires
    # policy.action_type to match it when that happens). Gating on trajectory_training
    # alone would let dynamics_model=="classic"/an unfit horizon through untouched in
    # that direct-set path -- move_dynamics's DYNAMICS_MODEL_CLASSIC branch has no
    # ACTION_TYPE_SPLINE case and would silently leave the agent inert instead of erroring.
    # Spline dynamics decodes six floats per agent from the spline action buffer; nothing else feeds it.
    if env["dynamics_model"] == "spline" and env["action_type"] != "spline":
        _raise_config_error(context, "env.dynamics_model", "'spline' requires env.action_type to be 'spline'")
    if env["trajectory_baseline"]:
        # trajectory_training forces the spline action type, whose own curve would collide with the fitted one
        if config["trajectory_training"]:
            _raise_config_error(context, "env.trajectory_baseline", "cannot be combined with trajectory_training")
        if env["dynamics_model"] != "jerk" or env["action_type"] != "continuous":
            _raise_config_error(
                context,
                "env.trajectory_baseline",
                "requires env.dynamics_model 'jerk' and env.action_type 'continuous'",
            )
        if not env["spline_horizon_seconds"] > env["dt"]:
            _raise_config_error(
                context,
                "env.spline_horizon_seconds",
                "must exceed env.dt when env.trajectory_baseline is on (the fitted curve is drawn from dt to it)",
            )
    if env["action_type"] == "spline":
        if env["dynamics_model"] not in ("jerk", "spline"):
            _raise_config_error(
                context, "env.action_type", "'spline' requires env.dynamics_model to be 'jerk' or 'spline'"
            )
        # At least two horizon steps: the consistency term averages over max_lag-1 slots, so a
        # horizon under 2*dt leaves it dividing by zero.
        if env["spline_horizon_seconds"] < 2 * env["dt"]:
            _raise_config_error(context, "env.spline_horizon_seconds", "must be at least 2 * env.dt")
        implied_samples = (env["spline_horizon_seconds"] - env["dt"]) / env["dt"]
        if implied_samples > SPLINE_CONSISTENCY_MAX_SAMPLES:
            _raise_config_error(
                context,
                "env.spline_horizon_seconds",
                f"implies {implied_samples:.0f} consistency-check samples, exceeding the "
                f"{SPLINE_CONSISTENCY_MAX_SAMPLES} cap; reduce spline_horizon_seconds or increase dt",
            )
        if env["spline_consistency_lag_count"] > binding.SPLINE_CONSISTENCY_MAX_LAG:
            _raise_config_error(
                context,
                "env.spline_consistency_lag_count",
                f"must not exceed {binding.SPLINE_CONSISTENCY_MAX_LAG}",
            )
        # Lag j only reaches slots 1..max_lag-j, so lags past max_lag-1 land solely on slot 0,
        # which the term excludes -- they would be silently inert rather than wrong.
        implied_max_lag = math.floor(implied_samples) + 1
        if env["spline_consistency_lag_count"] > implied_max_lag - 1:
            _raise_config_error(
                context,
                "env.spline_consistency_lag_count",
                f"must not exceed {implied_max_lag - 1} at this spline_horizon_seconds/dt; "
                "deeper lags share no scored slot with the current curve",
            )
    _validate_lattice_config(config, context)
    if config["rnn_name"] is not None:
        if policy["backbone_num_layers"] == 0:
            _raise_config_error(
                context,
                "policy.backbone_num_layers",
                "must be positive when rnn_name is enabled",
            )
        backbone_size = policy["backbone_hidden_size"]
        if config["rnn"]["input_size"] != backbone_size or config["rnn"]["hidden_size"] != backbone_size:
            _raise_config_error(context, "rnn", "input_size and hidden_size must match policy.backbone_hidden_size")

    train = config["train"]
    evaluation_benchmarks = train["evaluation_benchmarks"]
    evaluation_disabled = train["evaluation_interval_epochs"] is None
    if not (evaluation_disabled and evaluation_benchmarks is None) and (
        not isinstance(evaluation_benchmarks, str) or not evaluation_benchmarks.strip()
    ):
        _raise_config_error(context, "train.evaluation_benchmarks", "must be a non-empty string")
    if not context.startswith("evaluation") and context != "simulation profiling":
        for field_name in ("batch_size", "bptt_horizon"):
            if train[field_name] != "auto":
                _validate_value_constraint(train[field_name], POSITIVE_INT_CONSTRAINT, context, f"train.{field_name}")
        if train["batch_size"] == "auto" and train["bptt_horizon"] == "auto":
            _raise_config_error(context, "train", "batch_size and bptt_horizon cannot both be 'auto'")
        if (
            train["minibatch_size"] > train["max_minibatch_size"]
            and train["minibatch_size"] % train["max_minibatch_size"] != 0
        ):
            _raise_config_error(
                context,
                "train.minibatch_size",
                "must be divisible by train.max_minibatch_size when it exceeds that value",
            )
        if train["batch_size"] != "auto" and train["batch_size"] < train["minibatch_size"]:
            _raise_config_error(context, "train.batch_size", "must be at least train.minibatch_size")
        effective_minibatch_size = min(train["minibatch_size"], train["max_minibatch_size"])
        if train["bptt_horizon"] != "auto":
            if effective_minibatch_size % train["bptt_horizon"] != 0:
                _raise_config_error(
                    context,
                    "train.minibatch_size",
                    "the effective minibatch size must be divisible by train.bptt_horizon",
                )
            if train["batch_size"] == "auto":
                total_agents = config["vec"]["num_envs"] * config["env"]["num_agents"]
                derived_batch_size = total_agents * train["bptt_horizon"]
                if derived_batch_size < train["minibatch_size"]:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        f"the derived batch_size ({derived_batch_size}) must be at least train.minibatch_size ({train['minibatch_size']})",
                    )
            else:
                total_agents = config["vec"]["num_envs"] * config["env"]["num_agents"]
                segments = train["batch_size"] // train["bptt_horizon"]
                if total_agents > segments:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        f"total agents ({total_agents}) must be <= segments ({segments}) (batch_size {train['batch_size']} // bptt_horizon {train['bptt_horizon']})",
                    )
        else:
            # bptt_horizon is "auto", so we compute it using batch_size and total_agents
            total_agents = config["vec"]["num_envs"] * config["env"]["num_agents"]
            if train["batch_size"] != "auto":
                if train["batch_size"] < total_agents:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        f"batch_size {train['batch_size']} must be at least total agents {total_agents} to automatically derive bptt_horizon",
                    )
                horizon = train["batch_size"] // total_agents
                if horizon == 0:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        "batch_size / total agents resulted in a bptt_horizon of 0",
                    )
                if effective_minibatch_size % horizon != 0:
                    _raise_config_error(
                        context,
                        "train.minibatch_size",
                        f"the effective minibatch size ({effective_minibatch_size}) must be divisible by the auto-computed bptt_horizon ({horizon})",
                    )
    eval_config = config["eval"]
    checkpoint_render_required = (config.get("render") or {}).get("interval_checkpoints") is not None
    evaluation_required = (
        context.startswith("evaluation")
        or config["train"]["evaluation_interval_epochs"] is not None
        or checkpoint_render_required
    )
    if not eval_config:
        if evaluation_required:
            _raise_config_error(context, "eval", "a complete eval section is required")
    else:
        _validate_string_selection(eval_config["benchmarks"], context, "eval.benchmarks")
        _validate_string_selection(eval_config["render_filter"], context, "eval.render_filter")
        if eval_config["failure_replay_csv"] is not None and eval_config["render_filter"] is None:
            _raise_config_error(context, "eval.failure_replay_csv", "requires eval.render_filter")
        if eval_config["failure_replay_csv"] is not None and (
            eval_config["render_scenarios"] or env["eval_training_render"]
        ):
            _raise_config_error(
                context,
                "eval.failure_replay_csv",
                "cannot be combined with scenario rendering",
            )

    vector_config = config["vec"]
    if vector_config["num_workers"] != "auto":
        _validate_value_constraint(vector_config["num_workers"], POSITIVE_INT_CONSTRAINT, context, "vec.num_workers")
    if vector_config["batch_size"] not in ("auto", None):
        _validate_value_constraint(vector_config["batch_size"], POSITIVE_INT_CONSTRAINT, context, "vec.batch_size")
    if vector_config["seed"] is not None and vector_config["seed"] > MAX_C_SEED:
        _raise_config_error(context, "vec.seed", f"must not exceed the C RNG maximum {MAX_C_SEED}")


def validate_puffer_drive_config(config, context) -> None:
    """Validate field and cross-field semantics on a normalized PufferDrive config."""
    _validate_field_constraints(config, PufferDriveConfig, context)
    _validate_cross_field_constraints(config, context)


def _validate_map_resources(env, context):
    """Validate an environment's map path and count, returning the available map count."""
    map_dir = env["map_dir"]
    if not isinstance(map_dir, str) or not map_dir:
        _raise_config_error(context, "env.map_dir", "must be a non-empty path")
    if os.path.isfile(map_dir) and map_dir.endswith(".bin"):
        available_maps = 1
    elif os.path.isdir(map_dir):
        available_maps = sum(name.endswith(".bin") for name in os.listdir(map_dir))
    else:
        message = f"path does not exist: {map_dir}"
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        manifest_path = os.path.join(repo_root, "data_utils", "datasets.yaml")
        dataset_name = os.path.basename(os.path.normpath(str(map_dir)))
        if os.path.isfile(manifest_path):
            with open(manifest_path) as manifest_file:
                is_registered_dataset = any(line.startswith(f"{dataset_name}:") for line in manifest_file)
            if is_registered_dataset:
                message += f"; fetch it with: python data_utils/fetch_data.py {dataset_name}"
        _raise_config_error(context, "env.map_dir", message)
    if available_maps == 0:
        _raise_config_error(context, "env.map_dir", "contains no .bin maps")
    if env["num_maps"] > available_maps:
        _raise_config_error(
            context, "env.num_maps", f"requests {env['num_maps']} maps but only {available_maps} are available"
        )
    return available_maps


def puffer_drive_constructor_keys():
    """Return keyword arguments accepted by the PufferDrive constructor."""
    from pufferlib.ocean.drive.drive import Drive

    return set(inspect.signature(Drive.__init__).parameters) - {"self"}


def normalize_puffer_drive_benchmarks(environment_config, benchmarks, context, validate_resources=True):
    """Validate benchmark definitions and return normalized copies for merging."""
    if not isinstance(environment_config, Mapping):
        _raise_config_error(context, "env", "must be a mapping")
    accepted_environment_fields = puffer_drive_constructor_keys()
    unknown_environment_fields = set(environment_config) - accepted_environment_fields
    if unknown_environment_fields:
        _raise_config_error(
            context,
            "env",
            f"has unsupported fields: {', '.join(sorted(unknown_environment_fields))}",
        )

    normalized_benchmarks = []
    for benchmark_idx, benchmark in enumerate(benchmarks):
        benchmark_path = f"benchmarks[{benchmark_idx}]"
        if not isinstance(benchmark, Mapping):
            _raise_config_error(context, benchmark_path, "must be a mapping")
        benchmark_name = benchmark.get("name")
        if not isinstance(benchmark_name, str) or not benchmark_name.strip():
            _raise_config_error(context, f"{benchmark_path}.name", "must be a non-empty string")
        benchmark_name = benchmark_name.strip()
        benchmark_path = f"benchmark.{benchmark_name}"

        unknown_benchmark_fields = set(benchmark) - {"name", "seed", "num_scenarios", "env"}
        if unknown_benchmark_fields:
            _raise_config_error(
                context,
                benchmark_path,
                f"has unsupported fields: {', '.join(sorted(unknown_benchmark_fields))}",
            )

        benchmark_environment = benchmark.get("env")
        if not isinstance(benchmark_environment, Mapping):
            _raise_config_error(context, f"{benchmark_path}.env", "must be a mapping")
        unknown_environment_fields = set(benchmark_environment) - accepted_environment_fields
        if unknown_environment_fields:
            _raise_config_error(
                context,
                f"{benchmark_path}.env",
                f"has unsupported fields: {', '.join(sorted(unknown_environment_fields))}",
            )

        simulation_mode = benchmark_environment.get("simulation_mode")
        if simulation_mode not in ("gigaflow", "replay"):
            _raise_config_error(context, f"{benchmark_path}.env.simulation_mode", "must be 'gigaflow' or 'replay'")
        eval_training_render = benchmark_environment.get("eval_training_render", False)
        if not isinstance(eval_training_render, bool):
            _raise_config_error(
                context,
                f"{benchmark_path}.env.eval_training_render",
                "must be a boolean",
            )
        control_mode = benchmark_environment.get("control_mode")
        if control_mode is not None and (not isinstance(control_mode, str) or not control_mode):
            _raise_config_error(context, f"{benchmark_path}.env.control_mode", "must be a non-empty string")
        if control_mode is None and not eval_training_render:
            _raise_config_error(context, f"{benchmark_path}.env.control_mode", "must be a non-empty string")
        if eval_training_render and simulation_mode != "gigaflow":
            _raise_config_error(
                context,
                f"{benchmark_path}.env.eval_training_render",
                "is only supported in gigaflow mode",
            )

        seed = benchmark.get("seed")
        if seed is None:
            _raise_config_error(context, f"{benchmark_path}.seed", "must be a non-negative integer")
        _validate_value_constraint(seed, NONNEGATIVE_INT_CONSTRAINT, context, f"{benchmark_path}.seed")
        if seed > MAX_C_SEED:
            _raise_config_error(context, f"{benchmark_path}.seed", f"must not exceed the C RNG maximum {MAX_C_SEED}")
        num_scenarios = benchmark.get("num_scenarios")
        if num_scenarios is None:
            _raise_config_error(context, f"{benchmark_path}.num_scenarios", "must be a positive integer")
        _validate_value_constraint(
            num_scenarios,
            POSITIVE_INT_CONSTRAINT,
            context,
            f"{benchmark_path}.num_scenarios",
        )
        num_maps = benchmark_environment.get("num_maps")
        if num_maps is None:
            _raise_config_error(context, f"{benchmark_path}.env.num_maps", "must be a positive integer")
        _validate_value_constraint(num_maps, POSITIVE_INT_CONSTRAINT, context, f"{benchmark_path}.env.num_maps")

        max_agents_per_env = benchmark_environment.get("max_agents_per_env")
        single_agent_replay = simulation_mode == "replay" and control_mode == "control_sdc_only"
        if max_agents_per_env is None and not single_agent_replay and not eval_training_render:
            _raise_config_error(context, f"{benchmark_path}.env.max_agents_per_env", "must be a positive integer")
        if max_agents_per_env is not None:
            _validate_value_constraint(
                max_agents_per_env,
                POSITIVE_INT_CONSTRAINT,
                context,
                f"{benchmark_path}.env.max_agents_per_env",
            )
        max_scenarios_per_batch = benchmark_environment.get("max_scenarios_per_batch")
        if max_scenarios_per_batch is not None:
            _validate_value_constraint(
                max_scenarios_per_batch,
                POSITIVE_INT_CONSTRAINT,
                context,
                f"{benchmark_path}.env.max_scenarios_per_batch",
            )

        normalized_environment = copy.deepcopy(dict(benchmark_environment))
        map_dir = normalized_environment.get("map_dir")
        if not isinstance(map_dir, str) or not map_dir:
            _raise_config_error(context, f"{benchmark_path}.env.map_dir", "must be a non-empty path")
        normalized_environment["map_dir"] = os.path.abspath(map_dir)
        if validate_resources:
            _validate_map_resources(normalized_environment, f"{context}.{benchmark_path}")
        if max_agents_per_env is None:
            normalized_environment.pop("max_agents_per_env", None)

        normalized_benchmarks.append(
            {
                "name": benchmark_name,
                "seed": seed,
                "num_scenarios": num_scenarios,
                "env": normalized_environment,
            }
        )
    return normalized_benchmarks


def validate_puffer_drive_resources(config, context):
    """Check final filesystem inputs separately from config semantics."""
    _validate_map_resources(config["env"], context)

    load_model_path = config.get("load_model_path")
    if load_model_path not in (None, "latest") and not os.path.isfile(load_model_path):
        _raise_config_error(context, "load_model_path", f"checkpoint does not exist: {load_model_path}")

    eval_config = config.get("eval")
    if eval_config and eval_config.get("failure_replay_csv"):
        failure_csv = eval_config["failure_replay_csv"]
        if not os.path.isfile(failure_csv):
            _raise_config_error(context, "eval.failure_replay_csv", f"file does not exist: {failure_csv}")
