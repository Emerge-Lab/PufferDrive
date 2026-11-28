import numpy as np
import gymnasium
import json
import struct
import os

import torch
import pufferlib
import math
from enum import IntEnum
from pufferlib.ocean.drive import binding
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # non-interactive backend


class RenderView(IntEnum):
    FULL_SIM_STATE = 0  # Orthographic top-down, fully observable simulator state
    BEV_AGENT_OBS = 1  # Orthographic top-down, only show what the selected agent can observe
    AGENT_PERSP = 2  # Third-person perspective following selected agent
    SENSOR_NOISE = 3  # Agent view, including perception noise
    FOLLOW_AGENT = 4  # Zoomed orthographic view locked to one agent


class RegMode(IntEnum):
    NONE = 0
    LOG_PROB_DIRECT = 1
    KL_ANCHOR = 2


DYNAMICS_MODEL_MAP = {"classic": 0, "delta_local": 2}
CONTROLLER_MAP = {
    "static": 0,
    "policy": 1,
    "replay": 2,
}


class Drive(pufferlib.PufferEnv):
    def __init__(
        self,
        render_mode=RenderView.FULL_SIM_STATE,
        report_interval=1,
        width=1280,
        height=1024,
        human_agent_idx=0,
        reward_vehicle_collision=-0.5,
        reward_offroad_collision=-0.5,
        reward_goal=1.0,
        goal_behavior=0,
        goal_target_distance=10.0,
        goal_radius=2.0,
        collision_behavior=0,
        offroad_behavior=0,
        dt=0.1,
        episode_length=None,
        termination_mode=None,
        resample_frequency=91,
        num_maps=100,
        num_agents=512,
        action_type="discrete",
        dynamics_model="classic",
        buf=None,
        seed=1,
        init_steps=0,
        init_mode="create_all_valid",
        control_mode="control_vehicles",
        sdc_controller="policy",
        non_sdc_controller="policy",
        non_vehicle_controller="auto",
        max_controlled_agents=32,
        map_dir="resources/drive/binaries/training",
        ini_file_path="pufferlib/config/ocean/drive.ini",
        reg_mode="None",
        anchor_cpt_path=None,
        uses_memory=False,
        memory_size=0,
        fix_rewards=False,
        fix_lambdas=True,
        lambda_value=0.0,
        obs_partner_noise_speed=0.0,
        obs_partner_noise_pos=0.0,
        async_resets=True,
        spawn_agents=0,
        goal_distance_min=5.0,
        goal_distance_max=50.0,
        target_speed=0.0,
        target_speed_min=0.0,
        target_speed_max=0.0,
        randomize_target_speed=False,
        speed_reward_weight=0.0,
        speed_reward_sigma=2.5,
        accel_penalty=0.0,
        terminate_on_failure=0,
    ):
        # env
        self.dt = dt
        self.render_mode = render_mode
        self.num_maps = num_maps
        self.report_interval = report_interval
        self.reward_vehicle_collision = reward_vehicle_collision
        self.reward_offroad_collision = reward_offroad_collision
        self.reward_goal = reward_goal
        self.goal_radius = goal_radius
        self.goal_behavior = goal_behavior
        self.goal_target_distance = goal_target_distance
        self.collision_behavior = collision_behavior
        self.offroad_behavior = offroad_behavior
        self.human_agent_idx = human_agent_idx
        self.episode_length = episode_length
        self.termination_mode = termination_mode
        self.resample_frequency = resample_frequency
        self.dynamics_model = dynamics_model
        self.ini_file_path = ini_file_path
        self.uses_memory = uses_memory
        self.memory_size = memory_size
        self.total_num_samples = 0
        self.max_controlled_agents = max_controlled_agents
        self.anchor_cpt_path = anchor_cpt_path
        self.fix_rewards = fix_rewards
        self.fix_lambdas = fix_lambdas
        self.lambda_value = lambda_value
        self.obs_partner_noise_speed = obs_partner_noise_speed
        self.obs_partner_noise_pos = obs_partner_noise_pos
        self._dynamics_model_flag = DYNAMICS_MODEL_MAP[dynamics_model]
        self.async_resets = bool(async_resets)
        self.spawn_agents = int(spawn_agents)
        self.goal_distance_min = float(goal_distance_min)
        self.goal_distance_max = float(goal_distance_max)
        self.target_speed = float(target_speed)
        self.target_speed_min = float(target_speed_min)
        self.target_speed_max = float(target_speed_max)
        self.randomize_target_speed = bool(randomize_target_speed)
        self.speed_reward_weight = float(speed_reward_weight)
        self.speed_reward_sigma = float(speed_reward_sigma)
        self.accel_penalty = float(accel_penalty)
        self.terminate_on_failure = int(terminate_on_failure)

        # Observation space calculation
        self.ego_features = binding.EGO_FEATURES

        # Extract observation shapes from constants
        # These need to be defined in C, since they determine the shape of the arrays
        self.max_road_objects = binding.MAX_ROAD_SEGMENT_OBSERVATIONS
        self.max_partner_objects = binding.MAX_AGENTS - 1
        self.partner_features = binding.PARTNER_FEATURES
        self.road_features = binding.ROAD_FEATURES
        self.corner_views = binding.CORNER_VIEWS
        self.corner_partners = binding.CORNER_PARTNERS

        self.num_obs = (
            self.ego_features
            + self.max_partner_objects * self.partner_features
            + self.corner_views * self.corner_partners * self.partner_features
            + self.max_road_objects * self.road_features
        )
        self.single_observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(self.num_obs,), dtype=np.float32)

        self.init_steps = init_steps
        self.init_mode_str = init_mode
        self.control_mode_str = control_mode
        self.sdc_controller_str = sdc_controller
        self.non_sdc_controller_str = non_sdc_controller
        self.non_vehicle_controller_str = non_vehicle_controller
        self.map_dir = map_dir
        str_to_reg_mode = {
            "None": RegMode.NONE,
            "log_prob_direct": RegMode.LOG_PROB_DIRECT,
            "kl_anchor": RegMode.KL_ANCHOR,
        }
        self.reg_mode = str_to_reg_mode.get(str(reg_mode).strip('"'))

        if self.control_mode_str == "control_vehicles":
            self.control_mode = 0
        elif self.control_mode_str == "control_agents":
            self.control_mode = 1
        elif self.control_mode_str == "control_wosac":
            self.control_mode = 2
        elif self.control_mode_str == "control_sdc_only":
            self.control_mode = 3
        elif self.control_mode_str == "control_mixed_play":
            self.control_mode = 4
        elif self.control_mode_str == "inferred_expert_actions":
            self.control_mode = 5
        elif self.control_mode_str == "expert_replay":
            self.control_mode = 6
        else:
            raise ValueError(
                f"control_mode must be one of 'control_vehicles', 'control_wosac', 'control_agents' or 'control_mixed_play'. Got: {self.control_mode_str}"
            )
        if self.init_mode_str == "create_all_valid":
            self.init_mode = 0
        elif self.init_mode_str == "create_only_controlled":
            self.init_mode = 1
        else:
            raise ValueError(
                f"init_mode must be one of 'create_all_valid' or 'create_only_controlled'. Got: {self.init_mode_str}"
            )

        controller_options = "'static', 'policy', or 'replay'"
        if self.sdc_controller_str not in CONTROLLER_MAP:
            raise ValueError(f"sdc_controller must be one of {controller_options}. Got: {self.sdc_controller_str}")
        if self.non_sdc_controller_str not in CONTROLLER_MAP:
            raise ValueError(
                f"non_sdc_controller must be one of {controller_options}. Got: {self.non_sdc_controller_str}"
            )
        if self.non_vehicle_controller_str != "auto" and self.non_vehicle_controller_str not in CONTROLLER_MAP:
            raise ValueError(
                f"non_vehicle_controller must be 'auto' or one of {controller_options}. Got: {self.non_vehicle_controller_str}"
            )
        self.sdc_controller = CONTROLLER_MAP[self.sdc_controller_str]
        self.non_sdc_controller = CONTROLLER_MAP[self.non_sdc_controller_str]
        if self.non_vehicle_controller_str == "auto":
            self.non_vehicle_controller_str = self.non_sdc_controller_str
        self.non_vehicle_controller = CONTROLLER_MAP[self.non_vehicle_controller_str]

        if action_type == "discrete":
            if dynamics_model == "classic":
                self.single_action_space = gymnasium.spaces.MultiDiscrete(
                    [binding.NUM_ACCEL_BINS, binding.NUM_STEER_BINS]
                )
            elif dynamics_model == "delta_local":
                self.single_action_space = gymnasium.spaces.MultiDiscrete(
                    [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
                )
            else:
                raise ValueError(f"dynamics_model must be 'classic' or 'delta_local'. Got: {dynamics_model}")
        elif action_type == "continuous":
            self.single_action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        else:
            raise ValueError(f"action_space must be 'discrete' or 'continuous'. Got: {action_type}")

        self._action_type_flag = 0 if action_type == "discrete" else 1

        # Check if resources directory exists
        binary_path = f"{map_dir}/map_000.bin"
        if not os.path.exists(binary_path):
            raise FileNotFoundError(
                f"Required directory {binary_path} not found. Please ensure the Drive maps are downloaded and installed correctly per docs."
            )

        # Check maps availability
        available_maps = len([name for name in os.listdir(map_dir) if name.endswith(".bin")])
        if num_maps > available_maps:
            raise ValueError(
                f"num_maps ({num_maps}) exceeds available maps in directory ({available_maps}). Please reduce num_maps or add more maps to resources/drive/binaries."
            )

        # Iterate through all maps to count total agents that can be initialized for each map
        agent_offsets, map_ids, num_envs = binding.shared(
            seed=seed,
            map_dir=map_dir,
            num_agents=num_agents,
            num_maps=num_maps,
            init_mode=self.init_mode,
            control_mode=self.control_mode,
            sdc_controller=self.sdc_controller,
            non_sdc_controller=self.non_sdc_controller,
            non_vehicle_controller=self.non_vehicle_controller,
            init_steps=self.init_steps,
            goal_behavior=self.goal_behavior,
            goal_target_distance=self.goal_target_distance,
            max_controlled_agents=self.max_controlled_agents,
            spawn_agents=self.spawn_agents,
            goal_distance_min=self.goal_distance_min,
            goal_distance_max=self.goal_distance_max,
        )

        self.num_agents = agent_offsets[-1]
        self.agent_offsets = agent_offsets
        self.map_ids = map_ids
        self.num_envs = num_envs
        super().__init__(buf=buf)
        self.env_ids = []
        for i in range(num_envs):
            cur = agent_offsets[i]
            nxt = agent_offsets[i + 1]
            env_id = binding.env_init(
                self.observations[cur:nxt],
                self.actions[cur:nxt],
                self.rewards[cur:nxt],
                self.terminals[cur:nxt],
                self.truncations[cur:nxt],
                seed,
                action_type=self._action_type_flag,
                human_agent_idx=human_agent_idx,
                reward_vehicle_collision=reward_vehicle_collision,
                reward_offroad_collision=reward_offroad_collision,
                reward_goal=reward_goal,
                obs_partner_noise_pos=self.obs_partner_noise_pos,
                obs_partner_noise_speed=self.obs_partner_noise_speed,
                goal_radius=goal_radius,
                goal_behavior=self.goal_behavior,
                goal_target_distance=self.goal_target_distance,
                collision_behavior=self.collision_behavior,
                offroad_behavior=self.offroad_behavior,
                dt=dt,
                episode_length=(int(episode_length) if episode_length is not None else None),
                termination_mode=(int(self.termination_mode) if self.termination_mode is not None else 0),
                map_id=map_ids[i],
                max_agents=nxt - cur,
                ini_file=self.ini_file_path,
                init_steps=init_steps,
                init_mode=self.init_mode,
                control_mode=self.control_mode,
                sdc_controller=self.sdc_controller,
                non_sdc_controller=self.non_sdc_controller,
                non_vehicle_controller=self.non_vehicle_controller,
                map_dir=map_dir,
                max_controlled_agents=self.max_controlled_agents,
                render_mode=render_mode,
                lambda_value=lambda_value,
                fix_lambdas=self.fix_lambdas,
                fix_reward=self.fix_rewards,
                async_resets=self.async_resets,
                dynamics_model=self._dynamics_model_flag,
                spawn_agents=self.spawn_agents,
                goal_distance_min=self.goal_distance_min,
                goal_distance_max=self.goal_distance_max,
                target_speed=self.target_speed,
                target_speed_min=self.target_speed_min,
                target_speed_max=self.target_speed_max,
                randomize_target_speed=int(self.randomize_target_speed),
                speed_reward_weight=self.speed_reward_weight,
                speed_reward_sigma=self.speed_reward_sigma,
                accel_penalty=self.accel_penalty,
                terminate_on_failure=self.terminate_on_failure,
            )
            self.env_ids.append(env_id)

        # Approximation to check if we should ever resample or not
        self.needs_resampling = self.num_maps > (self.num_agents / 2)
        self._resample_count = 0
        self.seed = seed

        self.c_envs = binding.vectorize(*self.env_ids)

        # Per-agent lambda value for conditioning
        self.lambda_obs_idx = binding.LAMBDA_CONDITIONING_IDX
        self.reward_veh_obs_idx = binding.REWARD_COLLISION_IDX
        self.reward_offroad_obs_idx = binding.REWARD_OFFROAD_COLLISION_IDX
        self.reward_goal_obs_idx = binding.REWARD_GOAL_IDX

        # Per-agent lambda value for conditioning
        self.lambda_obs_idx = binding.LAMBDA_CONDITIONING_IDX
        self.reward_veh_obs_idx = binding.REWARD_COLLISION_IDX
        self.reward_offroad_obs_idx = binding.REWARD_OFFROAD_COLLISION_IDX
        self.reward_goal_obs_idx = binding.REWARD_GOAL_IDX

    def reset(self, seed=0):
        binding.vec_reset(self.c_envs, seed)
        self.tick = 0
        self.truncations[:] = 0
        return self.observations, []

    def resample_maps(self):
        """Resample environment maps."""
        self.tick = 0
        binding.vec_close(self.c_envs)
        resample_seed = self.seed + self._resample_count
        agent_offsets, map_ids, num_envs = binding.shared(
            seed=resample_seed,
            num_agents=self.num_agents,
            num_maps=self.num_maps,
            init_mode=self.init_mode,
            control_mode=self.control_mode,
            sdc_controller=self.sdc_controller,
            non_sdc_controller=self.non_sdc_controller,
            non_vehicle_controller=self.non_vehicle_controller,
            init_steps=self.init_steps,
            goal_behavior=self.goal_behavior,
            goal_target_distance=self.goal_target_distance,
            map_dir=self.map_dir,
            max_controlled_agents=self.max_controlled_agents,
            spawn_agents=self.spawn_agents,
            goal_distance_min=self.goal_distance_min,
            goal_distance_max=self.goal_distance_max,
        )
        self.agent_offsets = agent_offsets
        self.map_ids = map_ids
        self.num_envs = num_envs
        self.env_ids = []
        for i in range(num_envs):
            cur = agent_offsets[i]
            nxt = agent_offsets[i + 1]
            env_id = binding.env_init(
                self.observations[cur:nxt],
                self.actions[cur:nxt],
                self.rewards[cur:nxt],
                self.terminals[cur:nxt],
                self.truncations[cur:nxt],
                resample_seed,
                action_type=self._action_type_flag,
                human_agent_idx=self.human_agent_idx,
                reward_vehicle_collision=self.reward_vehicle_collision,
                reward_offroad_collision=self.reward_offroad_collision,
                reward_goal=self.reward_goal,
                goal_radius=self.goal_radius,
                goal_behavior=self.goal_behavior,
                goal_target_distance=self.goal_target_distance,
                collision_behavior=self.collision_behavior,
                offroad_behavior=self.offroad_behavior,
                dt=self.dt,
                episode_length=(int(self.episode_length) if self.episode_length is not None else None),
                map_id=map_ids[i],
                max_agents=nxt - cur,
                ini_file=self.ini_file_path,
                init_steps=self.init_steps,
                init_mode=self.init_mode,
                control_mode=self.control_mode,
                sdc_controller=self.sdc_controller,
                non_sdc_controller=self.non_sdc_controller,
                non_vehicle_controller=self.non_vehicle_controller,
                map_dir=self.map_dir,
                termination_mode=(int(self.termination_mode) if self.termination_mode is not None else 0),
                max_controlled_agents=self.max_controlled_agents,
                render_mode=self.render_mode,
                lambda_value=self.lambda_value,
                fix_rewards=int(self.fix_rewards),
                fix_lambdas=int(self.fix_lambdas),
                dynamics_model=self._dynamics_model_flag,
                obs_partner_noise_pos=self.obs_partner_noise_pos,
                obs_partner_noise_speed=self.obs_partner_noise_speed,
                async_resets=int(self.async_resets),
                spawn_agents=self.spawn_agents,
                goal_distance_min=self.goal_distance_min,
                goal_distance_max=self.goal_distance_max,
                target_speed=self.target_speed,
                target_speed_min=self.target_speed_min,
                target_speed_max=self.target_speed_max,
                randomize_target_speed=int(self.randomize_target_speed),
                speed_reward_weight=self.speed_reward_weight,
                speed_reward_sigma=self.speed_reward_sigma,
                accel_penalty=self.accel_penalty,
                terminate_on_failure=self.terminate_on_failure,
            )
            self.env_ids.append(env_id)
        self.c_envs = binding.vectorize(*self.env_ids)
        self._resample_count += 1

        binding.vec_reset(self.c_envs, resample_seed)
        self.truncations[:] = 1
        self.terminals[:] = 1

    def set_episode_length(self, length: int) -> None:
        """Change the cap on the live simulators. The current episode keeps going."""
        length = int(length)
        if length <= 0:
            raise ValueError("episode_length must be > 0")
        self.episode_length = length
        binding.vec_set_episode_length(self.c_envs, length)

    def step(self, actions, per_env_logs=False):
        self.terminals[:] = 0
        self.truncations[:] = 0
        self.actions[:] = actions
        binding.vec_step(self.c_envs)

        self.tick += 1
        info = []
        if self.tick % self.report_interval == 0:
            if per_env_logs:  # Get the stats for every separate env
                logs = self.get_env_logs()
                if any(logs):
                    info = logs
            else:  # Default: Aggregate across vectorized envs
                log = binding.vec_log(self.c_envs, self.num_agents)
                if log:
                    info.append(log)

        if self.needs_resampling:
            if self.tick > 0 and self.resample_frequency > 0 and self.tick % self.resample_frequency == 0:
                # Resample batch of scenes used for training
                self.resample_maps()

        return (self.observations, self.rewards, self.terminals, self.truncations, info)

    def get_global_agent_state(self):
        """Get current global state of all active agents.

        Returns:
            dict with keys 'x', 'y', 'z', 'heading', 'id', 'length', 'width' containing numpy arrays
            of shape (num_active_agents,)
        """
        num_agents = self.num_agents

        states = {
            "x": np.zeros(num_agents, dtype=np.float32),
            "y": np.zeros(num_agents, dtype=np.float32),
            "z": np.zeros(num_agents, dtype=np.float32),
            "heading": np.zeros(num_agents, dtype=np.float32),
            "id": np.zeros(num_agents, dtype=np.int32),
            "length": np.zeros(num_agents, dtype=np.float32),
            "width": np.zeros(num_agents, dtype=np.float32),
        }

        binding.vec_get_global_agent_state(
            self.c_envs,
            states["x"],
            states["y"],
            states["z"],
            states["heading"],
            states["id"],
            states["length"],
            states["width"],
        )

        return states

    def get_ground_truth_trajectories(self):
        """Get ground truth trajectories for all active agents.

        Returns:
            dict with keys 'x', 'y', 'z', 'heading', 'valid', 'id', 'scenario_id' containing numpy arrays.
        """
        num_agents = self.num_agents

        trajectories = {
            "x": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "y": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "z": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "valid": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.int32),
            "id": np.zeros(num_agents, dtype=np.int32),
            "is_vehicle": np.zeros(num_agents, dtype=bool),
            "is_track_to_predict": np.zeros(num_agents, dtype=bool),
            "scenario_id": np.zeros(num_agents, dtype="S16"),
        }

        binding.vec_get_global_ground_truth_trajectories(
            self.c_envs,
            trajectories["x"],
            trajectories["y"],
            trajectories["z"],
            trajectories["heading"],
            trajectories["valid"],
            trajectories["id"],
            trajectories["is_vehicle"],
            trajectories["is_track_to_predict"],
            trajectories["scenario_id"],
        )

        for key in trajectories:
            trajectories[key] = trajectories[key][:, None]

        trajectories["scenario_id"] = trajectories["scenario_id"].astype(str)

        return trajectories

    def _hash_pair(self, obs, act):
        return hash((obs.round(3).tobytes(), act.round(2).tobytes()))

    def _init_regularization_strategy(self, device="cuda"):
        bc_anchor = None
        data = {}

        if self.reg_mode == RegMode.KL_ANCHOR:
            try:
                from examples.train_bc_policy import BCPolicy, load_bc_policy
            except ImportError as exc:
                # lambda 0 does not use the anchor. A missing BC module should
                # not block the default classic Waymo run.
                if self.dynamics_model == "classic" and float(self.lambda_value) == 0.0:
                    print(
                        "lambda is 0.0 and the BC anchor module is unavailable, "
                        f"so KL regularization is off. ({exc})"
                    )
                    return None, data
                raise

            if self.dynamics_model == "delta_local":
                output_sizes = [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
            elif self.dynamics_model == "classic":
                output_sizes = [binding.NUM_ACCEL_BINS, binding.NUM_STEER_BINS]
            else:
                output_sizes = [self.single_action_space.nvec[0]]

            if not self.anchor_cpt_path:
                if self.dynamics_model == "classic" and float(self.lambda_value) == 0.0:
                    print("lambda is 0.0 and no anchor checkpoint is set, so KL regularization is off.")
                    return None, data
                raise FileNotFoundError("anchor_cpt_path is not set")

            try:
                bc_anchor, metrics = load_bc_policy(
                    checkpoint_path=self.anchor_cpt_path,
                    obs_dim=self.num_obs,
                    input_size=128,
                    max_partner_objects=self.max_partner_objects,
                    partner_features=self.partner_features,
                    max_road_objects=self.max_road_objects,
                    road_features=self.road_features,
                    ego_dim=self.ego_features,
                    hidden_size=512,
                    output_sizes=output_sizes,
                    device=device,
                )
            except (RuntimeError, FileNotFoundError) as exc:
                # The checked-in anchor is a delta-local policy. At lambda 0 the
                # KL term is zero, so a head mismatch should not block training.
                if self.dynamics_model == "classic" and float(self.lambda_value) == 0.0:
                    print(
                        "lambda is 0.0 and the saved anchor does not match the "
                        f"accel/steer heads, so KL regularization is off. ({exc})"
                    )
                    return None, data
                raise

            # Open-loop checkpoint metrics
            if metrics:
                data.update({"anchor/" + k: v for k, v in metrics.items()})

        elif self.reg_mode == RegMode.LOG_PROB_DIRECT:
            total_samples, unique_samples = self._prepare_human_data()
            data["data/total_human_samples"] = total_samples
            data["data/unique_human_samples"] = unique_samples
            data["data/perc_unique_human_samples"] = (unique_samples / total_samples) * 100
            print(f"Prepared {total_samples} human demonstrations ({unique_samples} unique)")

        return bc_anchor, data

    def _prepare_human_data(self, max_samples=16_384):
        """Prepare human demonstrations."""
        trajectory_length = 91

        if self.dynamics_model == "delta_local":
            discrete_action_dim = 3
        elif self.dynamics_model == "classic":
            discrete_action_dim = 2
        else:
            discrete_action_dim = 1

        expert_actions_discrete = np.full(
            (trajectory_length, self.num_agents, discrete_action_dim), -1.0, dtype=np.float32
        )
        expert_observations_full = np.full((trajectory_length, self.num_agents, self.num_obs), -1.0, dtype=np.float32)

        binding.vec_collect_expert_data(self.c_envs, expert_actions_discrete, expert_observations_full)

        if np.all(expert_actions_discrete == -1):
            raise ValueError("No valid human demonstrations could be collected. Please check the data format.")

        if discrete_action_dim > 1:
            invalid_action_mask = np.any(expert_actions_discrete == -1.0, axis=-1)
        else:
            invalid_action_mask = (expert_actions_discrete == -1.0).squeeze(-1)

        self.expert_actions_discrete = torch.Tensor(expert_actions_discrete[~invalid_action_mask])
        self.expert_observations_full = torch.Tensor(expert_observations_full[~invalid_action_mask])

        # Count unique number of (observation, action) pairs. This gives
        # an idea of the diversity and coverage of the human demonstrations.
        obs_np = self.expert_observations_full.numpy()
        act_np = self.expert_actions_discrete.numpy()
        self.total_unique_samples = len({self._hash_pair(obs_np[i], act_np[i]) for i in range(len(obs_np))})
        self.total_num_samples = self.expert_actions_discrete.shape[0]
        print("trajectory_length:", trajectory_length)
        print("num_agents:", self.num_agents)
        print("num_obs:", self.num_obs)
        print("ego_features:", self.ego_features)
        print("expected buffer floats:", trajectory_length * self.num_agents * self.num_obs)
        print("expert_obs shape:", expert_observations_full.shape, "nbytes:", expert_observations_full.nbytes)

        return self.total_num_samples, self.total_unique_samples

    def sample_human_demonstrations(self, batch_size=512):
        # get random indices between min and max
        rand_idx = torch.randint(0, self.total_num_samples - 1, (batch_size,))
        return (
            self.expert_actions_discrete[rand_idx],
            self.expert_observations_full[rand_idx],
        )

    def get_road_edge_polylines(self):
        """Get road edge polylines for all scenarios.

        Returns:
            dict with keys 'x', 'y', 'lengths', 'scenario_id' containing numpy arrays.
            x, y are flattened point coordinates; lengths indicates points per polyline.
        """
        num_polylines, total_points = binding.vec_get_road_edge_counts(self.c_envs)

        polylines = {
            "x": np.zeros(total_points, dtype=np.float32),
            "y": np.zeros(total_points, dtype=np.float32),
            "lengths": np.zeros(num_polylines, dtype=np.int32),
            "scenario_id": np.zeros(num_polylines, dtype="S16"),
        }

        binding.vec_get_road_edge_polylines(
            self.c_envs,
            polylines["x"],
            polylines["y"],
            polylines["lengths"],
            polylines["scenario_id"],
        )

        polylines["scenario_id"] = polylines["scenario_id"].astype(str)

        return polylines

    def stop_recorder(self, env_idx: int = 0):
        """Stop the ffmpeg recorder for the given env (flush video, no new recorder)."""
        binding.vec_stop_recorder(self.c_envs, env_idx)

    def render(self, view_mode: RenderView = RenderView.FULL_SIM_STATE, draw_traces: bool = True, env_idx: int = 0):
        binding.vec_render(self.c_envs, int(view_mode), draw_traces, env_idx)

    def close(self):
        binding.vec_close(self.c_envs)

    def env_log(self, env_idx):
        """Get log statistics for a single environment."""
        num_agents = self.agent_offsets[env_idx + 1] - self.agent_offsets[env_idx]
        return binding.env_log(self.env_ids[env_idx], num_agents)

    def get_env_logs(self):
        """Get log statistics for all environments (unaggregated)."""
        return [self.env_log(i) for i in range(self.num_envs)]

    @property
    def scenario_ids(self) -> list[str]:
        """Return scenario ID string for each env, stripping null padding."""
        return [s.rstrip("\x00") for s in binding.vec_get_scenario_ids(self.c_envs)]


def infer_human_actions(obj):
    """Infer expert actions with the simulator bicycle and delta-local displacements.

    Acceleration and steering are the clipped inverse of utils.dynamics,
    on the same wheelbase as bicycle_integrate (0.6 * length, at least 1 m).
    The command is limited to ±16 m/s² and ±0.70 rad.

    Returns:
        (expert_acceleration, expert_steering,
         expert_delta_x, expert_delta_y, expert_delta_yaw)
        Each is a list of length trajectory_length (91).
        -1.0 is the placeholder for invalid timesteps (accel/steering).
        0.0 is used for invalid delta timesteps.
    """
    from utils.dynamics import LIMITS, inverse_action, simulator_wheelbase

    trajectory_length = 91

    expert_acceleration = []
    expert_steering = []
    expert_delta_x = []
    expert_delta_y = []
    expert_delta_yaw = []

    positions = obj.get("position", [])
    velocities = obj.get("velocity", [])
    headings = obj.get("heading", [])
    valids = obj.get("valid", [])

    if len(positions) < 2 or len(velocities) < 2 or len(headings) < 2:
        return (
            [-1.0] * trajectory_length,
            [-1.0] * trajectory_length,
            [0.0] * trajectory_length,
            [0.0] * trajectory_length,
            [0.0] * trajectory_length,
        )

    vehicle_length = obj.get("length", 4.5)
    wheelbase = simulator_wheelbase(vehicle_length)

    for t in range(trajectory_length):
        # Check validity for both current and next timestep
        valid_pair = (
            t < len(positions)
            and t < len(velocities)
            and t < len(headings)
            and t < len(valids)
            and valids[t]
            and t + 1 < len(positions)
            and t + 1 < len(velocities)
            and t + 1 < len(headings)
            and t + 1 < len(valids)
            and valids[t + 1]
        )

        if not valid_pair:
            expert_acceleration.append(-1.0)
            expert_steering.append(-1.0)
            expert_delta_x.append(0.0)
            expert_delta_y.append(0.0)
            expert_delta_yaw.append(0.0)
            continue

        # Current and next state
        pos_t = positions[t]
        pos_t1 = positions[t + 1]
        vel_t = velocities[t]
        vel_t1 = velocities[t + 1]
        heading_t = headings[t]
        heading_t1 = headings[t + 1]

        heading_diff = heading_t1 - heading_t
        while heading_diff > math.pi:
            heading_diff -= 2 * math.pi
        while heading_diff < -math.pi:
            heading_diff += 2 * math.pi

        acceleration, steering = inverse_action(
            float(heading_t),
            float(vel_t.get("x", 0.0)),
            float(vel_t.get("y", 0.0)),
            float(heading_t1),
            float(vel_t1.get("x", 0.0)),
            float(vel_t1.get("y", 0.0)),
            wheelbase,
            LIMITS,
        )

        expert_acceleration.append(acceleration)
        expert_steering.append(steering)

        # Delta-local: (dx, dy, dyaw) in agent's local frame
        global_dx = pos_t1.get("x", 0.0) - pos_t.get("x", 0.0)
        global_dy = pos_t1.get("y", 0.0) - pos_t.get("y", 0.0)

        # Rotate global displacement into agent's local frame at time t
        cos_h = math.cos(heading_t)
        sin_h = math.sin(heading_t)
        local_dx = cos_h * global_dx + sin_h * global_dy
        local_dy = -sin_h * global_dx + cos_h * global_dy

        # Clip to bounds
        local_dx = max(-6.0, min(6.0, local_dx))
        local_dy = max(-6.0, min(6.0, local_dy))

        expert_delta_x.append(local_dx)
        expert_delta_y.append(local_dy)
        expert_delta_yaw.append(heading_diff)  # already wrapped above

    # Pad/truncate to exact trajectory_length
    for arr, pad_val in [
        (expert_acceleration, -1.0),
        (expert_steering, -1.0),
        (expert_delta_x, 0.0),
        (expert_delta_y, 0.0),
        (expert_delta_yaw, 0.0),
    ]:
        while len(arr) < trajectory_length:
            arr.append(pad_val)

    expert_acceleration = expert_acceleration[:trajectory_length]
    expert_steering = expert_steering[:trajectory_length]
    expert_delta_x = expert_delta_x[:trajectory_length]
    expert_delta_y = expert_delta_y[:trajectory_length]
    expert_delta_yaw = expert_delta_yaw[:trajectory_length]

    return expert_acceleration, expert_steering, expert_delta_x, expert_delta_y, expert_delta_yaw


def calculate_area(p1, p2, p3):
    # Calculate the area of the triangle using the determinant method
    return 0.5 * abs((p1["x"] - p3["x"]) * (p2["y"] - p1["y"]) - (p1["x"] - p2["x"]) * (p3["y"] - p1["y"]))


def dist(a, b):
    dx = a["x"] - b["x"]
    dy = a["y"] - b["y"]
    return dx * dx + dy * dy


def simplify_polyline(geometry, polyline_reduction_threshold, max_segment_length):
    """Simplify the given polyline using a method inspired by Visvalingham-Whyatt, optimized for Python."""
    num_points = len(geometry)
    if num_points < 3:
        return geometry  # Not enough points to simplify

    skip = [False] * num_points
    skip_changed = True

    while skip_changed:
        skip_changed = False
        k = 0
        while k < num_points - 1:
            k_1 = k + 1
            while k_1 < num_points - 1 and skip[k_1]:
                k_1 += 1
            if k_1 >= num_points - 1:
                break

            k_2 = k_1 + 1
            while k_2 < num_points and skip[k_2]:
                k_2 += 1
            if k_2 >= num_points:
                break

            point1 = geometry[k]
            point2 = geometry[k_1]
            point3 = geometry[k_2]
            area = calculate_area(point1, point2, point3)
            if area < polyline_reduction_threshold and dist(point1, point3) <= max_segment_length:
                skip[k_1] = True
                skip_changed = True
                k = k_2
            else:
                k = k_1

    return [geometry[i] for i in range(num_points) if not skip[i]]


def save_map_binary(map_data, output_file, unique_map_id):
    trajectory_length = 91
    """Saves map data in a binary format readable by C"""
    with open(output_file, "wb") as f:
        # Get metadata
        metadata = map_data.get("metadata", {})
        sdc_track_index = metadata.get("sdc_track_index", -1)  # -1 as default if not found
        tracks_to_predict = metadata.get("tracks_to_predict", [])

        # Write original scenario_id with fallback to placeholder
        scenario_id = map_data.get("scenario_id", f"map_{unique_map_id:03d}")
        f.write(struct.pack("16s", scenario_id.encode("utf-8")))

        # Write sdc_track_index
        f.write(struct.pack("i", sdc_track_index))

        # Write tracks_to_predict info (indices only)
        f.write(struct.pack("i", len(tracks_to_predict)))
        for track in tracks_to_predict:
            track_index = track.get("track_index", -1)
            f.write(struct.pack("i", track_index))

        # Count total entities
        num_objects = len(map_data.get("objects", []))
        num_roads = len(map_data.get("roads", []))
        # num_entities = num_objects + num_roads
        f.write(struct.pack("i", num_objects))
        f.write(struct.pack("i", num_roads))
        # f.write(struct.pack('i', num_entities))
        # Write objects
        for obj in map_data.get("objects", []):
            # Write unique map id
            f.write(struct.pack("i", unique_map_id))

            # Write base entity data
            obj_type = obj.get("type", 1)
            if obj_type == "vehicle":
                obj_type = 1
            elif obj_type == "pedestrian":
                obj_type = 2
            elif obj_type == "cyclist":
                obj_type = 3
            f.write(struct.pack("i", obj_type))  # type
            f.write(struct.pack("i", obj.get("id", 0)))  # id
            f.write(struct.pack("i", trajectory_length))  # array_size
            # Write position arrays
            positions = obj.get("position", [])
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("x", 0.0))))
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("y", 0.0))))
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("z", 0.0))))

            # Write velocity arrays
            velocities = obj.get("velocity", [])
            for arr, key in [(velocities, "x"), (velocities, "y"), (velocities, "z")]:
                for i in range(trajectory_length):
                    vel = arr[i] if i < len(arr) else {"x": 0.0, "y": 0.0, "z": 0.0}
                    f.write(struct.pack("f", float(vel.get(key, 0.0))))

            # Write heading and valid arrays
            headings = obj.get("heading", [])
            f.write(
                struct.pack(
                    f"{trajectory_length}f",
                    *[float(headings[i]) if i < len(headings) else 0.0 for i in range(trajectory_length)],
                )
            )

            valids = obj.get("valid", [])
            f.write(
                struct.pack(
                    f"{trajectory_length}i",
                    *[int(valids[i]) if i < len(valids) else 0 for i in range(trajectory_length)],
                )
            )

            # Infer and write human actions
            if obj_type in [1, 2, 3]:
                human_accel, human_steering, human_dx, human_dy, human_dyaw = infer_human_actions(obj)
                f.write(struct.pack(f"{trajectory_length}f", *human_accel))
                f.write(struct.pack(f"{trajectory_length}f", *human_steering))
                f.write(struct.pack(f"{trajectory_length}f", *human_dx))
                f.write(struct.pack(f"{trajectory_length}f", *human_dy))
                f.write(struct.pack(f"{trajectory_length}f", *human_dyaw))
            else:
                # accel, steering, delta_x, delta_y, delta_yaw
                for _ in range(5):
                    f.write(struct.pack(f"{trajectory_length}f", *[0.0] * trajectory_length))

            # Write scalar fields
            f.write(struct.pack("f", float(obj.get("width", 0.0))))
            f.write(struct.pack("f", float(obj.get("length", 0.0))))
            f.write(struct.pack("f", float(obj.get("height", 0.0))))
            goal_pos = obj.get("goalPosition", {"x": 0, "y": 0, "z": 0})  # Get goalPosition object with default
            f.write(struct.pack("f", float(goal_pos.get("x", 0.0))))  # Get x value
            f.write(struct.pack("f", float(goal_pos.get("y", 0.0))))  # Get y value
            f.write(struct.pack("f", float(goal_pos.get("z", 0.0))))  # Get z value
            f.write(struct.pack("i", obj.get("mark_as_expert", 0)))

        # Write roads
        for idx, road in enumerate(map_data.get("roads", [])):
            f.write(struct.pack("i", unique_map_id))

            geometry = road.get("geometry", [])
            road_type = road.get("map_element_id", 0)
            road_type_word = road.get("type", 0)
            if road_type_word == "lane":
                road_type = 2
            elif road_type_word == "road_edge":
                road_type = 15
            # breakpoint()
            if len(geometry) > 10 and road_type <= 16:
                geometry = simplify_polyline(geometry, 0.1, 250)
            size = len(geometry)
            # breakpoint()
            if road_type >= 0 and road_type <= 3:
                road_type = 4
            elif road_type >= 5 and road_type <= 13:
                road_type = 5
            elif road_type >= 14 and road_type <= 16:
                road_type = 6
            elif road_type == 17:
                road_type = 7
            elif road_type == 18:
                road_type = 8
            elif road_type == 19:
                road_type = 9
            elif road_type == 20:
                road_type = 10
            # Write base entity data
            f.write(struct.pack("i", road_type))  # type
            f.write(struct.pack("i", road.get("id", 0)))  # id
            f.write(struct.pack("i", size))  # array_size

            # Write position arrays
            for coord in ["x", "y", "z"]:
                for point in geometry:
                    f.write(struct.pack("f", float(point.get(coord, 0.0))))

            # Write scalar fields
            f.write(struct.pack("f", float(road.get("width", 0.0))))
            f.write(struct.pack("f", float(road.get("length", 0.0))))
            f.write(struct.pack("f", float(road.get("height", 0.0))))
            goal_pos = road.get("goalPosition", {"x": 0, "y": 0, "z": 0})  # Get goalPosition object with default
            f.write(struct.pack("f", float(goal_pos.get("x", 0.0))))  # Get x value
            f.write(struct.pack("f", float(goal_pos.get("y", 0.0))))  # Get y value
            f.write(struct.pack("f", float(goal_pos.get("z", 0.0))))  # Get z value
            f.write(struct.pack("i", road.get("mark_as_expert", 0)))


def _collect_stats_single_map(args):
    i, map_path = args
    dx_vals, dy_vals, dyaw_vals = [], [], []
    try:
        with open(map_path, "r") as f:
            map_data = json.load(f)
        for obj in map_data.get("objects", []):
            _, _, dx, dy, dyaw = infer_human_actions(obj)
            dx_vals.extend([v for v in dx if v != 0.0])
            dy_vals.extend([v for v in dy if v != 0.0])
            dyaw_vals.extend([v for v in dyaw if v != 0.0])
    except Exception as e:
        print(f"Error processing {map_path}: {e}")
    return dx_vals, dy_vals, dyaw_vals


def analyze_action_space(
    data_folder="data/processed/training",
    max_maps=1000,
    num_workers=None,
):
    from pathlib import Path

    if num_workers is None:
        num_workers = cpu_count()

    data_dir = Path(data_folder)
    json_files = sorted(data_dir.glob("*.json"))[:max_maps]
    tasks = [(i, map_path) for i, map_path in enumerate(json_files)]

    all_dx, all_dy, all_dyaw = [], [], []
    with Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_collect_stats_single_map, tasks), total=len(tasks), desc="Analyzing actions", unit="map")
        )
    for dx, dy, dyaw in results:
        all_dx.extend(dx)
        all_dy.extend(dy)
        all_dyaw.extend(dyaw)

    print(f"\nAnalyzed {len(all_dx):,} valid action timesteps across {len(json_files)} maps\n")

    configs = [
        ("dx", all_dx, (-3.0, 3.0), "DELTA_MAX_DX = 3.0"),
        ("dy", all_dy, (-0.1, 0.1), "DELTA_MAX_DY = 0.1"),
        ("dyaw", all_dyaw, (-math.pi / 6, math.pi / 6), "DELTA_MAX_DYAW = π/6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Human Action Distributions", fontsize=14, fontweight="bold")

    for ax, (name, arr, bounds, bound_label) in zip(axes, configs):
        arr = np.array(arr)
        p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)

        ax.hist(arr, bins=200, color="steelblue", alpha=0.7, density=True)
        ax.axvline(bounds[0], color="red", linestyle="--", linewidth=1.5, label=f"bound: {bound_label}")
        ax.axvline(bounds[1], color="red", linestyle="--", linewidth=1.5)
        ax.axvline(p1, color="orange", linestyle=":", linewidth=1.2, label=f"p1={p1:.3f}")
        ax.axvline(p99, color="orange", linestyle=":", linewidth=1.2, label=f"p99={p99:.3f}")

        ax.set_title(name)
        ax.set_xlabel("value")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

        print(f"{name}: p1={p1:.4f}, p99={p99:.4f}, min={arr.min():.4f}, max={arr.max():.4f}, std={arr.std():.4f}")

    plt.tight_layout()
    plt.savefig("action_distributions.png", dpi=150, bbox_inches="tight")
    print("\nSaved action_distributions.png")

    print("\nOutlier analysis (before clipping):")
    for name, arr, bounds in [("dx", all_dx, 3.0), ("dy", all_dy, 0.1), ("dyaw", all_dyaw, math.pi / 6)]:
        arr = np.array(arr)
        n_total = len(arr)
        n_outliers = np.sum(np.abs(arr) > bounds)
        n_at_clip = np.sum(np.abs(arr) >= 6.0)  # old clipping artifacts
        print(
            f"  {name}: {n_outliers:,} / {n_total:,} outside ±{bounds} ({100 * n_outliers / n_total:.2f}%)"
            f" | {n_at_clip:,} at old ±6.0 clip boundary ({100 * n_at_clip / n_total:.3f}%)"
        )

    for name, arr, bounds in [("dyaw", all_dyaw, b) for b in [0.4, 0.5, 0.6]]:
        arr = np.array(arr)
        n_outliers = np.sum(np.abs(arr) > bounds)
        print(f"  dyaw outside ±{bounds}: {n_outliers:,} / {len(arr):,} ({100 * n_outliers / len(arr):.2f}%)")


def load_map(map_name, unique_map_id, binary_output=None):
    """Loads a JSON map and optionally saves it as binary"""
    with open(map_name, "r") as f:
        map_data = json.load(f)

    if binary_output:
        save_map_binary(map_data, binary_output, unique_map_id)


def _process_single_map(args):
    """Worker function to process a single map file"""
    i, map_path, binary_path = args
    try:
        load_map(str(map_path), i, str(binary_path))
        return (i, map_path.name, True, None)
    except Exception as e:
        return (i, map_path.name, False, str(e))


def process_all_maps(
    data_folder="data/processed/training",
    max_maps=50_000,
    num_workers=None,
):
    """Process all maps and save them as binaries using multiprocessing

    Args:
        data_folder: Path to the folder containing JSON map files
        max_maps: Maximum number of maps to process
        num_workers: Number of parallel workers (defaults to cpu_count())
    """
    from pathlib import Path

    if num_workers is None:
        num_workers = cpu_count()

    # Path to the training data
    data_dir = Path(data_folder)
    dataset_name = data_dir.name

    # Create the binaries directory if it doesn't exist
    binary_dir = Path(f"resources/drive/binaries/{dataset_name}")
    binary_dir.mkdir(parents=True, exist_ok=True)

    # Get all JSON files in the training directory
    json_files = sorted(data_dir.glob("*.json"))

    # Prepare arguments for parallel processing
    tasks = []
    for i, map_path in enumerate(json_files[:max_maps]):
        binary_file = f"map_{i:03d}.bin"
        binary_path = binary_dir / binary_file
        tasks.append((i, map_path, binary_path))

    # Process maps in parallel with progress bar
    with Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_process_single_map, tasks), total=len(tasks), desc="Processing maps", unit="map")
        )

    # Collect statistics
    successful = sum(1 for _, _, success, _ in results if success)
    failed = sum(1 for _, _, success, _ in results if not success)

    if failed > 0:
        print(f"\nFailed {failed}/{len(results)} files:")
        for i, name, success, error in results:
            if not success:
                print(f"  {name}: {error}")


def test_performance(timeout=10, atn_cache=12, num_agents=12):
    import time

    env = Drive(
        num_agents=num_agents,
        num_maps=1,
        control_mode="control_vehicles",
        init_mode="create_all_valid",
        map_dir="resources/drive/binaries/interactive_data_training_100",
        init_steps=0,
        episode_length=91,
        fix_lambdas=True,
        fix_rewards=False,
        lambda_value=0.0,
    )

    env.reset()

    tick = 0
    actions = np.stack(
        [np.random.randint(0, space.n + 1, (atn_cache, num_agents)) for space in env.single_action_space], axis=-1
    )

    start = time.time()
    while time.time() - start < timeout:
        atn = actions[tick % atn_cache]
        obs, rewards, terminals, truncated, info_list = env.step(atn)
        # print(obs[:, 0])
        # print(obs[:, 1])
        # print(obs[:, 2])
        # print(obs[:, 3])
        tick += 1
        # print(tick)

        if tick > 4:
            break

    print(f"SPS: {num_agents * tick / (time.time() - start)}")

    env.close()


if __name__ == "__main__":
    # analyze_action_space(data_folder="data/processed/training_50k", max_maps=10000)
    # test_performance()
    # Process the train dataset
    process_all_maps(data_folder="data/processed/training")