#!/usr/bin/env python3
"""PufferDrive schema and final resolved-config checker tests.

Run: python -m unittest tests.unit_tests.test_config_schema
"""

import os
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pufferlib
from pufferlib.config_schema import (
    ActionType,
    Controller,
    ControlMode,
    DynamicsModel,
    GoalRegen,
    GoalSource,
    InfractionBehavior,
    InitMode,
    NonVehicleController,
    SimulationMode,
    normalize_puffer_drive_config,
    validate_puffer_drive_config,
)
from pufferlib.ocean.drive import binding
from pufferlib.ocean.evaluation_utils import evaluation_utils as drive_benchmark
from pufferlib.pufferl import load_config


def _screaming_snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


# Enum classes checked against binding, and how to turn a member's Python
# name into the suffix of its C constant. Every class defaults to its member
# name verbatim; ControlMode's members stutter the group name in Python
# (control_vehicles, not vehicles) so the leading "control_" is stripped
# before joining, matching drive.h's CONTROL_MODE_VEHICLES etc.
_DRIFT_CHECKED_ENUMS = [
    (SimulationMode, lambda member: member.name),
    (ActionType, lambda member: member.name),
    (DynamicsModel, lambda member: member.name),
    (InfractionBehavior, lambda member: member.name),
    (ControlMode, lambda member: member.name.removeprefix("control_")),
    (Controller, lambda member: member.name),
    (InitMode, lambda member: member.name),
    (GoalRegen, lambda member: member.name),
    (GoalSource, lambda member: member.name),
]


class TestConfigSchema(unittest.TestCase):
    @patch("sys.argv", ["pufferl.py"])
    def test_valid_config_loads_with_plain_strings(self):
        """Final validation must not change the plain-dict contract: enum
        fields come back as their string names, not Enum members."""
        args = load_config("puffer_drive")
        self.assertIsNone(validate_puffer_drive_config(args, "test"))
        self.assertIsInstance(args["env"]["collision_behavior"], str)
        self.assertIn(args["env"]["collision_behavior"], ("ignore", "stop", "remove"))
        self.assertIsInstance(args["env"]["control_mode"], str)
        for field_name in (
            "use_map_cache",
            "preload_map_cache",
            "use_neighbor_cache",
            "termination_mode",
            "terminate_on_goal",
        ):
            self.assertIsInstance(args["env"][field_name], bool)

    @patch("sys.argv", ["pufferl.py", "env.use_map_cache=false"])
    def test_boolean_cli_overrides_load(self):
        args = load_config("puffer_drive")

        self.assertIs(args["env"]["use_map_cache"], False)

    @patch("sys.argv", ["pufferl.py"])
    def test_legacy_zero_or_one_values_normalize_to_booleans(self):
        args = load_config("puffer_drive")
        args["env"].update(
            {
                "use_map_cache": 1,
                "preload_map_cache": 0,
                "use_neighbor_cache": 0,
                "termination_mode": 1,
                "terminate_on_goal": 0,
            }
        )

        normalized = normalize_puffer_drive_config(args, "test")

        self.assertIs(normalized["env"]["use_map_cache"], True)
        self.assertIs(normalized["env"]["preload_map_cache"], False)
        self.assertIs(normalized["env"]["use_neighbor_cache"], False)
        self.assertIs(normalized["env"]["termination_mode"], True)
        self.assertIs(normalized["env"]["terminate_on_goal"], False)

    @patch("sys.argv", ["pufferl.py"])
    def test_training_evaluation_benchmarks_accepts_comma_separated_string(self):
        args = load_config("puffer_drive")
        args["train"]["evaluation_interval_epochs"] = 1
        args["train"]["evaluation_benchmarks"] = "carla_fast,womd_single"

        normalized = normalize_puffer_drive_config(args, "test")
        self.assertIsNone(validate_puffer_drive_config(normalized, "test"))
        self.assertTrue(drive_benchmark.validate_training_evaluation_config(normalized))

    @patch("sys.argv", ["pufferl.py"])
    def test_training_evaluation_benchmarks_rejects_list(self):
        args = load_config("puffer_drive")
        args["train"]["evaluation_interval_epochs"] = 1
        args["train"]["evaluation_benchmarks"] = ["carla_fast", "womd_single"]

        with self.assertRaisesRegex(pufferlib.APIUsageError, "evaluation_benchmarks"):
            normalize_puffer_drive_config(args, "test")
        with self.assertRaisesRegex(pufferlib.APIUsageError, "evaluation_benchmarks"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py", "env.collision_behavior=sotp"])
    def test_enum_typo_fails_at_load(self):
        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            r"at env\.collision_behavior while loading: Invalid value 'sotp'",
        ):
            load_config("puffer_drive")

    @patch("sys.argv", ["pufferl.py", "env.num_agents=lots"])
    def test_wrong_type_fails_at_load(self):
        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            r"at env\.num_agents while loading: Value 'lots'",
        ):
            load_config("puffer_drive")

    @patch("sys.argv", ["pufferl.py", "+env.collission_behavior=stop"])
    def test_unknown_env_key_fails_at_load(self):
        """Keys force-added with + that the schema doesn't declare are
        rejected as soon as Hydra composition finishes."""
        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            r"at env\.collission_behavior while loading: Key 'collission_behavior'",
        ):
            load_config("puffer_drive")

    @patch("sys.argv", ["pufferl.py", "env.collision_behavior=1"])
    def test_enum_accepts_c_int_value(self):
        args = load_config("puffer_drive")
        self.assertEqual(args["env"]["collision_behavior"], "stop")

    def test_schema_enums_match_binding_constants(self):
        """drive.h #defines are the source of truth for the ints. Naming
        convention (see config_schema.py docstring): every C constant is
        `<ENUM_CLASS_SCREAMING_SNAKE>_<MEMBER_UPPER>`. This walks every enum
        class instead of hand-picking members, so an enum added to
        config_schema.py without a matching binding constant — or with a
        mismatched value — fails here without needing a new assert line."""
        for enum_cls, member_suffix in _DRIFT_CHECKED_ENUMS:
            group = _screaming_snake(enum_cls.__name__)
            for member in enum_cls:
                const_name = f"{group}_{member_suffix(member).upper()}"
                self.assertTrue(
                    hasattr(binding, const_name),
                    f"binding.{const_name} not found for {enum_cls.__name__}.{member.name} "
                    "-- was the C #define renamed without updating config_schema.py, "
                    "or is it missing from env_binding.h's PyModule_AddIntConstant calls?",
                )
                self.assertEqual(
                    getattr(binding, const_name),
                    member.value,
                    f"binding.{const_name} != {enum_cls.__name__}.{member.name}.value",
                )

    def test_non_vehicle_controller_matches_controller_constants(self):
        """NonVehicleController reuses Controller's C constants; only its
        config-only 'auto' sentinel (-1) has no C counterpart (drive.py
        resolves it to a concrete Controller before it reaches C)."""
        for member in NonVehicleController:
            if member.name == "auto":
                continue
            const_name = f"CONTROLLER_{member.name.upper()}"
            self.assertEqual(getattr(binding, const_name), member.value)

    @patch("sys.argv", ["pufferl.py"])
    def test_training_batch_relationships_are_checked(self):
        args = load_config("puffer_drive")

        invalid = {**args, "train": {**args["train"], "batch_size": "auto", "bptt_horizon": "auto"}}
        with self.assertRaisesRegex(pufferlib.APIUsageError, "batch_size and bptt_horizon"):
            validate_puffer_drive_config(invalid, "test")

        invalid = {**args, "train": {**args["train"], "minibatch_size": 10, "max_minibatch_size": 6}}
        with self.assertRaisesRegex(pufferlib.APIUsageError, "max_minibatch_size"):
            validate_puffer_drive_config(invalid, "test")

        invalid = {**args, "train": {**args["train"], "batch_size": 8, "minibatch_size": 16}}
        with self.assertRaisesRegex(pufferlib.APIUsageError, "train.batch_size"):
            validate_puffer_drive_config(invalid, "test")

        invalid = {
            **args,
            "train": {
                **args["train"],
                "batch_size": 32,
                "minibatch_size": 10,
                "max_minibatch_size": 10,
                "bptt_horizon": 4,
            },
        }
        with self.assertRaisesRegex(pufferlib.APIUsageError, "bptt_horizon"):
            validate_puffer_drive_config(invalid, "test")

        # Test derived batch_size < minibatch_size when batch_size is auto
        invalid = {
            **args,
            "vec": {**args["vec"], "num_envs": 1},
            "env": {**args["env"], "num_agents": 4},
            "train": {
                **args["train"],
                "batch_size": "auto",
                "bptt_horizon": 2,
                "minibatch_size": 1024,
                "max_minibatch_size": 1024,
            },
        }
        with self.assertRaisesRegex(pufferlib.APIUsageError, "derived batch_size"):
            validate_puffer_drive_config(invalid, "test")

        # Test total_agents > segments when neither is auto
        invalid = {
            **args,
            "vec": {**args["vec"], "num_envs": 16},
            "env": {**args["env"], "num_agents": 4},
            "train": {
                **args["train"],
                "batch_size": 32,
                "bptt_horizon": 2,
                "minibatch_size": 16,
                "max_minibatch_size": 16,
            },
        }
        with self.assertRaisesRegex(pufferlib.APIUsageError, "total agents .* must be <= segments"):
            validate_puffer_drive_config(invalid, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_semantic_error_separates_field_path_from_context(self):
        args = load_config("puffer_drive")
        args["env"]["obs_lane_stride"] = 0

        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            r"at env\.obs_lane_stride during training: must be a positive integer",
        ):
            validate_puffer_drive_config(args, "training")

    @patch("sys.argv", ["pufferl.py"])
    def test_continuous_policy_rejects_discrete_environment(self):
        args = load_config("puffer_drive")
        args["env"]["action_type"] = "discrete"
        args["policy"]["action_type"] = "continuous"

        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            "policy.action_type.*cannot be continuous when env.action_type is discrete",
        ):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_discrete_policy_accepts_continuous_environment(self):
        args = load_config("puffer_drive")
        args["env"]["action_type"] = "continuous"
        args["policy"]["action_type"] = "discrete"

        self.assertIsNone(validate_puffer_drive_config(args, "test"))

    @patch("sys.argv", ["pufferl.py"])
    def test_failure_replay_rejects_scenario_rendering(self):
        args = load_config("puffer_drive")
        args["eval"]["failure_replay_csv"] = "failures.csv"
        args["eval"]["render_filter"] = "collision"
        args["eval"]["render_scenarios"] = True

        with self.assertRaisesRegex(pufferlib.APIUsageError, "scenario rendering"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_remote_load_id_requires_tracker(self):
        args = load_config("puffer_drive")
        args["load_id"] = "remote-run"

        with self.assertRaisesRegex(pufferlib.APIUsageError, "load_id"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_checkpoint_keep_interval_must_be_a_multiple_of_the_checkpoint_interval(self):
        args = load_config("puffer_drive")
        args["train"]["checkpoint_interval"] = 50
        for keep_interval in (0, 250):
            args["train"]["checkpoint_keep_interval"] = keep_interval
            validate_puffer_drive_config(args, "test")
        args["train"]["checkpoint_keep_interval"] = 75

        with self.assertRaisesRegex(pufferlib.APIUsageError, "checkpoint_keep_interval"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_entropy_anneal_must_not_end_above_its_start(self):
        args = load_config("puffer_drive")
        args["train"]["ent_coef_final"] = 0.05
        validate_puffer_drive_config(args, "test")
        args["train"]["ent_coef_anneal_end_step"] = 12_000_000_000
        args["train"]["ent_coef_final"] = 0.002
        validate_puffer_drive_config(args, "test")
        args["train"]["ent_coef_final"] = 0.05
        with self.assertRaisesRegex(pufferlib.APIUsageError, "ent_coef_final"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_preload_map_cache_requires_use_map_cache(self):
        args = load_config("puffer_drive")
        args["env"]["preload_map_cache"] = True
        args["env"]["use_map_cache"] = False

        with self.assertRaisesRegex(pufferlib.APIUsageError, "preload_map_cache"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_forces_spline_action_types(self):
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        # Base config already ships dynamics_model=jerk and spline_horizon_seconds(1.5) > dt(0.3);
        # only trajectory_training itself needs flipping to exercise the forcing behavior.

        normalized = normalize_puffer_drive_config(args, "test")

        self.assertEqual(normalized["env"]["action_type"], "spline")
        self.assertEqual(normalized["policy"]["action_type"], "spline")
        self.assertIsNone(validate_puffer_drive_config(normalized, "test"))

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_off_leaves_action_types_untouched(self):
        args = load_config("puffer_drive")
        self.assertIs(args["trajectory_training"], False)
        baseline_env_action_type = args["env"]["action_type"]
        baseline_policy_action_type = args["policy"]["action_type"]

        normalized = normalize_puffer_drive_config(args, "test")

        self.assertEqual(normalized["env"]["action_type"], baseline_env_action_type)
        self.assertEqual(normalized["policy"]["action_type"], baseline_policy_action_type)

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_requires_jerk_or_spline_dynamics(self):
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dynamics_model"] = "classic"

        with self.assertRaisesRegex(pufferlib.APIUsageError, "spline.*requires env.dynamics_model"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_action_type_requires_jerk_or_spline_dynamics_even_without_trajectory_training(self):
        """The dynamics_model/horizon/sample-cap checks must fire off of env.action_type
        itself, not just the trajectory_training convenience switch -- otherwise setting
        env.action_type=spline/policy.action_type=spline directly (bypassing
        trajectory_training) with dynamics_model=classic would validate cleanly and then
        silently produce an inert agent in move_dynamics's DYNAMICS_MODEL_CLASSIC branch,
        which has no ACTION_TYPE_SPLINE case."""
        args = load_config("puffer_drive")
        self.assertIs(args["trajectory_training"], False)
        args["env"]["action_type"] = "spline"
        args["policy"]["action_type"] = "spline"
        args["env"]["dynamics_model"] = "classic"

        with self.assertRaisesRegex(pufferlib.APIUsageError, "spline.*requires env.dynamics_model"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_accepts_spline_dynamics(self):
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dynamics_model"] = "spline"

        validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_dynamics_requires_spline_action_type(self):
        args = load_config("puffer_drive")
        self.assertIs(args["trajectory_training"], False)
        args["env"]["dynamics_model"] = "spline"

        with self.assertRaisesRegex(pufferlib.APIUsageError, "requires env.action_type to be 'spline'"):
            validate_puffer_drive_config(args, "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_requires_horizon_exceeds_dt(self):
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["spline_horizon_seconds"] = args["env"]["dt"]

        with self.assertRaisesRegex(pufferlib.APIUsageError, "spline_horizon_seconds"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_caps_consistency_sample_count(self):
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dt"] = 0.01
        args["env"]["spline_horizon_seconds"] = 5.0  # (5.0-0.01)/0.01 ~= 499 samples, way over the cap

        with self.assertRaisesRegex(pufferlib.APIUsageError, "consistency"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_training_requires_horizon_of_at_least_two_steps(self):
        """A horizon between dt and 2*dt yields max_lag == 1, leaving the consistency term's
        per-slot mean dividing by zero -- this guard is load-bearing, not defensive."""
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dt"] = 0.3
        args["env"]["spline_horizon_seconds"] = 0.45

        with self.assertRaisesRegex(pufferlib.APIUsageError, "at least 2"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_lag_count_capped_by_horizon(self):
        """Lag j only reaches slots 1..max_lag-j, so a lag past max_lag-1 lands solely on the
        excluded slot 0 and would be silently inert rather than rejected."""
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dt"] = 0.3
        args["env"]["spline_horizon_seconds"] = 0.9  # max_lag 3, so lags beyond 2 score nothing
        args["env"]["spline_consistency_lag_count"] = 3

        with self.assertRaisesRegex(pufferlib.APIUsageError, "share no scored slot"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_lag_count_capped_by_history_ring_depth(self):
        """Even where the horizon would allow deeper lags, the per-agent ring bounds them."""
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["dt"] = 0.3
        args["env"]["spline_horizon_seconds"] = 9.0  # max_lag 30, so the horizon allows up to 29
        args["env"]["spline_consistency_lag_count"] = binding.SPLINE_CONSISTENCY_MAX_LAG + 1

        with self.assertRaisesRegex(pufferlib.APIUsageError, "spline_consistency_lag_count"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_lag_count_default_is_accepted(self):
        """The shipping spline config (k=3 at T=1.5/dt=0.3, max_lag 5) must validate cleanly."""
        args = load_config("puffer_drive")
        args["trajectory_training"] = True
        args["env"]["spline_consistency_lag_count"] = 3

        validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_baseline_is_off_by_default_and_accepted_on_jerk_continuous(self):
        args = load_config("puffer_drive")
        self.assertIs(args["env"]["trajectory_baseline"], False)
        self.assertEqual(args["env"]["dynamics_model"], "jerk")
        self.assertEqual(args["env"]["action_type"], "continuous")
        args["env"]["trajectory_baseline"] = True

        validated = normalize_puffer_drive_config(args, "test")
        validate_puffer_drive_config(validated, "test")
        self.assertIs(validated["env"]["trajectory_baseline"], True)

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_baseline_rejects_trajectory_training(self):
        """trajectory_training forces the spline action type, whose own curve would overwrite the fitted one."""
        args = load_config("puffer_drive")
        args["env"]["trajectory_baseline"] = True
        args["trajectory_training"] = True

        with self.assertRaisesRegex(pufferlib.APIUsageError, "cannot be combined with trajectory_training"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_baseline_requires_jerk_dynamics_and_continuous_actions(self):
        """The fit reads the jerk model's end-of-step state, which only a continuous jerk action produces."""
        for field, value in (("dynamics_model", "classic"), ("action_type", "discrete")):
            with self.subTest(field=field, value=value):
                args = load_config("puffer_drive")
                args["env"]["trajectory_baseline"] = True
                args["env"][field] = value
                args["policy"]["action_type"] = "discrete"

                with self.assertRaisesRegex(
                    pufferlib.APIUsageError, "requires env.dynamics_model 'jerk' and env.action_type 'continuous'"
                ):
                    validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_trajectory_baseline_requires_horizon_past_dt(self):
        """The viewer samples the fitted curve from dt to spline_horizon_seconds."""
        args = load_config("puffer_drive")
        args["env"]["trajectory_baseline"] = True
        args["env"]["dt"] = 0.3
        args["env"]["spline_horizon_seconds"] = 0.3

        with self.assertRaisesRegex(pufferlib.APIUsageError, "must exceed env.dt"):
            validate_puffer_drive_config(normalize_puffer_drive_config(args, "test"), "test")

    @patch("sys.argv", ["pufferl.py"])
    def test_spline_env_action_type_requires_matching_policy_action_type(self):
        """env.action_type can be set to 'spline' directly, bypassing trajectory_training
        entirely -- there is no discrete/continuous-style bridging table for spline, so a
        mismatched policy.action_type must be rejected rather than silently misinterpreted."""
        args = load_config("puffer_drive")
        args["env"]["action_type"] = "spline"
        self.assertNotEqual(args["policy"]["action_type"], "spline")

        with self.assertRaisesRegex(
            pufferlib.APIUsageError,
            r"must be 'spline' if and only if env\.action_type is 'spline'",
        ):
            validate_puffer_drive_config(args, "test")


if __name__ == "__main__":
    unittest.main()
