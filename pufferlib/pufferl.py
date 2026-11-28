## puffer [train | eval | sweep] [env_name] [optional args] -- See https://puffer.ai for full detail0
# This is the same as python -m pufferlib.pufferl [train | eval | sweep] [env_name] [optional args]
# Distributed example: torchrun --standalone --nnodes=1 --nproc-per-node=6 -m pufferlib.pufferl train puffer_nmmo3

import contextlib
import warnings

warnings.filterwarnings("error", category=RuntimeWarning)

import os
import sys
import glob
import ast
import time
import random
import shutil
import subprocess
import argparse
import importlib
import configparser
from threading import Thread
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import psutil

import torch
import torch.distributed
from torch.distributed.elastic.multiprocessing.errors import record
import torch.utils.cpp_extension

import pufferlib
import pufferlib.sweep
import pufferlib.vector
import pufferlib.pytorch
import pufferlib.utils

from pufferlib.ocean.benchmark.evaluator import Evaluator

try:
    from pufferlib import _C
except ImportError:
    raise ImportError(
        "Failed to import C/CUDA advantage kernel. If you have non-default PyTorch, try installing with --no-build-isolation"
    )

import rich
import rich.traceback
from rich.table import Table
from rich.console import Console
from rich_argparse import RichHelpFormatter

rich.traceback.install(show_locals=False)

import signal  # Aggressively exit on ctrl+c

signal.signal(signal.SIGINT, lambda sig, frame: os._exit(0))

# Assume advantage kernel has been built if CUDA compiler is available
ADVANTAGE_CUDA = shutil.which("nvcc") is not None


class PuffeRL:
    def __init__(self, config, vecenv, policy, logger=None, full_args=None):
        self.full_args = full_args
        # Backend perf optimization
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = config["torch_deterministic"]
        torch.backends.cudnn.benchmark = True

        # Reproducibility
        seed = config["seed"]
        # random.seed(seed)
        # np.random.seed(seed)
        # torch.manual_seed(seed)

        # Vecenv info
        vecenv.async_reset(seed)
        obs_space = vecenv.single_observation_space
        atn_space = vecenv.single_action_space
        # The number of concurrent agents running in the vectorized environments
        total_agents = vecenv.num_agents
        self.total_agents = total_agents

        # Experience
        if config["batch_size"] == "auto" and config["rollout_horizon"] == "auto":
            raise pufferlib.APIUsageError("Must specify batch_size or rollout_horizon")
        elif config["batch_size"] == "auto":
            config["batch_size"] = total_agents * config["rollout_horizon"]
        elif config["rollout_horizon"] == "auto":
            config["rollout_horizon"] = config["batch_size"] // total_agents

        batch_size = config["batch_size"]
        rollout_horizon = config["rollout_horizon"]
        bptt_horizon = config["rollout_horizon"]  # LSTM backprop horizon
        config["bptt_horizon"] = bptt_horizon
        segments = batch_size // rollout_horizon  # Use rollout_horizon

        # Number of independent rollout sequences stored in the experience buffer
        self.segments = segments

        if total_agents > segments:
            raise pufferlib.APIUsageError(f"Total agents {total_agents} <= segments {segments}")

        device = config["device"]
        self.observations = torch.zeros(
            segments,
            rollout_horizon,
            *obs_space.shape,
            dtype=pufferlib.pytorch.numpy_to_torch_dtype_dict[obs_space.dtype],
            pin_memory=device == "cuda" and config["cpu_offload"],
            device="cpu" if config["cpu_offload"] else device,
        )
        self.actions = torch.zeros(
            segments,
            rollout_horizon,
            *atn_space.shape,
            device=device,
            dtype=pufferlib.pytorch.numpy_to_torch_dtype_dict[atn_space.dtype],
        )
        self.values = torch.zeros(segments, rollout_horizon, device=device)
        self.logprobs = torch.zeros(segments, rollout_horizon, device=device)
        self.rewards = torch.zeros(segments, rollout_horizon, device=device)
        self.terminals = torch.zeros(segments, rollout_horizon, device=device)
        self.truncations = torch.zeros(segments, rollout_horizon, device=device)
        self.ratio = torch.ones(segments, rollout_horizon, device=device)
        self.importance = torch.ones(segments, rollout_horizon, device=device)
        self.ep_lengths = torch.zeros(total_agents, device=device, dtype=torch.int32)
        self.ep_indices = torch.arange(total_agents, device=device, dtype=torch.int32)
        self.free_idx = total_agents
        # Post-terminal masking for multi-agent envs
        # Tracks which agents have hit a terminal and should be ignored until world reset
        self.agent_dead = torch.zeros(total_agents, device=device, dtype=torch.bool)
        self.masks = torch.ones(segments, rollout_horizon, device=device)

        # LSTM
        if config["use_rnn"]:
            n = vecenv.agents_per_batch
            h = policy.hidden_size
            self.lstm_h = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}
            self.lstm_c = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}

        # Minibatching & gradient accumulation
        minibatch_size = config["minibatch_size"]
        max_minibatch_size = config["max_minibatch_size"]
        self.minibatch_size = min(minibatch_size, max_minibatch_size)
        if minibatch_size > max_minibatch_size and minibatch_size % max_minibatch_size != 0:
            raise pufferlib.APIUsageError(
                f"minibatch_size {minibatch_size} > max_minibatch_size {max_minibatch_size} must divide evenly"
            )

        if batch_size < minibatch_size:
            raise pufferlib.APIUsageError(f"batch_size {batch_size} must be >= minibatch_size {minibatch_size}")

        self.accumulate_minibatches = max(1, minibatch_size // max_minibatch_size)
        self.total_minibatches = int(config["update_epochs"] * batch_size / self.minibatch_size)
        self.minibatch_segments = self.minibatch_size // rollout_horizon
        if self.minibatch_segments * rollout_horizon != self.minibatch_size:
            raise pufferlib.APIUsageError(
                f"minibatch_size {self.minibatch_size} must be divisible by bptt_horizon {rollout_horizon}"
            )

        # Torch compile
        self.uncompiled_policy = policy
        self.policy = policy
        if config["compile"]:
            self.policy = torch.compile(policy, mode=config["compile_mode"])
            self.policy.forward_eval = torch.compile(policy, mode=config["compile_mode"])
            pufferlib.pytorch.sample_logits = torch.compile(
                pufferlib.pytorch.sample_logits, mode=config["compile_mode"]
            )

        # Optimizer
        if config["optimizer"] == "adam":
            optimizer = torch.optim.Adam(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        elif config["optimizer"] == "muon":
            from heavyball import ForeachMuon

            warnings.filterwarnings(action="ignore", category=UserWarning, module=r"heavyball.*")
            import heavyball.utils

            heavyball.utils.compile_mode = config["compile_mode"] if config["compile"] else None
            optimizer = ForeachMuon(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        else:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")

        self.optimizer = optimizer

        # Logging
        self.logger = logger
        if logger is None:
            self.logger = NoLogger(config)

        # Learning rate scheduler
        epochs = config["total_timesteps"] // config["batch_size"]
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        self.total_epochs = epochs

        self.ent_coef_initial = config["ent_coef"]

        # Automatic mixed precision
        precision = config["precision"]
        self.amp_context = contextlib.nullcontext()
        if config.get("amp", True) and config["device"] == "cuda":
            self.amp_context = torch.amp.autocast(device_type="cuda", dtype=getattr(torch, precision))
        if precision not in ("float32", "bfloat16"):
            raise pufferlib.APIUsageError(f"Invalid precision: {precision}: use float32 or bfloat16")

        # Initializations
        self.config = config
        self.vecenv = vecenv
        self.epoch = 0
        self.global_step = 0
        self.last_log_step = 0
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.utilization = Utilization()
        self.profile = Profile()
        self.stats = defaultdict(list)
        self.eval_stats = {}
        self.last_stats = defaultdict(list)
        self.losses = {}
        self.data = {}

        # We only do this for the driver env to save memory
        self.reg_mode = full_args["env"]["reg_mode"]
        self.bc_anchor, self.data = self.vecenv.driver_env._init_regularization_strategy(device=config["device"])
        if self.reg_mode == "kl_anchor" and self.bc_anchor is None:
            self.reg_mode = None
        self.resample_freq_epoch = self.vecenv.driver_env.resample_frequency / self.vecenv.driver_env.episode_length
        spec = (full_args or {}).get("curriculum") or {}
        stage1_on = _curriculum_stage1_enabled(spec)
        self.curriculum_stage = 1 if stage1_on else 2
        self.curriculum_switch_step = 0
        if full_args is not None:
            full_args["curriculum_stage"] = self.curriculum_stage
        self.curriculum_episode_length = int(self.vecenv.driver_env.episode_length)
        self.curriculum_agents_per_map = None
        self.curriculum_agent_budget = None
        self._pending_agents_per_map = None
        self._adv_epoch = -1
        self._density_adv_epoch = -1
        if full_args is not None and full_args.get("curriculum"):
            full_args.setdefault("curriculum_base_env", dict(full_args["env"]))
        if self.curriculum_stage >= 2:
            self.curriculum_agent_budget = int(self.vecenv.driver_env.num_agents)
            spawn = int((full_args or {}).get("env", {}).get("spawn_agents", 0) or 0)
            if spawn > 0:
                self.curriculum_agents_per_map = spawn
            start = int(spec.get("episode_length_start", self.curriculum_episode_length))
            end = int(spec.get("episode_length_end", start))
            print(
                f"Curriculum stage 1 off. Carla from step 0. "
                f"Episode length {start} -> {end}. "
                f"{spawn} cars per map, {self.curriculum_agent_budget} cars in each environment.",
                flush=True,
            )

        # Lambda conditioning
        self.lambda_obs_idx = self.vecenv.driver_env.lambda_obs_idx
        self.reward_veh_obs_idx = self.vecenv.driver_env.reward_veh_obs_idx
        self.reward_offroad_obs_idx = self.vecenv.driver_env.reward_offroad_obs_idx
        self.reward_goal_obs_idx = self.vecenv.driver_env.reward_goal_obs_idx

        # Dashboard
        self.model_size = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        self.print_dashboard(clear=True)

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0

        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    def evaluate(self):
        profile = self.profile
        epoch = self.epoch
        profile("eval", epoch)
        profile("eval_misc", epoch, nest=True)

        config = self.config
        device = config["device"]

        self._apply_pending_agent_density()

        if config["use_rnn"]:
            for k in self.lstm_h:
                self.lstm_h[k] = torch.zeros(self.lstm_h[k].shape, device=device)
                self.lstm_c[k] = torch.zeros(self.lstm_c[k].shape, device=device)

        self.full_rows = 0
        while self.full_rows < self.segments:
            profile("env", epoch)
            o, r, d, t, info, env_id, mask = self.vecenv.recv()

            profile("eval_misc", epoch)
            env_id = slice(env_id[0], env_id[-1] + 1)

            self.global_step += int(mask.sum())

            profile("eval_copy", epoch)
            o = torch.as_tensor(o)
            o_device = o.to(device)  # , non_blocking=True)
            r = torch.as_tensor(r).to(device)  # , non_blocking=True)
            d = torch.as_tensor(d).to(device)  # , non_blocking=True)
            t = torch.as_tensor(t).to(device)  # , non_blocking=True)
            done_mask = (d + t).clamp(max=1)

            profile("eval_forward", epoch)
            with torch.no_grad(), self.amp_context:
                state = dict(
                    reward=r,
                    done=done_mask,
                    env_id=env_id,
                    mask=mask,
                )

                if config["use_rnn"]:
                    state["lstm_h"] = self.lstm_h[env_id.start]
                    state["lstm_c"] = self.lstm_c[env_id.start]

                logits, value = self.policy.forward_eval(o_device, state)
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                r = torch.clamp(r, -1, 1)

            profile("eval_copy", epoch)
            with torch.no_grad():
                if config["use_rnn"]:
                    self.lstm_h[env_id.start] = state["lstm_h"]
                    self.lstm_c[env_id.start] = state["lstm_c"]

                # Fast path for fully vectorized envs
                l = self.ep_lengths[env_id.start].item()
                batch_rows = slice(self.ep_indices[env_id.start].item(), 1 + self.ep_indices[env_id.stop - 1].item())

                if config["cpu_offload"]:
                    self.observations[batch_rows, l] = o
                else:
                    self.observations[batch_rows, l] = o_device

                self.actions[batch_rows, l] = action
                self.logprobs[batch_rows, l] = logprob

                # The terminal timestep itself is valid; everything after is not.
                # We store the mask before updating agent_dead so the terminal step is included.
                terminal_flag = (d > 0) & (t == 0)  # true terminal (not truncation)
                truncation_flag = t > 0  # world-level reset

                valid = (~self.agent_dead[env_id]).float()
                self.masks[batch_rows, l] = valid

                # Mark agents dead for all future timesteps in this segment
                self.agent_dead[env_id] = self.agent_dead[env_id] | terminal_flag.bool()

                # World reset clears dead status
                self.agent_dead[env_id] = self.agent_dead[env_id] & ~truncation_flag.bool()

                # Truncation bootstrap hack for auto-reset envs.
                # Ideally we add `gamma * V(s_{t+1})` on truncation steps, but Drive resets in C so
                # the value at index `l` is post-reset. We use `values[..., l-1]` as a heuristic
                # proxy for the pre-reset terminal value (bootstrap term is not clipped).
                if l > 0:
                    trunc_mask = (t > 0) & (d == 0)
                    r = r + trunc_mask.to(r.dtype) * config["gamma"] * self.values[batch_rows, l - 1]
                self.rewards[batch_rows, l] = r
                self.terminals[batch_rows, l] = done_mask.float()
                self.truncations[batch_rows, l] = t.float()
                self.values[batch_rows, l] = value.flatten()

                # Note: We are not yet handling masks in this version
                self.ep_lengths[env_id] += 1
                if l + 1 >= config["bptt_horizon"]:
                    num_full = env_id.stop - env_id.start
                    self.ep_indices[env_id] = self.free_idx + torch.arange(num_full, device=config["device"]).int()
                    self.ep_lengths[env_id] = 0
                    self.free_idx += num_full
                    self.full_rows += num_full

                action = action.cpu().numpy()
                if isinstance(logits, torch.distributions.Normal):
                    action = np.clip(action, self.vecenv.action_space.low, self.vecenv.action_space.high)

            profile("eval_misc", epoch)
            for i in info:
                for k, v in pufferlib.unroll_nested_dict(i):
                    if isinstance(v, np.ndarray):
                        v = v.tolist()
                    elif isinstance(v, (list, tuple)):
                        self.stats[k].extend(v)
                    else:
                        self.stats[k].append(v)

            profile("env", epoch)
            self.vecenv.send(action)

        profile("eval_misc", epoch)
        self.free_idx = self.total_agents
        self.ep_indices = torch.arange(self.total_agents, device=device, dtype=torch.int32)
        self.ep_lengths.zero_()

        if self.reg_mode == "log_prob_direct" and (self.epoch + 1) % self.resample_freq_epoch == 0:
            # Occasionally resample human demonstrations in the driver environment.
            # This follows the same logic used for map resampling.
            _, self.data = self.vecenv.driver_env._init_regularization_strategy(
                reg_mode=self.reg_mode,
                device=config["device"],
            )

        # --- Apply post-terminal mask to buffers before training ---
        # Zero rewards and values for invalid (post-terminal) timesteps
        self.rewards *= self.masks
        self.values *= self.masks
        # Force dones=1 for invalid timesteps so advantage propagation is cut
        self.terminals[self.masks == 0] = 1.0

        self.perc_transitions_trained_on = self.masks.mean().item()

        # Reset agent_dead for next rollout
        self.agent_dead.zero_()

        # # TEMP
        # self.masks.fill_(1.0)
        # self.perc_transitions_trained_on = 1.0

        profile.end()
        return self.stats

    @record
    def train(self):
        profile = self.profile
        epoch = self.epoch
        profile("train", epoch)
        losses = defaultdict(float)
        config = self.config
        device = config["device"]

        b0 = config["prio_beta0"]
        a = config["prio_alpha"]
        clip_coef = config["clip_coef"]
        vf_clip = config["vf_clip_coef"]
        anneal_beta = b0 + (1 - b0) * a * self.epoch / self.total_epochs
        self.ratio[:] = 1

        for mb in range(self.total_minibatches):
            profile("train_misc", epoch, nest=True)
            self.amp_context.__enter__()

            shape = self.values.shape
            advantages = torch.zeros(shape, device=device)
            advantages = compute_puff_advantage(
                self.values,
                self.rewards,
                self.terminals,
                self.ratio,
                advantages,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )
            if mb == 0:
                self._record_advantage_stats(advantages, epoch)

            profile("train_copy", epoch)
            adv = advantages.abs().sum(axis=1)
            prio_weights = torch.nan_to_num(adv**a, 0, 0, 0)
            prio_probs = (prio_weights + 1e-6) / (prio_weights.sum() + 1e-6)
            idx = torch.multinomial(prio_probs, self.minibatch_segments)
            mb_prio = (self.segments * prio_probs[idx, None]) ** -anneal_beta
            mb_obs = self.observations[idx]
            mb_actions = self.actions[idx]
            mb_logprobs = self.logprobs[idx]
            mb_rewards = self.rewards[idx]
            mb_terminals = self.terminals[idx]
            mb_truncations = self.truncations[idx]
            mb_ratio = self.ratio[idx]
            mb_values = self.values[idx]
            mb_returns = advantages[idx] + mb_values
            mb_advantages = advantages[idx]
            mb_masks = self.masks[idx]

            profile("train_forward", epoch)
            if not config["use_rnn"]:
                mb_obs = mb_obs.reshape(-1, *self.vecenv.single_observation_space.shape)

            state = dict(
                action=mb_actions,
                lstm_h=None,
                lstm_c=None,
            )

            logits, newvalue = self.policy(mb_obs, state)
            actions, newlogprob, entropy = pufferlib.pytorch.sample_logits(logits, action=mb_actions)

            profile("train_misc", epoch)
            newlogprob = newlogprob.reshape(mb_logprobs.shape)
            logratio = newlogprob - mb_logprobs
            ratio = logratio.exp()
            self.ratio[idx] = ratio.detach()

            # Compute advantages
            adv = advantages[idx]
            adv = compute_puff_advantage(
                mb_values,
                mb_rewards,
                mb_terminals,
                ratio,
                adv,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )

            adv = mb_advantages

            # Masked advantage normalization: Only compute mean/std over non-terminated timesteps
            valid_adv = adv[mb_masks == 1]
            if valid_adv.numel() > 0:
                adv_mean = valid_adv.mean()
                adv_std = valid_adv.std() + 1e-8
            else:
                adv_mean = adv.mean()
                adv_std = adv.std() + 1e-8
            adv = (adv - adv_mean) / adv_std
            adv = adv * mb_masks  # zero out invalid timesteps

            valid_count = mb_masks.sum().clamp(min=1)

            # Policy loss
            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
            pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_masks).sum() / valid_count

            # Value loss
            newvalue = newvalue.view(mb_returns.shape)
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -vf_clip, vf_clip)
            v_loss_unclipped = (newvalue - mb_returns) ** 2
            v_loss_clipped = (v_clipped - mb_returns) ** 2
            v_loss = 0.5 * (torch.max(v_loss_unclipped, v_loss_clipped) * mb_masks).sum() / valid_count

            # Entropy loss
            entropy_loss = (entropy.reshape(mb_masks.shape) * mb_masks).sum() / valid_count

            # Store masked ratio for vtrace importance weights; dead steps should not
            # influence future advantage estimates
            ratio_masked = ratio * mb_masks
            self.ratio[idx] = ratio_masked.detach()

            with torch.no_grad():
                # KL and clipfrac diagnostics — exclude dead timesteps
                masked_logratio = logratio * mb_masks
                masked_ratio = ratio * mb_masks
                old_approx_kl = ((-logratio) * mb_masks).sum() / valid_count
                approx_kl = (((ratio - 1) - logratio) * mb_masks).sum() / valid_count
                clipfrac = (((ratio - 1.0).abs() > config["clip_coef"]) * mb_masks).sum() / valid_count
            # Regularization
            if self.reg_mode == "kl_anchor":
                # Flatten the batch and time dimensions for feeding into the BC anchor policy since it is trained without memory
                # [B, rollout_horizon, obs_dim] -> [B * rollout_horizon, obs_dim]
                anchor_obs = mb_obs.reshape(-1, *self.vecenv.single_observation_space.shape)
                # Set all conditioning weights to zero because that is what we train the anchor with.
                # lambda conditioning only has a meaning for the self-play RL training and policy.
                bc_anchor_obs = anchor_obs.clone()

                bc_anchor_obs[:, self.lambda_obs_idx] = 0.0
                bc_anchor_obs[:, self.reward_veh_obs_idx] = -1.0
                bc_anchor_obs[:, self.reward_offroad_obs_idx] = -1.0
                bc_anchor_obs[:, self.reward_goal_obs_idx] = 1.0

                with torch.no_grad():
                    # Returns a list of tensors, one per action head
                    # Classic: [logits_joint]. Delta_local: [logits_dx, logits_dy, logits_yaw].
                    anchor_logits_list = self.bc_anchor.get_action_dist_logits(bc_anchor_obs)

                # Compute per-sample KL summed across all independent action heads
                num_heads = len(anchor_logits_list)
                per_sample_kl = torch.zeros(anchor_obs.shape[0], device=device)
                anchor_entropy_accum = 0.0

                for h in range(num_heads):
                    with torch.no_grad():
                        anchor_lp = torch.log_softmax(anchor_logits_list[h], dim=-1)
                        anchor_entropy_accum += pufferlib.pytorch.entropy(anchor_lp).mean().item()

                    cur_lp = torch.log_softmax(logits[h].reshape(-1, logits[h].shape[-1]), dim=-1)
                    per_sample_kl = per_sample_kl + torch.nn.functional.kl_div(
                        cur_lp, anchor_lp, reduction="none", log_target=True
                    ).sum(dim=-1)

                self.sampled_lambdas = anchor_obs[:, self.lambda_obs_idx].unsqueeze(-1)  # [B, 1]
                self.sampled_collision_rewards = anchor_obs[:, self.reward_veh_obs_idx].unsqueeze(-1)  # [B, 1]

                unweighted_reg_loss = per_sample_kl.mean()

                # Weight by lambda to get batch average
                reg_loss = (per_sample_kl * self.sampled_lambdas.squeeze(-1)).mean()

                with torch.no_grad():
                    self.data["data/anchor_entropy"] = anchor_entropy_accum / num_heads

            elif self.reg_mode == "log_prob_direct":
                discrete_human_actions, continuous_human_actions, human_observations = (
                    self.vecenv.driver_env.sample_human_demonstrations()
                )
                use_continuous = self.vecenv.driver_env._action_type_flag == 1
                human_actions = continuous_human_actions if use_continuous else discrete_human_actions
                human_actions = human_actions.reshape(-1, 1).to(device)
                human_observations = human_observations.to(device)

                # 2: Compute the log-likelihood of human actions under the current policy,
                # given the corresponding human observations. Higher (less negative) log-likelihood
                # indicates that the policy behaves more like a human under the same observations.
                human_state = dict(
                    lstm_h=None,
                    lstm_c=None,
                )

                human_logits, _ = self.policy(human_observations, human_state)
                _, human_log_prob, human_entropy = pufferlib.pytorch.sample_logits(
                    logits=human_logits, action=human_actions
                )

                with torch.no_grad():
                    # Policy actions and corresponding entropy at human observations
                    policy_actions, _, policy_entropy = pufferlib.pytorch.sample_logits(human_logits)

                    # Estimate how off-policy the human observations are relative to the on-policy samples.
                    # The assumption is that if the human observations are very off-policy,
                    # then the entropy of sampled actions conditioned on the human observation is higher than
                    # the entropy at the on-policy collected observations, since the policy is more uncertain about which action to take.
                    _, human_log_prob_obs, human_entropy_obs = pufferlib.pytorch.sample_logits(logits=human_logits)

                    relative_entropy = human_entropy_obs.mean() - entropy.mean()
                    logratio_human_data = human_log_prob_obs - mb_logprobs[: human_log_prob_obs.shape[0], 0]
                    human_obs_importance = logratio_human_data.exp()

                # Average and clip
                human_log_prob = torch.clamp(human_log_prob, -15, 0)
                reg_loss = -human_log_prob.mean()

            else:
                unweighted_reg_loss = torch.tensor(0.0, device=device)
                reg_loss = torch.tensor(0.0, device=device)

            # Compute total loss
            loss = pg_loss + config["vf_coef"] * v_loss - config["ent_coef"] * entropy_loss + reg_loss
            # loss = reg_loss
            self.amp_context.__enter__()  # TODO: AMP needs some debugging

            # This breaks vloss clipping?
            self.values[idx] = newvalue.detach().float()

            # Logging
            profile("train_misc", epoch)
            losses["policy_loss"] += pg_loss.item() / self.total_minibatches
            losses["value_loss"] += v_loss.item() / self.total_minibatches
            losses["entropy"] += entropy_loss.item() / self.total_minibatches
            losses["old_approx_kl"] += old_approx_kl.item() / self.total_minibatches
            losses["approx_kl"] += approx_kl.item() / self.total_minibatches
            losses["clipfrac"] += clipfrac.item() / self.total_minibatches
            losses["importance"] += (ratio * mb_masks).sum().item() / valid_count.item() / self.total_minibatches
            losses["reg_loss"] += unweighted_reg_loss / self.total_minibatches

            # Learn on accumulated minibatches
            profile("learn", epoch)
            loss.backward()
            if (mb + 1) % self.accumulate_minibatches == 0:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config["max_grad_norm"])
                self.optimizer.step()
                self.optimizer.zero_grad()

        # Reprioritize experience
        profile("train_misc", epoch)
        if config["anneal_lr"]:
            self.scheduler.step()

        y_pred = self.values.flatten()
        y_true = advantages.flatten() + self.values.flatten()
        var_y = y_true.var()
        explained_var = torch.nan if var_y == 0 else 1 - (y_true - y_pred).var() / var_y
        losses["explained_variance"] = explained_var.item()
        if getattr(self, "adv_abs_mean", None) is not None:
            losses["adv_abs_mean"] = self.adv_abs_mean

        profile.end()
        logs = None
        self.epoch += 1
        done_training = self.global_step >= config["total_timesteps"]

        # Intermittent evaluations
        if self.epoch % self.config["eval"]["eval_interval"] == 0 or done_training:
            human_replay_eval = self.config["eval"]["human_replay_eval"]
            self_play_eval = self.config["eval"]["self_play_eval"]
            if self.curriculum_stage >= 2:
                human_replay_eval = bool(self.config["eval"].get("stage2_human_replay_eval", False))

            self.evaluator = Evaluator(self.full_args, self.logger)

            if human_replay_eval:
                self.evaluator.hr_env = load_env("puffer_drive", self.evaluator.hr_eval_config)
                try:
                    self.evaluator.rollout(self.uncompiled_policy, mode="human_replay")
                except Exception as e:
                    print(f"Render failed (non-fatal): {e}")
                self.evaluator.hr_env.driver_env.stop_recorder(0)
                self.evaluator.hr_env.close()
                self.evaluator.log_videos(eval_mode="human_replay", epoch=self.epoch)

            if self_play_eval:
                self.evaluator.sp_env = load_env("puffer_drive", self.evaluator.sp_eval_config)
                try:
                    self.evaluator.rollout(self.uncompiled_policy, mode="self_play")
                except Exception as e:
                    print(f"Render failed (non-fatal): {e}")
                self.evaluator.sp_env.driver_env.stop_recorder(0)
                self.evaluator.sp_env.close()
                self.evaluator.log_videos(eval_mode="self_play", epoch=self.epoch)

            if self.config["eval"].get("carla_eval"):
                carla_env = None
                try:
                    carla_env = load_env("puffer_drive", self.evaluator.carla_rate_config())
                    self.evaluator.rollout_carla_rates(self.uncompiled_policy, carla_env)
                except Exception as e:
                    print(f"Carla eval failed (non-fatal): {e}")
                finally:
                    if carla_env is not None:
                        carla_env.close()

            # Get statistics
            if human_replay_eval or self_play_eval or self.config["eval"].get("carla_eval"):
                eval_statistics = self.evaluator.collect_stats()
                self.eval_stats.update(eval_statistics)
                del self.evaluator

        if done_training or self.global_step == 0 or time.time() > self.last_log_time + 0.25:
            logs = self.mean_and_log()
            self.losses = losses
            self.print_dashboard()
            self.stats = defaultdict(list)
            self.last_log_time = time.time()
            self.last_log_step = self.global_step
            profile.clear()
            if logs is not None and not done_training:
                self._maybe_advance_curriculum(logs)

        if self.epoch % config["checkpoint_interval"] == 0 or done_training:
            self.save_checkpoint()
            self.msg = f"Checkpoint saved at update {self.epoch}"

            if self.config["eval"]["wosac_realism_eval"]:
                pufferlib.utils.run_wosac_eval_in_subprocess(self.config, self.logger, self.global_step)

    def _maybe_advance_curriculum(self, logs):
        """Switch to Carla once, then grow episode length and cars per map.

        The policy weights stay. Episode length follows training progress.
        Cars per map go up by one step when the mean absolute advantage is
        below the curriculum threshold. That reload happens on the next
        rollout, and the number of map copies falls so the experience buffer
        still fits.
        """
        if self.full_args is None or not self.full_args.get("curriculum"):
            return
        if self.curriculum_stage >= 2:
            self._apply_curriculum_episode_length(logs)
            self._schedule_agent_density(logs)
            return
        spec = self.full_args.get("curriculum") or {}
        stage2 = self.full_args.get("stage2") or {}
        if not spec or not stage2:
            return
        metric = str(spec.get("metric", "score"))
        threshold = float(spec.get("threshold", 0.7))
        value = logs.get(f"environment/{metric}")
        if value is None or not (value >= threshold):
            return
        start = int(spec.get("episode_length_start", 110))
        end = int(spec.get("episode_length_end", start))
        print(
            f"Curriculum stage 2: environment/{metric} {float(value):.4f} >= {threshold}. "
            f"Episode length {start} -> {end} over the remaining steps.",
            flush=True,
        )
        merged = dict(stage2)
        merged["episode_length"] = start
        self.full_args["env"].update(merged)
        old_agents = self.vecenv.num_agents
        old_obs = tuple(self.vecenv.single_observation_space.shape)
        self.vecenv.close()
        new_env = load_env(self.full_args["env_name"], self.full_args)
        new_obs = tuple(new_env.single_observation_space.shape)
        if new_env.num_agents != old_agents or new_obs != old_obs:
            new_env.close()
            raise RuntimeError(
                "Curriculum stage 2 changed the policy batch "
                f"(agents {old_agents}->{new_env.num_agents}, obs {old_obs}->{new_obs})"
            )
        self.vecenv = new_env
        # A fresh vecenv is in RESET until this. The next rollout calls recv().
        self.vecenv.async_reset(self.config["seed"])
        self.curriculum_switch_step = int(logs.get("agent_steps", self.global_step))
        self.curriculum_stage = 2
        self.full_args["curriculum_stage"] = 2
        self.curriculum_episode_length = None
        self.curriculum_agent_budget = int(self.vecenv.driver_env.num_agents)
        self.curriculum_agents_per_map = int(self.full_args["env"].get("spawn_agents", 0))
        # The advantage in hand was measured on stage 1. Wait for a Carla update.
        self._density_adv_epoch = int(getattr(self, "_adv_epoch", -1))
        self._apply_curriculum_episode_length(logs)
        self._schedule_agent_density(logs)

    def _curriculum_progress(self, logs):
        total = int(self.config["total_timesteps"])
        step = int(logs.get("agent_steps", self.global_step))
        span = max(1, total - int(self.curriculum_switch_step))
        progress = (step - int(self.curriculum_switch_step)) / span
        if progress < 0.0:
            return 0.0
        if progress > 1.0:
            return 1.0
        return progress

    def _apply_curriculum_episode_length(self, logs):
        spec = self.full_args.get("curriculum") or {}
        start = int(spec.get("episode_length_start", 110))
        end = int(spec.get("episode_length_end", start))
        progress = self._curriculum_progress(logs)
        length = start + int((end - start) * progress)
        if length == self.curriculum_episode_length:
            return
        self.curriculum_episode_length = length
        self.full_args["env"]["episode_length"] = length
        if hasattr(self.vecenv, "set_episode_length"):
            self.vecenv.set_episode_length(length)
        elif hasattr(self.vecenv.driver_env, "set_episode_length"):
            self.vecenv.driver_env.set_episode_length(length)
        driver = self.vecenv.driver_env
        self.resample_freq_epoch = driver.resample_frequency / length
        print(f"Curriculum episode length {length}", flush=True)

    def _schedule_agent_density(self, logs):
        spec = self.full_args.get("curriculum") or {}
        if "agents_per_map_start" not in spec:
            return
        if self._pending_agents_per_map is not None:
            return
        current = self.curriculum_agents_per_map
        if current is None:
            return
        end = int(spec.get("agents_per_map_end", current))
        step = int(spec.get("agents_per_map_step", 8))
        if step <= 0 or int(current) >= end:
            return
        adv = getattr(self, "adv_abs_mean", None)
        adv_epoch = int(getattr(self, "_adv_epoch", -1))
        if adv is None or adv_epoch <= int(self._density_adv_epoch):
            return
        threshold = float(spec.get("agents_per_map_adv", 0.05))
        if not (adv < threshold):
            return
        desired = min(end, int(current) + step)
        self._density_adv_epoch = adv_epoch
        budget = int(self.curriculum_agent_budget or 0)
        copies = max(1, budget // desired) if budget else 0
        self._pending_agents_per_map = desired
        print(
            f"Curriculum agents per map {desired} on the next rollout "
            f"(|advantage| {adv:.4f} < {threshold}, {copies} map copies).",
            flush=True,
        )

    def _apply_pending_agent_density(self):
        per_map = self._pending_agents_per_map
        if per_map is None or self.curriculum_stage < 2:
            return
        budget = int(self.curriculum_agent_budget)
        copies = max(1, budget // int(per_map))
        driver_agents = copies * int(per_map)
        self.full_args["env"]["spawn_agents"] = int(per_map)
        self.full_args["env"]["num_agents"] = driver_agents
        length = self.curriculum_episode_length
        if length:
            self.full_args["env"]["episode_length"] = int(length)
        self.vecenv.close()
        new_env = load_env(self.full_args["env_name"], self.full_args)
        if new_env.driver_env.num_agents != driver_agents:
            got = new_env.driver_env.num_agents
            new_env.close()
            raise RuntimeError(f"Expected {driver_agents} cars per environment, the reload produced {got}")
        new_env.async_reset(self.config["seed"])
        if length and hasattr(new_env, "set_episode_length"):
            new_env.set_episode_length(int(length))
        self.vecenv = new_env
        self._resize_rollout_agents(new_env)
        self.curriculum_agents_per_map = int(per_map)
        self._pending_agents_per_map = None
        driver = new_env.driver_env
        self.resample_freq_epoch = driver.resample_frequency / max(1, int(driver.episode_length))
        print(
            f"Curriculum agents per map {per_map}: {copies} map copies, {driver_agents} cars in each environment.",
            flush=True,
        )

    def _resize_rollout_agents(self, vecenv):
        n = int(vecenv.num_agents)
        device = self.config["device"]
        horizon = int(self.config["bptt_horizon"])
        # Two horizons fill the buffer exactly. The next horizon is allocated
        # on the last step and never written, so the buffer is 2n rows.
        segments = 2 * n
        obs = self.observations
        atn = self.actions
        self.segments = segments
        self.total_agents = n
        self.ep_lengths = torch.zeros(n, device=device, dtype=torch.int32)
        self.ep_indices = torch.arange(n, device=device, dtype=torch.int32)
        self.free_idx = n
        self.agent_dead = torch.zeros(n, device=device, dtype=torch.bool)
        self.observations = torch.zeros(
            segments,
            horizon,
            *obs.shape[2:],
            dtype=obs.dtype,
            device=obs.device,
            pin_memory=bool(self.config["cpu_offload"]) and device == "cuda",
        )
        self.actions = torch.zeros(segments, horizon, *atn.shape[2:], dtype=atn.dtype, device=device)
        self.values = torch.zeros(segments, horizon, device=device)
        self.logprobs = torch.zeros(segments, horizon, device=device)
        self.rewards = torch.zeros(segments, horizon, device=device)
        self.terminals = torch.zeros(segments, horizon, device=device)
        self.truncations = torch.zeros(segments, horizon, device=device)
        self.ratio = torch.ones(segments, horizon, device=device)
        self.importance = torch.ones(segments, horizon, device=device)
        self.masks = torch.ones(segments, horizon, device=device)
        new_batch = segments * horizon
        if new_batch < self.minibatch_size:
            raise RuntimeError(f"Rollout of {new_batch} steps is smaller than the minibatch of {self.minibatch_size}")
        self.total_minibatches = max(1, int(self.config["update_epochs"] * new_batch / self.minibatch_size))
        if not self.config["use_rnn"]:
            return
        per = int(vecenv.agents_per_batch)
        if n % per != 0:
            raise RuntimeError(f"Agent count {n} is not divisible by the batch of {per}")
        hidden = next(iter(self.lstm_h.values())).shape[1]
        self.lstm_h = {i * per: torch.zeros(per, hidden, device=device) for i in range(n // per)}
        self.lstm_c = {i * per: torch.zeros(per, hidden, device=device) for i in range(n // per)}

    def _record_advantage_stats(self, advantages, epoch):
        """Mean |advantage| every update. A histogram only every 50 epochs."""
        with torch.no_grad():
            valid = advantages[self.masks == 1]
            if valid.numel() == 0:
                valid = advantages.reshape(-1)
            self.adv_abs_mean = float(valid.abs().mean())
            self._adv_epoch = int(epoch)
            if epoch % 50 != 0 or not isinstance(self.logger, WandbLogger):
                return
            flat = valid.detach().flatten()
            if flat.numel() > 20000:
                pick = torch.randint(flat.numel(), (20000,), device=flat.device)
                flat = flat[pick]
            self.adv_hist_samples = flat.float().cpu().numpy()

    def mean_and_log(self):
        config = self.config
        for k in list(self.stats.keys()):
            v = self.stats[k]
            try:
                v = np.mean(v)
            except:
                del self.stats[k]

            self.stats[k] = v

        device = config["device"]

        agent_steps = int(dist_sum(self.global_step, device))
        ent_coef = (
            0.5 * self.ent_coef_initial * (1 + np.cos(np.pi * self.epoch / self.total_epochs))
            if config["anneal_entropy"]
            else config["ent_coef"]
        )

        logs = {
            "SPS": dist_sum(self.sps, device),
            "agent_steps": agent_steps,
            "environment/perc_transitions_used": self.perc_transitions_trained_on,
            "uptime": time.time() - self.start_time,
            "epoch": int(dist_sum(self.epoch, device)),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "ent_coef": ent_coef,
            **{
                (f"metrics/{k}" if k in ("speeding_rate", "free_flow_efficiency", "safe_cruising_score") else f"environment/{k}"): v
                for k, v in self.stats.items()
            },
            **{f"losses/{k}": v for k, v in self.losses.items()},
            **{f"performance/{k}": v["elapsed"] for k, v in self.profile},
            "data/anchor_entropy": self.data.get("data/anchor_entropy", 0),
        }

        if self.eval_stats:
            logs.update(self.eval_stats)
            self.eval_stats = {}

        if hasattr(self, "sampled_lambdas"):
            logs["data/lambda_mean"] = float(self.sampled_lambdas.mean())
            logs["data/lambda_std"] = float(self.sampled_lambdas.std())

        if isinstance(self.logger, WandbLogger):
            import wandb

            if hasattr(self, "sampled_lambdas"):
                logs["data/lambda_distrib"] = wandb.Histogram(self.sampled_lambdas.cpu().numpy())
            if hasattr(self, "sampled_collision_rewards"):
                logs["data/collision_reward_distrib"] = wandb.Histogram(self.sampled_collision_rewards.cpu().numpy())

        if getattr(self, "curriculum_episode_length", None):
            logs["curriculum/episode_length"] = self.curriculum_episode_length
        if getattr(self, "curriculum_agents_per_map", None):
            logs["curriculum/agents_per_map"] = self.curriculum_agents_per_map

        samples = getattr(self, "adv_hist_samples", None)
        if samples is not None and isinstance(self.logger, WandbLogger):
            import wandb

            logs["losses/adv_distribution"] = wandb.Histogram(samples)
            self.adv_hist_samples = None

        if self.reg_mode == "log_prob_direct":
            logs["data/total_human_samples"] = self.data.get("data/total_human_samples", 0)
            logs["data/unique_human_samples"] = self.data.get("data/unique_human_samples", 0)
            logs["data/perc_unique_human_samples"] = self.data.get("data/perc_unique_human_samples", 0)

        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                self.logger.log(logs, agent_steps)
                return logs
            else:
                return None

        self.logger.log(logs, agent_steps)
        return logs

    def close(self):
        self.vecenv.close()
        self.utilization.stop()
        model_path = self.save_checkpoint()
        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}.pt")
        shutil.copy(model_path, path)
        return path

    def save_checkpoint(self):
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}")
        if not os.path.exists(path):
            os.makedirs(path)

        model_name = f"model_{self.config['env']}_{self.epoch:06d}.pt"
        model_path = os.path.join(path, model_name)
        if os.path.exists(model_path):
            return model_path

        torch.save(
            {
                "model_state_dict": self.uncompiled_policy.state_dict(),
                "full_args": self.full_args,
            },
            model_path,
        )

        state = {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "agent_step": self.global_step,
            "update": self.epoch,
            "model_name": model_name,
            "run_id": run_id,
        }
        state_path = os.path.join(path, "trainer_state.pt")
        torch.save(state, state_path + ".tmp")
        os.rename(state_path + ".tmp", state_path)

        # Upload checkpoint to wandb
        if isinstance(self.logger, WandbLogger):
            import wandb

            artifact = wandb.Artifact(
                f"checkpoint-{run_id}-epoch{self.epoch:06d}",
                type="checkpoint",
                metadata={"epoch": self.epoch, "global_step": self.global_step},
            )
            artifact.add_file(model_path)
            artifact.add_file(state_path)
            self.logger.wandb.run.log_artifact(artifact)

        return model_path

    def _export_to_bin(self):
        """Export latest checkpoint to .bin for rendering."""
        model_dir = os.path.join(self.config["data_dir"], f"{self.config['env']}_{self.logger.run_id}")
        model_files = glob.glob(os.path.join(model_dir, "model_*.pt"))

        if not model_files:
            return None

        latest_cpt = max(model_files, key=os.path.getctime)
        bin_path = f"{model_dir}.bin"

        try:
            export_args = {"env_name": self.config["env"], "load_model_path": latest_cpt, **self.config}
            export(
                args=export_args,
                env_name=self.config["env"],
                vecenv=self.vecenv,
                policy=self.uncompiled_policy,
                path=bin_path,
                silent=True,
            )
            return bin_path
        except Exception as e:
            print(f"Failed to export model weights: {e}")
            return None

    def print_dashboard(self, clear=False, idx=[0], c1="[cyan]", c2="[white]", b1="[bright_cyan]", b2="[bright_white]"):
        config = self.config
        sps = dist_sum(self.sps, config["device"])
        agent_steps = dist_sum(self.global_step, config["device"])
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        profile = self.profile
        console = Console()
        dashboard = Table(box=rich.box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan")
        table = Table(box=None, expand=True, show_header=False)
        dashboard.add_row(table)

        table.add_column(justify="left", width=30)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=13)
        table.add_column(justify="right", width=13)

        table.add_row(
            f"{b1}PufferLib {b2}3.0 {idx[0] * ' '}:blowfish:",
            f"{c1}CPU: {b2}{np.mean(self.utilization.cpu_util):.1f}{c2}%",
            f"{c1}GPU: {b2}{np.mean(self.utilization.gpu_util):.1f}{c2}%",
            f"{c1}DRAM: {b2}{np.mean(self.utilization.cpu_mem):.1f}{c2}%",
            f"{c1}VRAM: {b2}{np.mean(self.utilization.gpu_mem):.1f}{c2}%",
        )
        idx[0] = (idx[0] - 1) % 10

        s = Table(box=None, expand=True)
        remaining = "A hair past a freckle"
        if sps != 0:
            remaining = duration((config["total_timesteps"] - agent_steps) / sps, b2, c2)

        s.add_column(f"{c1}Summary", justify="left", vertical="top", width=10)
        s.add_column(f"{c1}Value", justify="right", vertical="top", width=14)
        s.add_row(f"{c2}Env", f"{b2}{config['env']}")
        s.add_row(f"{c2}Params", abbreviate(self.model_size, b2, c2))
        s.add_row(f"{c2}Steps", abbreviate(agent_steps, b2, c2))
        s.add_row(f"{c2}SPS", abbreviate(sps, b2, c2))
        s.add_row(f"{c2}Epoch", f"{b2}{self.epoch}")
        s.add_row(f"{c2}Uptime", duration(self.uptime, b2, c2))
        s.add_row(f"{c2}Remaining", remaining)

        delta = profile.eval["buffer"] + profile.train["buffer"]
        p = Table(box=None, expand=True, show_header=False)
        p.add_column(f"{c1}Performance", justify="left", width=10)
        p.add_column(f"{c1}Time", justify="right", width=8)
        p.add_column(f"{c1}%", justify="right", width=4)
        p.add_row(*fmt_perf("Evaluate", b1, delta, profile.eval, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.eval_forward, b2, c2))
        p.add_row(*fmt_perf("  Env", c2, delta, profile.env, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.eval_copy, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.eval_misc, b2, c2))
        p.add_row(*fmt_perf("Train", b1, delta, profile.train, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.train_forward, b2, c2))
        p.add_row(*fmt_perf("  Learn", c2, delta, profile.learn, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.train_copy, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.train_misc, b2, c2))

        l = Table(
            box=None,
            expand=True,
        )
        l.add_column(f"{c1}Losses", justify="left", width=16)
        l.add_column(f"{c1}Value", justify="right", width=8)
        for metric, value in self.losses.items():
            l.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")

        monitor = Table(box=None, expand=True, pad_edge=False)
        monitor.add_row(s, p, l)
        dashboard.add_row(monitor)

        table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(table)
        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        table.add_row(left, right)
        left.add_column(f"{c1}User Stats", justify="left", width=20)
        left.add_column(f"{c1}Value", justify="right", width=10)
        right.add_column(f"{c1}User Stats", justify="left", width=20)
        right.add_column(f"{c1}Value", justify="right", width=10)
        i = 0

        if self.stats:
            self.last_stats = self.stats

        for metric, value in (self.stats or self.last_stats).items():
            try:  # Discard non-numeric values
                int(value)
            except:
                continue

            u = left if i % 2 == 0 else right
            u.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")
            i += 1
            if i == 30:
                break

        if clear:
            console.clear()

        with console.capture() as capture:
            console.print(dashboard)

        print("\033[0;0H" + capture.get())


def compute_puff_advantage(
    values, rewards, terminals, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
):
    """CUDA kernel for puffer advantage with automatic CPU fallback. You need
    nvcc (in cuda-dev-tools or in a cuda-dev docker base) for PufferLib to
    compile the fast version."""

    device = values.device
    if not ADVANTAGE_CUDA:
        values = values.cpu()
        rewards = rewards.cpu()
        terminals = terminals.cpu()
        ratio = ratio.cpu()
        advantages = advantages.cpu()

    torch.ops.pufferlib.compute_puff_advantage(
        values, rewards, terminals, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
    )

    if not ADVANTAGE_CUDA:
        return advantages.to(device)

    return advantages


def abbreviate(num, b2, c2):
    if num < 1e3:
        return str(num)
    elif num < 1e6:
        return f"{num / 1e3:.1f}K"
    elif num < 1e9:
        return f"{num / 1e6:.1f}M"
    elif num < 1e12:
        return f"{num / 1e9:.1f}B"
    else:
        return f"{num / 1e12:.2f}T"


def duration(seconds, b2, c2):
    if seconds < 0:
        return f"{b2}0{c2}s"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{b2}{h}{c2}h {b2}{m}{c2}m {b2}{s}{c2}s" if h else f"{b2}{m}{c2}m {b2}{s}{c2}s" if m else f"{b2}{s}{c2}s"


def fmt_perf(name, color, delta_ref, prof, b2, c2):
    percent = 0 if delta_ref == 0 else int(100 * prof["buffer"] / delta_ref - 1e-5)
    return f"{color}{name}", duration(prof["elapsed"], b2, c2), f"{b2}{percent:2d}{c2}%"


def dist_sum(value, device):
    if not torch.distributed.is_initialized():
        return value

    tensor = torch.tensor(value, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.item()


def dist_mean(value, device):
    if not torch.distributed.is_initialized():
        return value

    return dist_sum(value, device) / torch.distributed.get_world_size()


class Profile:
    def __init__(self, frequency=5):
        self.profiles = defaultdict(lambda: defaultdict(float))
        self.frequency = frequency
        self.stack = []

    def __iter__(self):
        return iter(self.profiles.items())

    def __getattr__(self, name):
        return self.profiles[name]

    def __call__(self, name, epoch, nest=False):
        if epoch % self.frequency != 0:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        tick = time.time()
        if len(self.stack) != 0 and not nest:
            self.pop(tick)

        self.stack.append(name)
        self.profiles[name]["start"] = tick

    def pop(self, end):
        profile = self.profiles[self.stack.pop()]
        delta = end - profile["start"]
        profile["elapsed"] += delta
        profile["delta"] += delta

    def end(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.time()
        for i in range(len(self.stack)):
            self.pop(end)

    def clear(self):
        for prof in self.profiles.values():
            if prof["delta"] > 0:
                prof["buffer"] = prof["delta"]
                prof["delta"] = 0


class Utilization(Thread):
    def __init__(self, delay=1, maxlen=20):
        super().__init__()
        self.cpu_mem = deque([0], maxlen=maxlen)
        self.cpu_util = deque([0], maxlen=maxlen)
        self.gpu_util = deque([0], maxlen=maxlen)
        self.gpu_mem = deque([0], maxlen=maxlen)
        self.stopped = False
        self.delay = delay
        self.start()

    def run(self):
        while not self.stopped:
            self.cpu_util.append(100 * psutil.cpu_percent() / psutil.cpu_count())
            mem = psutil.virtual_memory()
            self.cpu_mem.append(100 * mem.active / mem.total)
            if torch.cuda.is_available():
                # Monitoring in distributed crashes nvml
                if torch.distributed.is_initialized():
                    time.sleep(self.delay)
                    continue

                self.gpu_util.append(torch.cuda.utilization())
                free, total = torch.cuda.mem_get_info()
                self.gpu_mem.append(100 * (total - free) / total)
            else:
                self.gpu_util.append(0)
                self.gpu_mem.append(0)

            time.sleep(self.delay)

    def stop(self):
        self.stopped = True


def downsample(arr, m):
    if len(arr) < m:
        return arr

    if m == 0:
        return [arr[-1]]

    orig_arr = arr
    last = arr[-1]
    arr = arr[:-1]
    arr = np.array(arr)
    n = len(arr)
    n = (n // m) * m
    arr = arr[-n:]
    downsampled = arr.reshape(m, -1).mean(axis=1)
    return np.concatenate([downsampled, [last]])


class NoLogger:
    def __init__(self, args):
        self.run_id = str(int(100 * time.time()))

    def log(self, logs, step):
        pass

    def close(self, model_path):
        pass


class NeptuneLogger:
    def __init__(self, args, load_id=None, mode="async"):
        import neptune as nept

        neptune_name = args["neptune_name"]
        neptune_project = args["neptune_project"]
        neptune = nept.init_run(
            project=f"{neptune_name}/{neptune_project}",
            capture_hardware_metrics=False,
            capture_stdout=False,
            capture_stderr=False,
            capture_traceback=False,
            with_id=load_id,
            mode=mode,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.run_id = neptune._sys_id
        self.neptune = neptune
        for k, v in pufferlib.unroll_nested_dict(args):
            neptune[k].append(v)

    def log(self, logs, step):
        for k, v in logs.items():
            self.neptune[k].append(v, step=step)

    def close(self, model_path):
        self.neptune["model"].track_files(model_path)
        self.neptune.stop()

    def download(self):
        self.neptune["model"].download(destination="artifacts")
        return f"artifacts/{self.run_id}.pt"


class WandbLogger:
    def __init__(self, args, load_id=None, resume="allow"):
        import wandb

        run_name = args.get("wandb_run_name", None)
        wandb.init(
            id=load_id or wandb.util.generate_id(),
            name=run_name,
            project=args["wandb_project"],
            group=args["wandb_group"],
            allow_val_change=True,
            save_code=False,
            resume=resume,
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.wandb = wandb
        self.run_id = wandb.run.id

    def log(self, logs, step):
        self.wandb.log(logs, step=step)

    def close(self, model_path):
        artifact = self.wandb.Artifact(self.run_id, type="model")
        artifact.add_file(model_path)
        self.wandb.run.log_artifact(artifact)
        self.wandb.finish()

    def download(self):
        artifact = self.wandb.use_artifact(f"{self.run_id}:latest")
        data_dir = artifact.download()
        model_file = max(os.listdir(data_dir))
        return f"{data_dir}/{model_file}"


def _curriculum_stage1_enabled(spec):
    """Waymo stage 1 is on unless [curriculum] stage1 is false."""
    if not spec or "stage1" not in spec:
        return True
    value = spec.get("stage1")
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no")
    return bool(value)


def _prepare_curriculum_start(args):
    """Load Carla immediately when stage 1 is turned off in the ini.

    The same [stage2] override runs when a normal curriculum crosses the
    score threshold. Episode length starts at episode_length_start and
    then grows with training progress from step 0.
    """
    spec = args.get("curriculum") or {}
    if _curriculum_stage1_enabled(spec):
        return
    stage2 = args.get("stage2") or {}
    if not stage2:
        raise RuntimeError("curriculum stage1 is off, and [stage2] is empty")
    # Density growth writes spawn counts back into env. A later sweep trial
    # has to start from the original Carla setup, not the previous trial's end.
    if "curriculum_base_env" not in args:
        args["curriculum_base_env"] = dict(args["env"])
    else:
        args["env"] = dict(args["curriculum_base_env"])
    start = int(spec.get("episode_length_start", stage2.get("episode_length", 110)))
    merged = dict(stage2)
    merged["episode_length"] = start
    args["env"].update(merged)
    args["curriculum_stage"] = 2


def train(env_name, args=None, vecenv=None, policy=None, logger=None):
    args = args or load_config(env_name)
    _prepare_curriculum_start(args)

    # Assume TorchRun DDP is used if LOCAL_RANK is set
    if "LOCAL_RANK" in os.environ:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        print("World size", world_size)
        master_addr = os.environ.get("MASTER_ADDR", "localhost")
        master_port = os.environ.get("MASTER_PORT", "29500")
        local_rank = int(os.environ["LOCAL_RANK"])
        print(f"rank: {local_rank}, MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")
        torch.cuda.set_device(local_rank)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)

    if args["rnn_name"] is None:
        args["env"]["uses_memory"] = False
        args["env"]["memory_size"] = 0
    else:
        args["env"]["uses_memory"] = True
        args["env"]["memory_size"] = args["train"]["rollout_horizon"]

    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv, env_name)

    if "LOCAL_RANK" in os.environ:
        args["train"]["device"] = torch.cuda.current_device()
        torch.distributed.init_process_group(backend="nccl", world_size=world_size)
        policy = policy.to(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[local_rank], output_device=local_rank)
        if hasattr(policy, "lstm"):
            # model.lstm = policy.lstm
            model.hidden_size = policy.hidden_size

        model.forward_eval = policy.forward_eval
        policy = model.to(local_rank)

    if args["neptune"]:
        logger = NeptuneLogger(args)
    elif args["wandb"]:
        logger = WandbLogger(args)

    train_config = dict(**args["train"], env=env_name, eval=args.get("eval", {}))
    pufferl = PuffeRL(train_config, vecenv, policy, logger, full_args=args)

    all_logs = []
    while pufferl.global_step < train_config["total_timesteps"]:
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        pufferl.evaluate()
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        logs = pufferl.train()

        if logs is not None:
            if pufferl.global_step > 0.20 * train_config["total_timesteps"]:
                all_logs = [logs]

    # Final eval. You can reset the env here, but depending on
    # your env, this can skew data (i.e. you only collect the shortest
    # rollouts within a fixed number of epochs)
    i = 0
    stats = {}
    while i < 32 or not stats:
        stats = pufferl.evaluate()
        i += 1

    logs = pufferl.mean_and_log()
    if logs is not None:
        all_logs.append(logs)

    pufferl.print_dashboard()
    model_path = pufferl.close()
    pufferl.logger.close(model_path)
    return all_logs


def eval(env_name, args=None, vecenv=None, policy=None):
    """Evaluate a policy."""

    args = args or load_config(env_name)
    args["env"]["termination_mode"] = 0

    wosac_enabled = args["eval"]["wosac_realism_eval"]

    if wosac_enabled:
        args["env"]["map_dir"] = args["eval"]["map_dir"]
        dataset_name = args["env"]["map_dir"].split("/")[-1]

        print(f"Running WOSAC realism evaluation with {dataset_name} dataset.\n")
        from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

        backend = args["eval"]["backend"]
        assert backend == "PufferEnv" or not wosac_enabled, "WOSAC evaluation only supports PufferEnv backend."

        # Configure environment for WOSAC
        args["vec"] = dict(backend=backend, num_envs=1)
        args["env"]["init_mode"] = args["eval"]["wosac_init_mode"]
        args["env"]["control_mode"] = args["eval"]["wosac_control_mode"]
        args["env"]["init_steps"] = args["eval"]["wosac_init_steps"]
        args["env"]["goal_behavior"] = args["eval"]["wosac_goal_behavior"]
        args["env"]["goal_radius"] = args["eval"]["wosac_goal_radius"]

        # Batch size configuration
        num_scenes_per_batch = args["eval"]["wosac_batch_size"]
        args["env"]["num_agents"] = num_scenes_per_batch * 10
        args["env"]["num_maps"] = args["eval"]["wosac_scenario_pool_size"]

        # Create environment and policy
        vecenv = vecenv or load_env(env_name, args)
        policy = policy or load_policy(args, vecenv, env_name)

        # Make eval class instance
        evaluator = WOSACEvaluator(args)

        # Obtain scores
        df_results = evaluator.evaluate(args, vecenv, policy)

        # Average results over scenarios
        results_dict = df_results.mean().to_dict()
        results_dict["total_num_agents"] = df_results["num_agents_per_scene"].sum()
        results_dict["total_unique_scenarios"] = df_results.index.unique().shape[0]
        results_dict["realism_meta_score_std"] = df_results["realism_meta_score"].std()
        results_dict = {k: v.item() if hasattr(v, "item") else v for k, v in results_dict.items()}

        import json

        print("\nWOSAC_METRICS_START")
        print(json.dumps(results_dict))
        print("WOSAC_METRICS_END")
        vecenv.close()
        return results_dict

    else:  # Standard evaluation: Render
        backend = args["vec"]["backend"]
        if backend != "PufferEnv":
            backend = "Serial"

        args["vec"] = dict(backend=backend, num_envs=1)

        # Create environment and policy
        vecenv = vecenv or load_env(env_name, args)
        policy = policy or load_policy(args, vecenv, env_name)

        # Reset environment
        ob, info = vecenv.reset()
        driver = vecenv.driver_env
        num_agents = vecenv.observation_space.shape[0]
        device = args["train"]["device"]

        state = {}
        if args["train"]["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
            )

        if driver.render_mode == 1:
            max_frames = 91
            frame_count = 0

        while True:
            driver.render(env_id=0)

            with torch.no_grad():
                ob = torch.as_tensor(ob).to(device)
                logits, value = policy.forward_eval(ob, state)

                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)

                action = action.cpu().numpy().reshape(vecenv.action_space.shape)

            if isinstance(logits, torch.distributions.Normal):
                action = np.clip(action, vecenv.action_space.low, vecenv.action_space.high)

            obs, reward, terminal, truncated, info = vecenv.step(action)

            if driver.render_mode == 1:
                frame_count += 1
                if frame_count >= max_frames or terminal.all() or truncated.all():
                    break

        vecenv.close()


def verify(env_name, args=None, vecenv=None):
    """Verify human demonstrations or BC policy behavior."""

    args = args or load_config(env_name)
    args["env"]["termination_mode"] = 0

    # Determine verification mode: "bc_policy", "expert_replay", or "inferred_expert_actions"
    verify_mode = "inferred_expert_actions"  # args.get("verify_mode", "inferred_expert_actions")

    if verify_mode == "bc_policy":
        # BC policy controls all agents directly
        args["env"]["control_mode"] = "control_agents"
        args["env"]["reg_mode"] = "kl_anchor"  # Needed to trigger BC loading
        args["env"]["control_mode"] = "control_agents"
        args["env"]["fix_lambdas"] = True
        args["env"]["fix_rewards"] = True
        args["env"]["lambda_value"] = 0.0
        args["env"]["reward_vehicle_collision"] = -1.0
        args["env"]["reward_offroad_collision"] = -1.0
        args["env"]["reward_goal"] = 1.0
    else:
        # Options: "expert_replay", "inferred_expert_actions"
        args["env"]["control_mode"] = verify_mode

    backend = args["vec"]["backend"]
    if backend != "PufferEnv":
        backend = "Serial"

    args["vec"] = dict(backend=backend, num_envs=1)

    vecenv = vecenv or load_env(env_name, args)

    ob, info = vecenv.reset()
    driver = vecenv.driver_env

    if verify_mode == "bc_policy":
        # Load BC policy via the existing regularization strategy
        device = args["train"]["device"]
        bc_policy, _ = driver._init_regularization_strategy(device=device)
        if bc_policy is None:
            raise RuntimeError(
                "Failed to load BC policy. Ensure anchor_cpt_path is set and a trained BC checkpoint exists."
            )
        bc_policy.eval()
    else:
        # Populate inferred trajectory arrays for visualization
        driver._prepare_human_data()

    num_agents = vecenv.observation_space.shape[0]
    device = args["train"]["device"]

    if driver.render_mode == 1:
        max_frames = 91
        frame_count = 0

    while True:
        driver.render(draw_traces=True)

        if verify_mode == "bc_policy":
            with torch.no_grad():
                ob_tensor = torch.as_tensor(ob).to(device)
                logits_list = bc_policy.get_action_dist_logits(ob_tensor)

                if len(logits_list) == 1:
                    # Joint action space (classic dynamics)
                    action = torch.argmax(logits_list[0], dim=-1, keepdim=True)
                else:
                    # Multi-head (delta_local)
                    action = torch.stack([torch.argmax(l, dim=-1) for l in logits_list], dim=-1)

                action = action.cpu().numpy().reshape(vecenv.action_space.shape)
        else:
            # Expert replay / inferred expert actions: env handles actions internally, just need a shape
            action = vecenv.action_space.sample()

        ob, reward, done, truncated, info = vecenv.step(action)

        if driver.render_mode == 1:
            frame_count += 1
            if frame_count >= max_frames or done.all() or truncated.all():
                break

    vecenv.close()


def sweep(args=None, env_name=None):
    args = args or load_config(env_name)
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Sweeps require either wandb or neptune")

    method = args["sweep"].pop("method")
    try:
        sweep_cls = getattr(pufferlib.sweep, method)
    except:
        raise pufferlib.APIUsageError(f"Invalid sweep method {method}. See pufferlib.sweep")

    sweep = sweep_cls(args["sweep"])
    points_per_run = args["sweep"]["downsample"]
    target_key = f"{args['sweep']['metric']}"
    last_n = 5  # Points to use

    for i in range(args["max_runs"]):
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sweep.suggest(args)

        total_timesteps = args["train"]["total_timesteps"]
        all_logs = train(env_name, args=args)
        all_logs = [e for e in all_logs if target_key in e]
        scores = downsample([log[target_key] for log in all_logs][-last_n:], points_per_run)
        costs = downsample([log["uptime"] for log in all_logs], points_per_run)
        timesteps = downsample([log["agent_steps"] for log in all_logs], points_per_run)

        if len(scores) > 0:
            print(f"Run {i + 1} | {target_key} avg: {np.mean(scores):.4f}")
        for score, cost, timestep in zip(scores, costs, timesteps):
            args["train"]["total_timesteps"] = timestep
            sweep.observe(args, score, cost)

        # Prevent logging final eval steps as training steps
        args["train"]["total_timesteps"] = total_timesteps


def controlled_exp(env_name, args=None):
    """Run experiments with all combinations of specified parameter values."""
    import itertools
    from copy import deepcopy

    args = args or load_config(env_name)
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Targeted experiments require either wandb or neptune")

    if "controlled_exp" not in args:
        raise pufferlib.APIUsageError("No [controlled_exp.*] sections found in config")

    # Extract parameters from controlled_exp namespace
    params = {}
    for section, section_config in args["controlled_exp"].items():
        if isinstance(section_config, dict):
            for param, param_config in section_config.items():
                if isinstance(param_config, dict) and "values" in param_config:
                    processed_values = []
                    for val in param_config["values"]:
                        if isinstance(val, str) and val == "None":
                            processed_values.append(None)
                        else:
                            processed_values.append(val)
                    params[f"{section}.{param}"] = processed_values

    if not params:
        raise pufferlib.APIUsageError("No parameters with 'values' lists found in [controlled_exp.*] sections")

    keys = list(params.keys())
    combinations = list(itertools.product(*[params[k] for k in keys]))

    print(f"Running a total of {len(combinations)} experiments with parameters: {keys}")

    for i, combo in enumerate(combinations, 1):
        exp_args = deepcopy(args)

        for key, value in zip(keys, combo):
            section, param = key.split(".")
            exp_args[section][param] = value

        # Create descriptive name (exclude map_dir)
        run_name_parts = []
        for key, value in zip(keys, combo):
            param_name = key.split(".")[-1]
            if param_name == "map_dir":
                continue
            if value is None:
                value_str = "None"
            elif isinstance(value, bool):
                value_str = str(value)
            elif isinstance(value, (int, float)):
                value_str = str(value)
            else:
                value_str = str(value)
            run_name_parts.append(f"{param_name}={value_str}")

        exp_name = "_".join(run_name_parts)
        exp_args["wandb_run_name"] = f"{exp_name}"

        print(f"\nExperiment {i}/{len(combinations)}: {dict(zip(keys, combo))}")

        train(env_name, args=exp_args)

    print(f"\n✓ Completed all {len(combinations)} experiments")


def sanity(env_name, args=None):
    args = args or load_config(env_name)
    base_dir = Path(__file__).resolve().parent / "resources" / "drive" / "sanity"
    json_dir = base_dir / "sanity_jsons"
    binary_dir = base_dir / "sanity_binaries"

    available_maps = {p.stem: p for p in json_dir.glob("*.json")}
    selected = args.get("sanity_maps")
    if isinstance(selected, str):
        selected = [selected]

    if selected:
        missing = [name for name in selected if name not in available_maps]
        if missing:
            raise pufferlib.APIUsageError(f"Unknown sanity maps: {', '.join(sorted(missing))}")
        chosen = [(name, available_maps[name]) for name in selected]
    else:
        chosen = sorted(available_maps.items())

    if not chosen:
        raise pufferlib.APIUsageError(f"No sanity maps found in {json_dir}")

    from pufferlib.ocean.drive.drive import load_map

    binary_dir.mkdir(parents=True, exist_ok=True)
    binaries = []
    for idx, (name, json_path) in enumerate(chosen):
        output_path = binary_dir / f"{name}.bin"
        load_map(str(json_path), idx, str(output_path))
        binaries.append((name, output_path))

    runs = []
    for name, binary in binaries:
        map_zero = binary_dir / "map_000.bin"
        shutil.copy2(binary, map_zero)

        run_args = {
            **args,
            "env": {**args["env"], "num_maps": 1, "map_dir": str(binary_dir)},
            "train": {**args["train"], "render_map": str(map_zero)},
        }
        if run_args.get("wandb"):
            run_args["wandb_name"] = name

        print(f"Running sanity map '{name}' from {binary.name}")
        run_logs = train(env_name=env_name, args=run_args)
        runs.append({"map": name, "logs": run_logs})

    print("Sanity checklist:")
    for entry in runs:
        name = entry["map"]
        logs = entry.get("logs") or []
        final = logs[-1] if logs else {}
        score = final.get("environment/score")
        if score is None:
            status = "unknown (no score)"
        elif score >= 0.95:
            status = "✅ Solved"
        else:
            status = "❌ unsolved"
        print(f" - {name}: {status} (score={score})")

    return runs


def profile(args=None, env_name=None, vecenv=None, policy=None):
    args = load_config()
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    train_config = dict(**args["train"], env=args["env_name"], tag=args["tag"])
    pufferl = PuffeRL(train_config, vecenv, policy, neptune=args["neptune"], wandb=args["wandb"])

    from torch.profiler import profile, record_function, ProfilerActivity

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function("model_inference"):
            for _ in range(10):
                stats = pufferl.evaluate()
                pufferl.train()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
    prof.export_chrome_trace("trace.json")


def export(args=None, env_name=None, vecenv=None, policy=None, path=None, silent=False):
    args = args or load_config(env_name)
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    weights = []
    for name, param in policy.named_parameters():
        weights.append(param.data.cpu().numpy().flatten())
        if not silent:
            print(name, param.shape, param.data.cpu().numpy().ravel()[0])

    weights = np.concatenate(weights)
    if path is None:
        path = f"pufferlib/resources/drive/{args['env_name']}_weights.bin"

    weights.tofile(path)

    if not silent:
        print(f"Saved {len(weights)} weights to {path}")


def autotune(args=None, env_name=None, vecenv=None, policy=None):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    env_name = args["env_name"]
    make_env = env_module.env_creator(env_name)
    pufferlib.vector.autotune(make_env, batch_size=args["train"]["env_batch_size"])


def load_env(env_name, args):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    make_env = env_module.env_creator(env_name)
    return pufferlib.vector.make(make_env, env_kwargs=args["env"], **args["vec"])


def _load_state_dict(checkpoint, device):
    """Handle both bare state dicts and new checkpoint dicts."""
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def load_policy(args, vecenv, env_name=""):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)

    device = args["train"]["device"]
    policy_cls = getattr(env_module.torch, args["policy_name"])
    policy = policy_cls(vecenv.driver_env, **args["policy"])

    rnn_name = args["rnn_name"]
    if rnn_name is not None:
        rnn_cls = getattr(env_module.torch, args["rnn_name"])
        policy = rnn_cls(vecenv.driver_env, policy, **args["rnn"])

    policy = policy.to(device)

    load_id = args["load_id"]
    if load_id is not None:
        if args["neptune"]:
            path = NeptuneLogger(args, load_id, mode="read-only").download()
        elif args["wandb"]:
            path = WandbLogger(args, load_id).download()
        else:
            raise pufferlib.APIUsageError("No run id provided for eval")

        checkpoint = torch.load(load_path, map_location=device, weights_only=False)
        policy.load_state_dict(_load_state_dict(checkpoint, device))

    load_path = args["load_model_path"]
    if load_path == "latest":
        load_path = max(glob.glob(f"experiments/{env_name}*.pt"), key=os.path.getctime)

    if load_path is not None:
        checkpoint = torch.load(load_path, map_location=device, weights_only=False)
        policy.load_state_dict(_load_state_dict(checkpoint, device))
        # state_path = os.path.join(*load_path.split('/')[:-1], 'state.pt')
        # optim_state = torch.load(state_path)['optimizer_state_dict']
        # pufferl.optimizer.load_state_dict(optim_state)

    return policy


def load_config(env_name, config_dir=None):
    parser = argparse.ArgumentParser(
        description=f":blowfish: PufferLib [bright_cyan]{pufferlib.__version__}[/]"
        " demo options. Shows valid args for your env and policy",
        formatter_class=RichHelpFormatter,
        add_help=False,
    )
    parser.add_argument("--load-model-path", type=str, default=None, help="Path to a pretrained checkpoint")
    parser.add_argument(
        "--load-id", type=str, default=None, help="Kickstart/eval from from a finished Wandb/Neptune run"
    )
    parser.add_argument(
        "--render-mode", type=str, default="auto", choices=["auto", "human", "ansi", "rgb_array", "raylib", "None"]
    )
    parser.add_argument("--save-frames", type=int, default=0)
    parser.add_argument("--gif-path", type=str, default="eval.gif")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--max-runs", type=int, default=200, help="Max number of sweep runs")
    parser.add_argument("--wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--wandb-project", type=str, default="pufferlib")
    parser.add_argument("--wandb-group", type=str, default="debug")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="W&B display name for this run")
    parser.add_argument("--neptune", action="store_true", help="Use neptune for logging")
    parser.add_argument("--neptune-name", type=str, default="pufferai")
    parser.add_argument("--neptune-project", type=str, default="ablations")
    parser.add_argument("--local-rank", type=int, default=0, help="Used by torchrun for DDP")
    parser.add_argument("--tag", type=str, default=None, help="Tag for experiment")
    parser.add_argument("--sanity-maps", nargs="*", default=None, help="Optional list of sanity map base names to run")
    args = parser.parse_known_args()[0]

    if config_dir is None:
        puffer_dir = os.path.dirname(os.path.realpath(__file__))
    else:
        print("Using custom config dir:", config_dir)
        puffer_dir = config_dir

    # Load defaults and config
    puffer_config_dir = os.path.join(puffer_dir, "config/**/*.ini")
    puffer_default_config = os.path.join(puffer_dir, "config/default.ini")
    if env_name == "default":
        p = configparser.ConfigParser()
        p.read(puffer_default_config)
    else:
        for path in glob.glob(puffer_config_dir, recursive=True):
            p = configparser.ConfigParser()
            p.read([puffer_default_config, path])
            if env_name in p["base"]["env_name"].split():
                break
        else:
            raise pufferlib.APIUsageError("No config for env_name {}".format(env_name))

    # Dynamic help menu from config
    def puffer_type(value):
        try:
            return ast.literal_eval(value)
        except:
            return value

    for section in p.sections():
        for key in p[section]:
            fmt = f"--{key}" if section == "base" else f"--{section}.{key}"
            parser.add_argument(fmt.replace("_", "-"), default=puffer_type(p[section][key]), type=puffer_type)

    parser.add_argument(
        "-h", "--help", default=argparse.SUPPRESS, action="help", help="Show this help message and exit"
    )

    # Unpack to nested dict
    parsed = vars(parser.parse_args())
    args = defaultdict(dict)
    for key, value in parsed.items():
        next = args
        for subkey in key.split("."):
            prev = next
            next = next.setdefault(subkey, {})

        prev[subkey] = value

    args["train"]["use_rnn"] = args["rnn_name"] is not None
    return args


def main():
    err = "Usage: puffer [train, eval, sweep, controlled_exp, autotune, profile, export, sanity] [env_name] [optional args]. --help for more info"
    if len(sys.argv) < 3:
        raise pufferlib.APIUsageError(err)

    mode = sys.argv.pop(1)
    env_name = sys.argv.pop(1)
    if mode == "train":
        train(env_name=env_name)
    elif mode == "eval":
        eval(env_name=env_name)
    elif mode == "verify":
        verify(env_name=env_name)
    elif mode == "sweep":
        sweep(env_name=env_name)
    elif mode == "controlled_exp":
        controlled_exp(env_name=env_name)
    elif mode == "autotune":
        autotune(env_name=env_name)
    elif mode == "profile":
        profile(env_name=env_name)
    elif mode == "export":
        export(env_name=env_name)
    elif mode == "sanity":
        sanity(env_name=env_name)
    else:
        raise pufferlib.APIUsageError(err)


if __name__ == "__main__":
    main()
