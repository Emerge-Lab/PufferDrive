"""GPU checks on a real entdecay rollout batch (e7630, 1024 cars, CPU env):
1. encoder LayerNorm returning the autocast dtype (ReLU after the bf16 cast) vs the base module: forward_eval logits/value
   and training forward + backward gradients, bitwise, under CUDA bf16 autocast;
2. observation copy from a multiprocessing RawArray (the Multiprocessing vecenv's buffer) pageable vs cudaHostRegister'ed:
   bytes equal, obs/max/min/mean stats equal, copy time.
usage: gpu_checks.py <ckpt> <out.json> [overrides...]"""
import copy
import ctypes
import json
import multiprocessing
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

import pufferlib.pufferl as P
import pufferlib.pytorch as PT
from pufferlib.config_schema import normalize_puffer_drive_config

CKPT, OUT = sys.argv[1:3]
DEV = "cuda"
STEPS = 10
with patch.object(sys, "argv", ["pufferl.py", *sys.argv[3:]]):
    args = P.load_config("puffer_drive_spline_werling_hybrid")
args["wandb"] = False
args["neptune"] = False
args["eval"] = None
args["train"]["device"] = DEV
args["vec"].update({"backend": "Serial", "num_envs": 1, "num_workers": 1, "batch_size": 1})
args = normalize_puffer_drive_config(args, "gpucheck")
args["env"]["num_agents"] = 1024
torch.manual_seed(5)
torch.set_float32_matmul_precision("high")
vecenv = P.load_env("puffer_drive", args, seed=5)
policy = P.load_policy(args, vecenv).to(DEV)
policy.load_state_dict(P.clean_policy_state_dict(torch.load(CKPT, map_location=DEV)), strict=True)
policy.eval()
amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
obs, _ = vecenv.reset(seed=5)
rows = []
with torch.no_grad():
    for step in range(STEPS):
        with amp:
            logits, _ = policy.forward_eval(torch.as_tensor(obs).to(DEV))
        action, _, _, _ = PT.sample_logits(P.logits_to_float(logits))
        rows.append(torch.as_tensor(obs).clone())
        obs, _, _, _, _ = vecenv.step(action.cpu().numpy())
batch = torch.cat(rows).to(DEV)
result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": int(batch.shape[0]), "obs_dim": int(batch.shape[1])}


class AutocastLayerNorm(nn.LayerNorm):
    def forward(self, x):
        normed = super().forward(x)
        if torch.is_autocast_enabled(x.device.type):
            return normed.to(torch.get_autocast_dtype(x.device.type))
        return normed


def relu_after_cast(module):
    patched = copy.deepcopy(module)
    swapped = 0
    for sub in patched.modules():
        if not isinstance(sub, nn.Sequential):
            continue
        for idx in range(len(sub) - 1):
            if type(sub[idx]) is nn.LayerNorm and isinstance(sub[idx + 1], nn.ReLU):
                norm = AutocastLayerNorm(sub[idx].normalized_shape, eps=sub[idx].eps).to(DEV)
                norm.load_state_dict(sub[idx].state_dict())
                sub[idx] = norm
                swapped += 1
    return patched, swapped


def flat(logits):
    return [factor.float() for factor in logits] if isinstance(logits, tuple) else [logits.float()]


patched, swapped = relu_after_cast(policy)
result["swapped_layer_norms"] = swapped
with torch.no_grad():
    with amp:
        base_logits, base_value = policy.forward_eval(batch)
        new_logits, new_value = patched.forward_eval(batch)
result["forward_eval_bitwise"] = all(torch.equal(a, b) for a, b in zip(flat(base_logits), flat(new_logits))) and torch.equal(base_value, new_value)
weights = None
grads = {}
for name, module in (("base", policy), ("patched", patched)):
    module.train()
    module.zero_grad(set_to_none=True)
    with amp:
        logits, value = module(batch, dict(action=None, lstm_h=None, lstm_c=None))
    factors = flat(P.logits_to_float(logits))
    if weights is None:
        generator = torch.Generator(device=DEV).manual_seed(11)
        weights = [torch.randn(f.shape, device=DEV, generator=generator) for f in factors]
    loss = sum((torch.nan_to_num(f, 0.0, 0.0, 0.0) * w).sum() for f, w in zip(factors, weights)) + value.float().sum()
    loss.backward()
    grads[name] = {key: p.grad.detach().clone() for key, p in module.named_parameters() if p.grad is not None}
    grads[name + "_outputs"] = [f.detach().clone() for f in factors] + [value.detach().float().clone()]
result["train_forward_bitwise"] = all(torch.equal(a, b) for a, b in zip(grads["base_outputs"], grads["patched_outputs"]))
mismatched = [key for key in grads["base"] if not torch.equal(grads["base"][key], grads["patched"][key])]
result["grad_tensors"] = len(grads["base"])
result["grad_tensors_mismatched"] = mismatched[:10]
result["grads_bitwise"] = not mismatched
result["max_abs_grad_diff"] = max(float((grads["base"][k] - grads["patched"][k]).abs().max()) for k in grads["base"])


def timed(fn, repeats=30):
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times[5:])


def train_step(module):
    module.zero_grad(set_to_none=True)
    with amp:
        logits, value = module(batch, dict(action=None, lstm_h=None, lstm_c=None))
    factors = flat(P.logits_to_float(logits))
    (sum((torch.nan_to_num(f, 0.0, 0.0, 0.0) * w).sum() for f, w in zip(factors, weights)) + value.float().sum()).backward()


def eval_step(module):
    with torch.no_grad(), amp:
        module.forward_eval(batch)


result["train_step_ms"] = {"base": timed(lambda: train_step(policy)), "patched": timed(lambda: train_step(patched))}
result["forward_eval_ms"] = {"base": timed(lambda: eval_step(policy)), "patched": timed(lambda: eval_step(patched))}

# 2. registered shared observation buffer
group_rows = 10240
host = batch[:group_rows].cpu().numpy() if batch.shape[0] >= group_rows else np.tile(batch.cpu().numpy(), (group_rows // batch.shape[0] + 1, 1))[:group_rows]
ctx = multiprocessing.get_context("fork")
raw = ctx.RawArray(ctypes.c_float, 2 * group_rows * host.shape[1])
shared = np.ndarray((2 * group_rows, host.shape[1]), dtype=np.float32, buffer=raw)
shared[:group_rows] = host
shared[group_rows:] = host[::-1]
view = shared[:group_rows]
stats_width = obs.shape[1] - getattr(vecenv.driver_env, "lattice_mask_features", 0)


def copy_and_stats():
    device_obs = torch.as_tensor(view).to(DEV, non_blocking=True)
    stats = torch.stack([device_obs[..., :stats_width].max(), device_obs[..., :stats_width].min(), device_obs[..., :stats_width].mean()])
    return device_obs, stats


pageable_obs, pageable_stats = copy_and_stats()
pageable_ms = timed(lambda: torch.as_tensor(view).to(DEV, non_blocking=True))
code = torch.cuda.cudart().cudaHostRegister(shared.ctypes.data, shared.nbytes, 0)
result["register_code"] = int(code)
result["view_is_pinned"] = bool(torch.as_tensor(view).is_pinned())
pinned_obs, pinned_stats = copy_and_stats()
torch.cuda.synchronize()
pinned_ms = timed(lambda: torch.as_tensor(view).to(DEV, non_blocking=True))
result["copy_bytes_equal"] = bool(torch.equal(pageable_obs, pinned_obs))
result["stats_equal"] = bool(torch.equal(pageable_stats, pinned_stats))
result["copy_mb"] = view.nbytes / 1e6
result["copy_ms"] = {"pageable": pageable_ms, "registered": pinned_ms}
result["unregister_code"] = int(torch.cuda.cudart().cudaHostUnregister(shared.ctypes.data))
json.dump(result, open(OUT, "w"), indent=1)
print(json.dumps(result, indent=1))
