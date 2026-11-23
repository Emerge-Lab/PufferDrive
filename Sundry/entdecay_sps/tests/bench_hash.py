"""Record or replay a 1024-car entdecay rollout; per-step sha1 of obs (mask tail included), rewards, terminals,
truncations, info logs and actions, plus the vecenv.step wall time.
usage: bench_hash.py record|replay <tag> <ckpt> <actions.npz> <out.json> <steps> [overrides...]
record: the e7630 policy (CPU, torch seed 5) samples actions; replay: steps the recorded actions and compares hashes."""
import hashlib
import json
import os
import statistics
import struct
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import pufferlib
import pufferlib.pufferl as P
import pufferlib.pytorch as PT
from pufferlib.config_schema import normalize_puffer_drive_config

MODE, TAG, CKPT, ACTIONS, OUT = sys.argv[1:6]
STEPS = int(sys.argv[6])
CONFIG = "puffer_drive_spline_werling_hybrid"
AGENTS = 1024
torch.manual_seed(5)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
with patch.object(sys, "argv", ["pufferl.py", *sys.argv[7:]]):
    args = P.load_config(CONFIG)
args["wandb"] = False
args["neptune"] = False
args["eval"] = None
args["train"]["device"] = "cpu"
args["vec"].update({"backend": "Serial", "num_envs": 1, "num_workers": 1, "batch_size": 1})
args = normalize_puffer_drive_config(args, "bench")
args["env"]["num_agents"] = AGENTS
vecenv = P.load_env("puffer_drive", args, seed=5)
obs, _ = vecenv.reset(seed=5)


def digest_arrays(*arrays):
    sha = hashlib.sha1()
    for array in arrays:
        sha.update(np.ascontiguousarray(array).tobytes())
    return sha.hexdigest()


def digest_infos(infos):
    sha = hashlib.sha1()
    for info in infos:
        flat = dict(pufferlib.unroll_nested_dict(info))
        for key in sorted(flat):
            value = flat[key]
            sha.update(key.encode())
            for item in np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel():
                sha.update(struct.pack("<d", float(item)))
    return sha.hexdigest()


parts = ["obs", "rewards", "terminals", "truncations", "infos"]
hashes = {name: [] for name in parts}
hashes["obs"].append(digest_arrays(obs))
for name in parts[1:]:
    hashes[name].append("")
info_steps = 0
event_counts = {"terminals": 0, "truncations": 0}
step_ms = []
if MODE == "record":
    policy = P.load_policy(args, vecenv)
    policy.load_state_dict(P.clean_policy_state_dict(torch.load(CKPT, map_location="cpu")), strict=True)
    policy.eval()
    actions = []
    with torch.no_grad():
        for step in range(STEPS):
            logits, _ = policy.forward_eval(torch.as_tensor(obs).float())
            action, _, _, _ = PT.sample_logits(logits)
            action = action.numpy().copy()
            actions.append(action)
            t0 = time.perf_counter()
            obs, rewards, terminals, truncations, infos = vecenv.step(action)
            step_ms.append((time.perf_counter() - t0) * 1e3)
            info_steps += bool(infos)
            event_counts["terminals"] += int(np.sum(terminals))
            event_counts["truncations"] += int(np.sum(truncations))
            for name, value in zip(parts, (obs, rewards, terminals, truncations)):
                hashes[name].append(digest_arrays(value))
            hashes["infos"].append(digest_infos(infos))
    actions = np.stack(actions)
    np.savez_compressed(ACTIONS, actions=actions, **{f"hash_{name}": np.array(hashes[name]) for name in parts})
    first_diff = {name: None for name in parts}
else:
    recorded = np.load(ACTIONS)
    actions = recorded["actions"]
    reference = {name: list(recorded[f"hash_{name}"]) for name in parts}
    assert len(actions) >= STEPS, (len(actions), STEPS)
    for step in range(STEPS):
        t0 = time.perf_counter()
        obs, rewards, terminals, truncations, infos = vecenv.step(actions[step])
        step_ms.append((time.perf_counter() - t0) * 1e3)
        info_steps += bool(infos)
        event_counts["terminals"] += int(np.sum(terminals))
        event_counts["truncations"] += int(np.sum(truncations))
        for name, value in zip(parts, (obs, rewards, terminals, truncations)):
            hashes[name].append(digest_arrays(value))
        hashes["infos"].append(digest_infos(infos))
    first_diff = {}
    for name in parts:
        diffs = [step for step in range(STEPS + 1) if hashes[name][step] != reference[name][step]]
        first_diff[name] = diffs[0] if diffs else None
result = {
    "mode": MODE, "tag": TAG, "steps": STEPS, "overrides": sys.argv[7:], "first_divergent_step": first_diff,
    "exact": all(value is None for value in first_diff.values()),
    "final_hash": digest_arrays(np.array([hashes[name][-1] for name in parts])),
    "actions_hash": digest_arrays(actions[:STEPS]), "info_steps": info_steps, "event_counts": event_counts,
    "step_ms_mean": statistics.mean(step_ms), "step_ms_median": statistics.median(step_ms),
    "window_step_ms_median": [statistics.median(step_ms[i:i + 100]) for i in range(0, len(step_ms), 100)],
}
json.dump(result, open(OUT, "w"), indent=1)
print(json.dumps(result, indent=1))
