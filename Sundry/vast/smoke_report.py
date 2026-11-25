"""Verdict of one smoke run: resume, final model, single W&B run, logged metrics and SPS, GPU memory and CPU use."""

import argparse
import csv
import os
import re
import statistics
import time

import torch
import wandb

WANDB_SYNC_RETRIES = 12
WANDB_SYNC_WAIT_SECONDS = 10
WARMUP_SECONDS = 120


def wandb_run(entity, run_name):
    api = wandb.Api(timeout=60)
    for _ in range(WANDB_SYNC_RETRIES):
        runs = list(api.runs(f"{entity}/pufferdrive", filters={"display_name": run_name}))
        if runs and runs[0].state != "running":
            return runs
        time.sleep(WANDB_SYNC_WAIT_SECONDS)
    return runs


def history(run, key):
    rows = run.history(keys=[key], samples=20000, pandas=False)
    return [(row["_step"], row[key]) for row in rows if row.get(key) is not None]


def monitor_summary(run_dir, steady_after):
    by_gpu = {}
    busy = []
    for row in csv.DictReader(open(os.path.join(run_dir, "monitor.csv"))):
        gpu = by_gpu.setdefault(row["gpu"], {"peak_mib": 0, "util": [], "total_mib": int(row["memory_total_mib"])})
        gpu["peak_mib"] = max(gpu["peak_mib"], int(row["memory_used_mib"]))
        if int(row["time"]) >= steady_after:
            gpu["util"].append(float(row["gpu_util_pct"]))
            if row["gpu"] == "0" and row["busy_cores"]:
                busy.append(float(row["busy_cores"]))
    return by_gpu, busy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    args = parser.parse_args()
    checks = []
    timing = dict(line.split() for line in open(os.path.join(args.run_dir, "timing.txt")))
    phase2_log = open(os.path.join(args.run_dir, "phase2.log"), errors="replace").read()
    resumed = re.search(r"Resumed training from .*?: epoch=(\d+), global_step=(\d+)", phase2_log)
    checks.append(("phase 2 resumed from phase 1's checkpoint", resumed is not None,
                   f"epoch {resumed.group(1)}, {int(resumed.group(2)) * args.gpus / 1e6:.0f}M steps" if resumed else "no resume line"))
    state = torch.load(os.path.join(args.run_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
    reached = state["global_step"] * args.gpus
    checks.append(("reached the step target", reached >= args.total_steps, f"{reached / 1e6:.0f}M of {args.total_steps / 1e6:.0f}M"))
    checks.append(("final_model.pt written", os.path.exists(os.path.join(args.run_dir, "final_model.pt")), ""))

    runs = wandb_run(os.environ["WANDB_ENTITY"], args.run_name)
    checks.append(("exactly one W&B run (rank 0 only)", len(runs) == 1, f"{len(runs)} runs"))
    if runs:
        run = runs[0]
        checks.append(("W&B run finished", run.state == "finished", run.state))
        sps = history(run, "SPS")
        steady = [value for step, value in sps if step >= args.total_steps // 2 and value > 0]
        lr = history(run, "learning_rate")
        ent = history(run, "losses/ent_coef")
        kept = history(run, "losses/kept_fraction")
        goals = history(run, "environment/num_goals_reached")
        checks.append(("W&B has SPS, LR, entropy, kept fraction, env metrics", all([sps, lr, ent, kept, goals]),
                       f"{len(sps)} SPS points, {len(goals)} env points"))
        if steady:
            print(f"SPS (summed over GPUs, second half of the run): median {statistics.median(steady) / 1e3:.0f}K, "
                  f"range {min(steady) / 1e3:.0f}K-{max(steady) / 1e3:.0f}K")
        if lr and ent and kept:
            print(f"learning rate {lr[0][1]:.2e} -> {lr[-1][1]:.2e}, ent_coef last {ent[-1][1]:.5f}, "
                  f"kept fraction median {statistics.median(value for _, value in kept):.3f}")

    phase1_seconds = int(timing["phase1_killed"]) - int(timing["phase1_start"])
    phase2_seconds = int(timing["phase2_end"]) - int(timing["phase1_killed"])
    print(f"phase 1 {phase1_seconds / 60:.1f} min (killed), phase 2 {phase2_seconds / 60:.1f} min (resume to the end)")
    by_gpu, busy = monitor_summary(args.run_dir, int(timing["phase1_killed"]) + WARMUP_SECONDS)
    for gpu, stats in sorted(by_gpu.items()):
        util = statistics.mean(stats["util"]) if stats["util"] else float("nan")
        print(f"GPU {gpu}: peak memory {stats['peak_mib'] / 1024:.1f} of {stats['total_mib'] / 1024:.0f} GiB, mean utilization {util:.0f}%")
    if busy:
        print(f"busy CPU cores during phase 2: mean {statistics.mean(busy):.1f}")

    print("\nchecks:")
    for name, passed, detail in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}{'  (' + detail + ')' if detail else ''}")
    print("SMOKE PASSED" if all(passed for _, passed, _ in checks) else "SMOKE FAILED")


if __name__ == "__main__":
    main()
