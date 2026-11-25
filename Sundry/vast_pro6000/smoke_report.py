"""Verdict of one smoke run: resume, final model, single W&B run, logged metrics, epoch 6-10 speed and time split, GPU memory and CPU use."""

import argparse
import csv
import json
import os
import re
import statistics
import time

import torch
import wandb

WANDB_SYNC_RETRIES = 12
WANDB_SYNC_WAIT_SECONDS = 10
WARMUP_SECONDS = 120
PROFILE_EVERY_EPOCHS = 5
PHASES = ["env", "eval_forward", "eval_copy", "learn", "train_forward"]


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


def early_window(run):
    # rank 0 profiles every 5th epoch (x5), so its counters move at epochs 5, 10, ...; the first two moves bound epochs 6-10
    keys = ["uptime", "performance/eval"] + [f"performance/{phase}" for phase in PHASES]
    rows = sorted(run.history(keys=keys, samples=20000, pandas=False), key=lambda row: row["_step"])
    moved, previous_eval = [], 0.0
    for row in rows:
        if row["performance/eval"] != previous_eval:
            moved.append(row)
        previous_eval = row["performance/eval"]
    if len(moved) < 2:
        return None
    first, second = moved[0], moved[1]
    window = {phase: (second[f"performance/{phase}"] - first[f"performance/{phase}"]) / PROFILE_EVERY_EPOCHS for phase in PHASES}
    window["wall"] = (second["uptime"] - first["uptime"]) / PROFILE_EVERY_EPOCHS
    return window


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
    parser.add_argument("--option", required=True)
    parser.add_argument("--kill-resume", type=int, required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--rows-per-epoch", type=int, required=True)
    args = parser.parse_args()
    checks = []
    timing = dict(line.split() for line in open(os.path.join(args.run_dir, "timing.txt")))
    if args.kill_resume:
        resume_log = open(os.path.join(args.run_dir, args.log), errors="replace").read()
        resumed = re.search(r"Resumed training from .*?: epoch=(\d+), global_step=(\d+)", resume_log)
        resumed_steps = int(resumed.group(2)) * args.gpus if resumed else None
        checks.append(("phase 2 resumed mid-run from phase 1's checkpoint", resumed is not None and resumed_steps < args.total_steps,
                       f"epoch {resumed.group(1)}, {resumed_steps / 1e6:.0f}M of {args.total_steps / 1e6:.0f}M steps" if resumed else "no resume line"))
    state_path = os.path.join(args.run_dir, "trainer_state.pt")
    if os.path.exists(state_path):
        reached = torch.load(state_path, map_location="cpu", weights_only=False)["global_step"] * args.gpus
        checks.append(("reached the step target", reached >= args.total_steps, f"{reached / 1e6:.0f}M of {args.total_steps / 1e6:.0f}M"))
    else:
        checks.append(("reached the step target", False, "no trainer_state.pt"))
    checks.append(("final_model.pt written", os.path.exists(os.path.join(args.run_dir, "final_model.pt")), ""))

    sps_median, window = None, None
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
        if not args.kill_resume:
            window = early_window(run)
        if window:
            print(f"epochs 6-10: {window['wall']:.1f} s per epoch = {args.rows_per_epoch / window['wall'] / 1e3:.0f}K SPS; rank 0 seconds per epoch: "
                  + ", ".join(f"{phase} {window[phase]:.2f}" for phase in PHASES))
        if steady:
            sps_median = statistics.median(steady)
            print(f"SPS (summed over GPUs, second half of the run): median {sps_median / 1e3:.0f}K, "
                  f"range {min(steady) / 1e3:.0f}K-{max(steady) / 1e3:.0f}K")
        if lr and ent and kept:
            print(f"learning rate {lr[0][1]:.2e} -> {lr[-1][1]:.2e}, ent_coef last {ent[-1][1]:.5f}, "
                  f"kept fraction median {statistics.median(value for _, value in kept):.3f}")

    last_launch = int(timing.get("phase1_killed", timing["start"]))
    print(f"wall time {(int(timing['end']) - int(timing['start'])) / 60:.1f} min"
          + (f" (phase 1 killed after {(last_launch - int(timing['start'])) / 60:.1f} min)" if args.kill_resume else "")
          + (" -- stopped at the run cap" if "capped" in timing else ""))
    by_gpu, busy = monitor_summary(args.run_dir, last_launch + WARMUP_SECONDS)
    for gpu, stats in sorted(by_gpu.items()):
        util = statistics.mean(stats["util"]) if stats["util"] else float("nan")
        print(f"GPU {gpu}: peak memory {stats['peak_mib'] / 1024:.1f} of {stats['total_mib'] / 1024:.0f} GiB, mean utilization {util:.0f}%")
    if busy:
        print(f"busy CPU cores after warm-up: mean {statistics.mean(busy):.1f}")
    passed_all = all(passed for _, passed, _ in checks)
    summary = {
        "run_name": args.run_name, "option": args.option, "gpus": args.gpus, "kill_resume": args.kill_resume,
        "passed": passed_all, "capped": "capped" in timing, "finished_at": time.time(), "rows_per_epoch": args.rows_per_epoch,
        "early_window": window, "sps_median": sps_median,
        "gpu_peak_gib": {gpu: stats["peak_mib"] / 1024 for gpu, stats in by_gpu.items()},
        "busy_cores_mean": statistics.mean(busy) if busy else None,
    }
    json.dump(summary, open(os.path.join(args.run_dir, "summary.json"), "w"), indent=1)

    print("\nchecks:")
    for name, passed, detail in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}{'  (' + detail + ')' if detail else ''}")
    print("SMOKE PASSED" if passed_all else "SMOKE FAILED")


if __name__ == "__main__":
    main()
