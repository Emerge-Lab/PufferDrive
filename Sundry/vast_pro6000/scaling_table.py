"""Weak and strong scaling of the timed smoke runs (epochs 6-10) against the 1-GPU baseline, and their projection to a 100B run."""

import glob
import json
import os
import sys

TARGET_STEPS = 100e9
SCALED_PHASES = ["env", "eval_forward", "learn", "train_forward"]
# H100 entdecay_sps run (spline_werling_fix20b_hybf5_railcar_policyexit_entdecay_sps), rank 0 seconds per epoch:
# epochs 6-10, and epoch 11 to the end (19.55B); its own 6-10 window projects to 133K SPS against 136K measured
H100_EARLY = {"env": 13.249, "eval_forward": 3.379, "learn": 4.790, "train_forward": 3.593, "wall": 26.301}
H100_LATE = {"env": 10.831, "eval_forward": 3.278, "learn": 2.409, "train_forward": 1.851, "wall": 19.276}
H100_ROWS_PER_EPOCH = 20 * 1024 * 128


def latest_timed_summaries(runs_dir):
    latest = {}
    for path in glob.glob(os.path.join(runs_dir, "*", "summary.json")):
        summary = json.load(open(path))
        if summary["kill_resume"]:
            continue
        key = (summary["option"], summary["gpus"])
        if key not in latest or summary["finished_at"] > latest[key]["finished_at"]:
            latest[key] = summary
    return latest


def projected_epoch_seconds(window):
    unscaled_seconds = window["wall"] - sum(window[phase] for phase in SCALED_PHASES)
    return unscaled_seconds + sum(window[phase] * H100_LATE[phase] / H100_EARLY[phase] for phase in SCALED_PHASES)


def scaling_text(option, gpus, early_sps, baseline_sps):
    if (option, gpus) == ("A", 1):
        return "baseline"
    if baseline_sps is None:
        return "no 1-GPU baseline yet"
    if option == "A":
        return f"weak: {early_sps / (gpus * baseline_sps):.0%} of {gpus} x baseline"
    speedup = early_sps / baseline_sps
    return f"strong: {speedup:.2f}x on the same batch ({speedup / gpus:.0%} of ideal)"


def main(runs_dir):
    latest = latest_timed_summaries(runs_dir)
    if not latest:
        sys.exit(f"no timed-run summary.json under {runs_dir}")
    early_sps = {key: s["rows_per_epoch"] / s["early_window"]["wall"] for key, s in latest.items() if s["early_window"]}
    baseline_sps = early_sps.get(("A", 1))
    h100_early_sps = H100_ROWS_PER_EPOCH / H100_EARLY["wall"]
    print(f"{'run':9s} {'SPS 6-10':>8s} {'per GPU vs H100':>15s}  {'scaling (epochs 6-10)':48s} {'projected SPS':>13s} {'100B hours':>10s}"
          + "".join(f" {phase:>13s}" for phase in SCALED_PHASES))
    for (option, gpus), summary in sorted(latest.items(), key=lambda item: (item[0][1], item[0][0])):
        label = f"{option}@{gpus}gpu" + ("" if summary["passed"] else "!")
        window = summary["early_window"]
        if not window:
            print(f"{label:9s} no epoch 6-10 window (run stopped before epoch 10?)")
            continue
        sps = early_sps[(option, gpus)]
        projected_sps = summary["rows_per_epoch"] / projected_epoch_seconds(window)
        print(f"{label:9s} {sps / 1e3:7.0f}K {sps / gpus / h100_early_sps:14.2f}x  {scaling_text(option, gpus, sps, baseline_sps):48s} "
              f"{projected_sps / 1e3:12.0f}K {TARGET_STEPS / projected_sps / 3600:10.0f}"
              + "".join(f" {window[phase]:12.2f}s" for phase in SCALED_PHASES))
    print("\n'!' = the run failed a check. Phase columns: rank 0 seconds per epoch, epochs 6-10.")
    print("Projection: each phase scaled by the H100 run's own late/early ratio (env 0.82, forward 0.97, learn 0.50, train forward 0.52).")


if __name__ == "__main__":
    main(sys.argv[1])
