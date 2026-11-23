"""Per segment and per arm: s/epoch, SPS and per-phase s/epoch from EPOCH_TIMING lines. Every segment resumes from the
same e7630 state, so arms are compared on the same epoch numbers (the 2560-step episode makes a 20-epoch cycle); the
first epochs after resume (startup) are dropped.
usage: parse_gpu_ab.py <run dir> "<segment order>" [first epoch kept, default 7633]"""
import json
import statistics
import sys
from collections import defaultdict

out, order = sys.argv[1], sys.argv[2].split()
FIRST_KEPT = int(sys.argv[3]) if len(sys.argv) > 3 else 7633
BATCH = 2621440
PHASES = ["eval", "env", "eval_forward", "eval_copy", "eval_misc", "train", "train_forward", "learn", "train_copy", "train_misc"]
arm_epoch_s = defaultdict(lambda: defaultdict(list))
arm_phase = defaultdict(lambda: defaultdict(float))
arm_phase_epochs = defaultdict(int)
for seg, arm in enumerate(order, start=1):
    path = f"{out}/seg{seg}_{arm}/log.txt"
    rows = [json.loads(l[len("EPOCH_TIMING "):]) for l in open(path, errors="replace") if l.startswith("EPOCH_TIMING ")]
    steady = [r for r in rows if r["epoch"] >= FIRST_KEPT - 1]
    if len(steady) < 3:
        print(f"seg {seg} {arm}: only {len(rows)} epochs")
        continue
    times = {b["epoch"]: b["wall"] - a["wall"] for a, b in zip(steady, steady[1:])}
    for epoch, seconds in times.items():
        arm_epoch_s[arm][epoch].append(seconds)
    span = len(steady) - 1
    for name in PHASES:
        arm_phase[arm][name] += steady[-1].get(name, 0.0) - steady[0].get(name, 0.0)
    arm_phase_epochs[arm] += span
    values = list(times.values())
    print(f"seg {seg} {arm:6s} epochs {min(times)}-{max(times)} ({len(values)})  median {statistics.median(values):6.2f} s/epoch  "
          f"mean {statistics.mean(values):6.2f}  SPS(median) {BATCH / statistics.median(values) / 1e3:6.1f}K")
print()
arms = list(arm_epoch_s)
common = sorted(set.intersection(*(set(arm_epoch_s[arm]) for arm in arms))) if arms else []
print(f"common epochs {common[0] if common else '-'}-{common[-1] if common else '-'} ({len(common)})")
for arm in arms:
    per_epoch = [statistics.mean(arm_epoch_s[arm][epoch]) for epoch in common]
    phases = " ".join(f"{name} {arm_phase[arm][name] / arm_phase_epochs[arm]:5.2f}" for name in PHASES)
    print(f"ARM {arm:6s} common-epoch median {statistics.median(per_epoch):6.2f} s/epoch  mean {statistics.mean(per_epoch):6.2f}  "
          f"SPS(mean) {BATCH / statistics.mean(per_epoch) / 1e3:6.1f}K  per-epoch phases (profiled epochs x5): {phases}")
if len(arms) >= 2:
    base = arms[0] if "base" not in arms else "base"
    for arm in arms:
        if arm == base:
            continue
        diffs = [statistics.mean(arm_epoch_s[arm][e]) - statistics.mean(arm_epoch_s[base][e]) for e in common]
        ratio = statistics.mean(statistics.mean(arm_epoch_s[arm][e]) for e in common) / statistics.mean(statistics.mean(arm_epoch_s[base][e]) for e in common)
        print(f"PAIRED {arm} - {base}: mean {statistics.mean(diffs):+6.2f} s/epoch, median {statistics.median(diffs):+6.2f}, "
              f"min {min(diffs):+6.2f}, max {max(diffs):+6.2f} over {len(diffs)} epochs; time ratio {ratio:.3f} (SPS x{1 / ratio:.3f})")
