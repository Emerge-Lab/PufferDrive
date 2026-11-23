"""Per segment and per arm: median s/epoch, SPS and per-phase s/epoch from EPOCH_TIMING lines (first 5 epochs dropped).
usage: parse_gpu_ab.py <run dir> "<segment order>" """
import json
import statistics
import sys
from collections import defaultdict

out, order = sys.argv[1], sys.argv[2].split()
BATCH = 2621440
WARMUP_EPOCHS = 5
PHASES = ["eval", "env", "eval_forward", "eval_copy", "eval_misc", "train", "train_forward", "learn", "train_copy", "train_misc"]
per_arm = defaultdict(lambda: {"epoch_s": [], "phase": defaultdict(float), "phase_epochs": 0})
for seg, arm in enumerate(order, start=1):
    lines = [l for l in open(f"{out}/seg{seg}_{arm}/log.txt", errors="replace") if l.startswith("EPOCH_TIMING ")]
    rows = [json.loads(l[len("EPOCH_TIMING "):]) for l in lines]
    if len(rows) <= WARMUP_EPOCHS + 1:
        print(f"seg {seg} {arm}: only {len(rows)} epochs")
        continue
    steady = rows[WARMUP_EPOCHS:]
    epoch_s = [b["wall"] - a["wall"] for a, b in zip(steady, steady[1:])]
    span = len(steady) - 1
    phase = {name: (steady[-1].get(name, 0.0) - steady[0].get(name, 0.0)) / span for name in PHASES}
    median = statistics.median(epoch_s)
    print(f"seg {seg} {arm:6s} steady epochs {len(epoch_s):3d}  median {median:6.2f} s/epoch  SPS {BATCH / median / 1e3:6.1f}K  "
          f"mean {statistics.mean(epoch_s):6.2f}  p25 {statistics.quantiles(epoch_s, n=4)[0]:6.2f} p75 {statistics.quantiles(epoch_s, n=4)[2]:6.2f}  "
          + " ".join(f"{name} {value:5.2f}" for name, value in phase.items()))
    per_arm[arm]["epoch_s"] += epoch_s
    for name, value in phase.items():
        per_arm[arm]["phase"][name] += value * span
    per_arm[arm]["phase_epochs"] += span
print()
for arm, data in per_arm.items():
    median = statistics.median(data["epoch_s"])
    phases = " ".join(f"{name} {value / data['phase_epochs']:5.2f}" for name, value in data["phase"].items())
    print(f"ARM {arm:6s} epochs {len(data['epoch_s']):3d}  median {median:6.2f} s/epoch  SPS {BATCH / median / 1e3:6.1f}K  per-epoch phases: {phases}")
