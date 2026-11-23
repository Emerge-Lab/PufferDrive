"""Per-tree mean and spread of phase timers (ms per step) over interleaved repeats of a job_ab.sbatch run.
usage: compare_timed.py <job id> "<timed trees>" <repeats> <steps>"""
import json
import statistics
import sys

job, trees, repeats, steps = sys.argv[1], sys.argv[2].split(), int(sys.argv[3]), int(sys.argv[4])
K = "/scratch/ag11023/tmp/claude/entdecay_sps"
KEYS = ["c_step", "compute_observations", "write_rail_obs", "write_road_obs", "write_partner_obs", "update_lattice_total",
        "lattice_masks", "ent_lat_block", "ent_lon_block", "ent_keep_turn", "move_loop", "metrics_rewards"]
table = {}
for tree in trees:
    runs = []
    for rep in range(1, repeats + 1):
        log = f"{K}/logs/run_timed_{tree}_r{rep}_{job}.log"
        lines = [l for l in open(log) if l.startswith("SPS_PHASES ")]
        if lines:
            runs.append(json.loads(lines[-1][len("SPS_PHASES "):]))
    table[tree] = {key: [run[key][0] * 1e3 / steps for run in runs] for key in KEYS}
    step_ms = []
    for rep in range(1, repeats + 1):
        result = json.load(open(f"{K}/results/timed_{tree}_r{rep}_{job}.json"))
        step_ms.append(result["step_ms_median"])
    table[tree]["vecenv_step_median"] = step_ms
header = f"{'phase (ms/step)':24s}" + "".join(f"{tree:>26s}" for tree in trees)
print(header)
for key in KEYS + ["vecenv_step_median"]:
    cells = []
    for tree in trees:
        values = table[tree][key]
        cells.append(f"{statistics.mean(values):8.2f} [{min(values):6.2f},{max(values):6.2f}]" if values else "n/a")
    print(f"{key:24s}" + "".join(f"{cell:>26s}" for cell in cells))
if len(trees) >= 2:
    base = trees[0]
    for tree in trees[1:]:
        delta = {key: statistics.mean(table[tree][key]) - statistics.mean(table[base][key]) for key in KEYS + ["vecenv_step_median"]}
        print(f"\n{tree} - {base}: " + ", ".join(f"{key} {value:+.2f}" for key, value in delta.items()))
