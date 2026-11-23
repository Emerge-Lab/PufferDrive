"""ms per step and calls per car-step from a run log's SPS_PHASES / PROBES lines. usage: summarize_probe.py <log> <steps>"""
import json
import sys

log, steps = sys.argv[1], int(sys.argv[2])
lines = open(log).read().splitlines()
phases = json.loads([l for l in lines if l.startswith("SPS_PHASES ")][-1][len("SPS_PHASES "):])
probe_lines = [l for l in lines if l.startswith("PROBES ")]
probes = json.loads(probe_lines[-1][len("PROBES "):]) if probe_lines else {}
car_steps = phases["lattice_masks"][1]
print(f"steps {steps}  mask calls (car-steps) {car_steps}  ({car_steps / steps:.0f} per step)")
print(f"{'phase':28s} {'ms/step':>9s} {'calls/car-step':>15s} {'ns/call':>9s}")
for name, (seconds, calls) in list(phases.items()) + list(probes.items()):
    if calls == 0 and seconds == 0:
        continue
    per_call = seconds / calls * 1e9 if calls and seconds else 0.0
    print(f"{name:28s} {seconds * 1e3 / steps:9.2f} {calls / car_steps:15.2f} {per_call:9.1f}")
