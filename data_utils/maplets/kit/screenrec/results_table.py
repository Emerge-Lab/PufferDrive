"""PASS/FAIL (with the reason) of the 44 selected seed-1000 episodes, as markdown and CSV, in the user's scenario order.
Usage: results_table.py <out_dir> [results_prefix, default K/results_grid] [suite_dir, default K/suite_v5]"""
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_grid_gallery import solved, verdict  # noqa: E402
from make_manifest import SCENARIOS  # noqa: E402

K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets"))
PARTNERS = [("selfplay", "All self-driven"), ("idm", "IDM partners"), ("pdm", "PDM partners"), ("scripted", "Scripted partners")]
results_prefix = sys.argv[2] if len(sys.argv) > 2 else str(K / "results_grid")
suite_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else K / "suite_v5"
results = {t: json.loads(Path(f"{results_prefix}_{t}.json").read_text()) for t, _ in PARTNERS}
specs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in suite_dir.glob("*.json")}


def cell(entry):
    if solved(entry):
        return "PASS", f"goal in {entry['time_to_goal_s']:.1f} s"
    return "FAIL", verdict(entry)[1]


out_dir = Path(sys.argv[1])
rows = []
md = ["| # | Scenario | " + " | ".join(label for _, label in PARTNERS) + " |", "|---|---|" + "---|" * len(PARTNERS)]
for number, (name, _) in enumerate(SCENARIOS, start=1):
    cells = []
    for traffic, label in PARTNERS:
        word, why = cell(results[traffic][name]["seed_1000"])
        rows.append({"number": number, "scenario": name, "title": specs[name]["title"], "partners": label, "result": word, "detail": why})
        cells.append(f"**{word}** ({why})" if word == "FAIL" else f"**{word}**")
    md.append(f"| {number} | {specs[name]['title']} (`{name}`) | " + " | ".join(cells) + " |")
passes = sum(r["result"] == "PASS" for r in rows)
md.append(f"\n{passes} / {len(rows)} PASS (ego = policy seed 1000).")
(out_dir / "results.md").write_text("\n".join(md) + "\n")
with open(out_dir / "results.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("\n".join(md))
