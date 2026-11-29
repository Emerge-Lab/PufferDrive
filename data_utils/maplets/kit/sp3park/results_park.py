"""Append the new parking episodes (policy seed 1000 with each partner type, plus the scripted reference ego) to the
results.md / results.csv that results_table.py wrote. Usage: results_park.py <out_dir>"""
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_grid_gallery import solved, verdict  # noqa: E402

K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets"))
SCENARIOS = [(12, "parallel_park_forward_town01"), (13, "parallel_park_front_small_goal_town01"),
             (14, "parallel_park_test_town01"), (15, "parallel_park_goal_chain_town01")]
PARTNERS = [("selfplay", "All self-driven"), ("idm", "IDM partners"), ("pdm", "PDM partners"), ("scripted", "Scripted partners")]


def cell(entry):
    if solved(entry):
        return "PASS", verdict(entry)[1]
    return "FAIL", verdict(entry)[1]


def main():
    out_dir = Path(sys.argv[1])
    for number, name in SCENARIOS:
        append(out_dir, number, name)


def append(out_dir, number, name):
    spec = json.loads((K / "suite_sp3park" / f"{name}.json").read_text())
    results = {t: json.loads((K / f"sp3park/results_sp3park_{t}.json").read_text())[name] for t, _ in PARTNERS}
    rows = []
    for traffic, label in PARTNERS:
        word, why = cell(results[traffic]["seed_1000"])
        rows.append({"number": number, "scenario": name, "title": spec["title"], "partners": label, "result": word, "detail": why})
    ref_word, ref_why = cell(results["scripted"]["reference"])
    rows.append({"number": number, "scenario": name, "title": spec["title"], "partners": "Scripted partners (scripted reference ego)",
                 "result": ref_word, "detail": ref_why})
    md = ["", f"## {number}. New: {spec['title']} (`{name}`)", "", spec["test"], "",
          "| Ego | " + " | ".join(label for _, label in PARTNERS) + " |", "|---|" + "---|" * len(PARTNERS)]
    md.append("| Policy seed 1000 | " + " | ".join(f"**{r['result']}** ({r['detail']})" for r in rows[:4]) + " |")
    md.append("| Scripted reference ego | - | - | - | " + f"**{ref_word}** ({ref_why}) |")
    with open(out_dir / "results.md", "a") as handle:
        handle.write("\n".join(md) + "\n")
    with open(out_dir / "results.csv", "a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=list(rows[0])).writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
