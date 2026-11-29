"""Markdown PASS/FAIL tables of the sp3 grid (3.0 self-play eval settings), with the v5 (10 Hz) result beside each count.
Usage: tables_sp3.py <out_md>"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_grid_gallery import solved  # noqa: E402

K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets"))
PARTNERS = [("selfplay", "All self-driven"), ("idm", "IDM partners"), ("pdm", "PDM partners"), ("scripted", "Scripted partners")]
EGOS = [("reference", "Scripted ego"), ("idm", "IDM ego"), ("pdm", "PDM ego"),
        ("seed_1000", "Policy 1000"), ("seed_2000", "Policy 2000"), ("seed_3000", "Policy 3000")]
TASKS = [("Road Closure", "stale_detour_sparse_town05"), ("Bottlenecks (1)", "stale_highway_short_blockade_town04"),
         ("Bottlenecks (2)", "stale_highway_bottleneck_town04"), ("Brake Testing (1)", "ebrake_cutin_town06"),
         ("Brake Testing (2)", "ebrake_lead_tight_town06"), ("Parking a car", "parallel_park_town01"),
         ("Getting out of parking (1)", "tight_unpark_town01"), ("Getting out of parking (2)", "reverse_unpark_town01"),
         ("Reacting to stopped traffic", "stale_oncoming_short_town03"), ("Pedestrian Scare", "ped_dart_town01"),
         ("Unprotected Left", "unprotected_left_town05")]
NEW = {t: json.loads((K / f"sp3/results_sp3_{t}.json").read_text()) for t, _ in PARTNERS}
OLD = {t: json.loads((K / f"results_grid_{t}.json").read_text()) for t, _ in PARTNERS}
SPECS = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (K / "suite_sp3").glob("*.json")}


def key(traffic, ego, traffic_seed="seed_1000"):
    if traffic == "selfplay" and not ego.startswith("seed_"):
        return f"{ego}_traffic_{traffic_seed}"
    return ego


def passed(results, traffic, name, ego, traffic_seed="seed_1000"):
    return solved(results[traffic].get(name, {}).get(key(traffic, ego, traffic_seed)))


def word(results, traffic, name, ego):
    return "PASS" if passed(results, traffic, name, ego) else "FAIL"


def count(results, traffic, ego, names, traffic_seed="seed_1000"):
    return sum(passed(results, traffic, name, ego, traffic_seed) for name in names)


def summary(names, title):
    md = [f"### {title}: passes out of {len(names)} (10 Hz v5 result in brackets)", "",
          "| Partners | " + " | ".join(label for _, label in EGOS) + " |", "|---|" + "---|" * len(EGOS)]
    for traffic, plabel in PARTNERS:
        cells = []
        for ego, _ in EGOS:
            if traffic == "selfplay" and not ego.startswith("seed_"):
                new = "/".join(str(count(NEW, traffic, ego, names, s)) for s in ("seed_1000", "seed_2000", "seed_3000"))
                old = "/".join(str(count(OLD, traffic, ego, names, s)) for s in ("seed_1000", "seed_2000", "seed_3000"))
            else:
                new, old = str(count(NEW, traffic, ego, names)), str(count(OLD, traffic, ego, names))
            cells.append(f"**{new}** ({old})")
        md.append(f"| {plabel} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("Self-driven partners with a scripted / IDM / PDM ego: three numbers = partner cars on policy seed 1000 / 2000 / 3000.")
    return md


def pass_fail_tables(rows, egos, title):
    md = [f"## {title}", ""]
    for traffic, plabel in PARTNERS:
        md += [f"**{plabel}**", "", "| Task | " + " | ".join(label for _, label in egos) + " |", "|---|" + "---|" * len(egos)]
        for label, name in rows:
            cells = []
            for ego, _ in egos:
                new, old = word(NEW, traffic, name, ego), word(OLD, traffic, name, ego)
                cells.append(new if new == old else f"{new} (was {old})")
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def main():
    all_names = sorted(SPECS, key=lambda n: (SPECS[n]["category"], n))
    task_names = [name for _, name in TASKS]
    md = ["# Maplet evals with 3.0 self-play final-eval settings", "",
          "Settings changed vs the earlier (v5) run: dt 0.1 -> 0.0667 s (15 Hz; maplet logs rebuilt at 15 Hz, same seconds per episode), "
          "40 observed partners (was 20), perceived size margin 0.2 m (was 0.1), standstill jerk deadband 1.5 m/s^3 (was 0), "
          "lane-centre reward 0.0038 (was 0.0075), red-light / stop-sign infractions off for every maplet. "
          "PASS = goal reached with no collision or offroad (parking: also straight in the space). "
          "Self-driven partners with a non-policy ego: partner cars on policy seed 1000.", ""]
    md += summary(task_names, "Your 11 tasks") + [""]
    md += summary(all_names, "All 31 scenarios") + [""]
    md += pass_fail_tables(TASKS, EGOS[:4], "Your 11 tasks, seed 1000 (changes vs v5 marked 'was')")
    rows = [(f"{SPECS[n]['title']} (`{n}`)", n) for n in all_names]
    md += pass_fail_tables(rows, EGOS, "All 31 scenarios, every ego (changes vs v5 marked 'was')")
    Path(sys.argv[1]).write_text("\n".join(md) + "\n")
    print("\n".join(md[: 40]))


if __name__ == "__main__":
    main()
