"""Folder of every grid episode (self-contained HTML replay) for every ego and partner type, sorted by category / scenario,
with an offline index.html of PASS/FAIL tables. Usage: build_all_episodes.py <results_prefix> <out_root> <bundle> [zip_dir]
(results_prefix e.g. /path/results_sp3 -> results_sp3_<traffic>.json)"""
import html
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_grid_gallery import solved, verdict  # noqa: E402

K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets"))
POLICY_SEEDS = ("seed_1000", "seed_2000", "seed_3000")
SUITES = ("suite_sp3", "suite_sp3park")
NO_GHOST_SCENARIOS = ("parallel_park_town01", "parallel_park_forward_town01", "parallel_park_front_small_goal_town01",
                      "parallel_park_test_town01", "parallel_park_goal_chain_town01",
                      "tight_unpark_town01", "reverse_unpark_town01")
GHOST_DEFAULT_JS = "showGhost = (H.active_count === 1) && hasGhost;"  # the viewer shows the red log path when the ego drives alone
GHOST_OFF_JS = "showGhost = false;"
# (run tag, column heading, file-name tag)
EGOS = [("reference", "Scripted ego", "scripted-ego"), ("idm", "IDM ego", "idm-ego"), ("pdm", "PDM ego", "pdm-ego")] + [
    (seed, f"Policy {seed[5:]}", f"seed{seed[5:]}") for seed in POLICY_SEEDS]
# (section, heading, traffic key, partners file-name tag)
SECTIONS = [
    ("Reactive Evals", "All Self-Driven Agents [Main evals]", "selfplay", "all-self-driven"),
    ("Reactive Evals", "Self-Driven Ego + IDM Partners", "idm", "idm-partners"),
    ("Reactive Evals", "Self-Driven Ego + PDM Partners", "pdm", "pdm-partners"),
    ("Non-Reactive Evals", "Self-Driven Ego + Scripted Partners", "scripted", "scripted-partners"),
]
CATEGORY_DIRS = {"Road closure": "1_road_closures", "Emergency braking": "2_emergency_braking", "Parking": "3_parking",
                 "Reversal": "4_reversal", "U-turn / K-turn": "5_uturn_kturn", "Cruising": "6_cruising", "Creative": "7_creative"}


def runs_for(traffic, ego_tag):
    """(results key, partners file tag, label) of every run of this ego under this traffic."""
    partners = next(tag for _, _, t, tag in SECTIONS if t == traffic)
    if traffic != "selfplay" or ego_tag in POLICY_SEEDS:
        return [(ego_tag, partners, "")]
    return [(f"{ego_tag}_traffic_{seed}", f"self-driven-seed{seed[5:]}", f"partners {seed[5:]}: ") for seed in POLICY_SEEDS]


def main():
    results_prefix, out_root, bundle = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    zip_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    folder = out_root / bundle
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    specs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for suite in SUITES for p in (K / suite).glob("*.json")}
    order = sorted(specs.values(), key=lambda s: (CATEGORY_DIRS.get(s["category"], "9_other"), s["name"]))
    results = {t: json.loads(Path(f"{results_prefix}_{t}.json").read_text()) for _, _, t, _ in SECTIONS}
    cells, missing, copied = {}, [], 0
    for _, _, traffic, _ in SECTIONS:
        for spec in order:
            name = spec["name"]
            sub = folder / CATEGORY_DIRS.get(spec["category"], "9_other") / name
            sub.mkdir(parents=True, exist_ok=True)
            for ego_tag, _, ego_file in EGOS:
                lines = []
                for key, partners, label in runs_for(traffic, ego_tag):
                    entry = results[traffic].get(name, {}).get(key)
                    if not entry or "success" not in entry or not entry.get("html"):
                        missing.append((traffic, name, key))
                        lines.append((label, "?", "no result", None))
                        continue
                    word = "PASS" if solved(entry) else "FAIL"
                    target = sub / f"{name}__{partners}__{ego_file}__{word}.html"
                    if name in NO_GHOST_SCENARIOS:
                        page = Path(entry["html"]).read_text()
                        assert page.count(GHOST_DEFAULT_JS) == 1, entry["html"]
                        target.write_text(page.replace(GHOST_DEFAULT_JS, GHOST_OFF_JS))
                    else:
                        shutil.copy2(entry["html"], target)
                    copied += 1
                    lines.append((label, word, verdict(entry)[1], target.relative_to(folder).as_posix()))
                cells[(traffic, name, ego_tag)] = lines
    index = [PAGE_HEAD, "<h1>OpenGigaFlow 3.0 maplet episodes (3.0 self-play eval settings)</h1>",
             "<p>Every episode of every ego on every maplet, with four kinds of partners, run with the settings of 3.0's self-play "
             "final eval (15 Hz steps, dt 0.0667 s; 40 observed partners; perceived size margin 0.2 m; standstill jerk deadband "
             "1.5 m/s&sup3;; lane-centre reward 0.0038; red-light and stop-sign infractions off). Each episode is a self-contained "
             "HTML replay: open it in a browser to play, pause, scrub and inspect agents (works offline). PASS = the ego reached its "
             "destination with no collision or offroad (parking: also straight in the space). Files are sorted by category, then "
             "scenario; names are <code>scenario__partners__ego__result</code>. With self-driven partners, a policy ego shares its "
             "seed with every car (<code>all-self-driven</code>); a scripted / IDM / PDM ego runs against each policy seed "
             "(<code>self-driven-seed1000</code> ...). Parking and leaving-parking replays open with the red scripted reference hidden "
             "(press G to show it); their videos are on the <a href='../parking_videos.html'>parking videos page</a>.</p>"]
    current = None
    for section, heading, traffic, _ in SECTIONS:
        if section != current:
            index.append(f"<h2>{html.escape(section)}</h2>")
            current = section
        head = "".join(f"<th>{html.escape(col)}</th>" for _, col, _ in EGOS)
        index.append(f"<h3>{html.escape(heading)}</h3><div class='wrap'><table><thead><tr><th>Scenario</th>{head}</tr></thead><tbody>")
        for spec in order:
            row = []
            for ego_tag, _, _ in EGOS:
                parts = []
                for label, word, long_text, rel in cells[(traffic, spec["name"], ego_tag)]:
                    text = f'<span class="{word.lower() if word != "?" else ""}" title="{html.escape(long_text)}">{html.escape(label)}{word}</span>'
                    parts.append(f'<a href="{rel}">{text}</a>' if rel else text)
                row.append(f"<td>{'<br>'.join(parts)}</td>")
            index.append(f"<tr><td>{html.escape(spec['title'])}<div class='sub'>{html.escape(spec['category'])} · <code>{spec['name']}</code></div></td>"
                         f"{''.join(row)}</tr>")
        index.append("</tbody></table></div>")
    index.append("</body></html>")
    (folder / "index.html").write_text("\n".join(index))
    (folder / "README.txt").write_text(
        "Open index.html in a browser for the PASS/FAIL tables with links. Folders: category / scenario / "
        "<scenario>__<partners>__<ego>__<PASS|FAIL>.html (self-contained replays: open in a browser, run offline).\n"
        "ego: seed1000 / seed2000 / seed3000 = the frozen policy; scripted-ego = the scripted reference solution; idm-ego / pdm-ego = rule planners.\n"
        "partners: all-self-driven = every car on the ego's policy; self-driven-seedN = other cars on policy seed N (non-policy ego); "
        "idm-partners / pdm-partners = other cars driven by IDM / PDM; scripted-partners = other cars replay fixed scripts (no reaction).\n"
        "Settings: 3.0 self-play final eval (dt 0.0667 s, 40 partner slots, size margin 0.2 m, standstill deadband 1.5, "
        "lane-centre reward 0.0038, red-light / stop-sign infractions off).\n")
    print("episodes", copied, "missing", len(missing), missing[:6])
    if zip_dir is None:
        return
    zip_path = zip_dir / f"{bundle}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(out_root).as_posix())
    print("zip", zip_path, round(zip_path.stat().st_size / 1e6, 1), "MB")


PAGE_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maplet Episodes</title><style>
:root{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--good:#1f7a4d;--bad:#b42318;--accent:#2457c5}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}
body{margin:0 auto;max-width:1300px;padding:20px 16px;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent);text-decoration:none} .wrap{overflow-x:auto} table{border-collapse:collapse;width:100%;margin-bottom:24px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top;font-size:13px}
.sub{font-size:12px;color:var(--muted)} .pass{color:var(--good);font-weight:600} .fail{color:var(--bad);font-weight:600} code{font-size:12px}
</style></head><body>"""

if __name__ == "__main__":
    main()
