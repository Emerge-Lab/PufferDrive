"""Downloadable folder of every policy-ego grid episode (self-contained HTML replay), sorted by category / scenario,
with an offline index.html holding the Reactive / Non-Reactive tables.
Usage: build_episode_folder.py <out_root> [seeds, e.g. seed_1000,seed_2000] [bundle name]"""
import html
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_grid_gallery import solved, verdict  # noqa: E402

K = Path(os.environ.get("OGF_WORK", "/scratch/ag11023/tmp/claude/og3maplets"))
G = Path("/scratch/ag11023/og3_maplets_gallery")
ALL_SEEDS = ("seed_1000", "seed_2000", "seed_3000")
# (section, heading, traffic key, file-name tag)
SECTIONS = [
    ("Reactive Evals", "All Self-Driven Agents [Main evals]", "selfplay", "all-self-driven"),
    ("Reactive Evals", "Self-Driven Ego + IDM Partners", "idm", "idm-partners"),
    ("Reactive Evals", "Self-Driven Ego + PDM Partners", "pdm", "pdm-partners"),
    ("Non-Reactive Evals", "Self-Driven Ego + Scripted Partners", "scripted", "scripted-partners"),
]
CATEGORY_DIRS = {"Road closure": "1_road_closures", "Emergency braking": "2_emergency_braking", "Parking": "3_parking",
                 "Reversal": "4_reversal", "U-turn / K-turn": "5_uturn_kturn", "Cruising": "6_cruising", "Creative": "7_creative"}


def outcome_word(entry):
    if solved(entry):
        return "PASS"
    _, _, short, _ = verdict(entry)
    return "FAIL"


def main():
    out_root = Path(sys.argv[1])
    seeds = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else ALL_SEEDS
    assert set(seeds) <= set(ALL_SEEDS), seeds
    bundle = sys.argv[3] if len(sys.argv) > 3 else "og3_eval_episodes"
    folder = out_root / bundle
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    specs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in (K / "suite_v5").glob("*.json")}
    order = sorted(specs.values(), key=lambda s: (CATEGORY_DIRS.get(s["category"], "9_other"), s["name"]))
    results = {t: json.loads((K / f"results_grid_{t}.json").read_text()) for _, _, t, _ in SECTIONS}
    rows = {}
    missing = []
    for _, _, traffic, tag in SECTIONS:
        for spec in order:
            name = spec["name"]
            sub = folder / CATEGORY_DIRS.get(spec["category"], "9_other") / name
            sub.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                entry = results[traffic].get(name, {}).get(seed)
                if not entry or "success" not in entry:
                    missing.append((traffic, name, seed))
                    continue
                word = outcome_word(entry)
                stem = f"{name}__{tag}__seed{seed[5:]}__{word}"
                files = {}
                if entry.get("html"):
                    shutil.copy2(entry["html"], sub / f"{stem}.html")
                    files["html"] = (sub / f"{stem}.html").relative_to(folder).as_posix()
                rows[(traffic, name, seed)] = (word, verdict(entry)[1], files)
    seed_text = "the frozen policy, seed " + ", ".join(s[5:] for s in seeds) if len(seeds) < len(ALL_SEEDS) else "the three frozen policies"
    index = [PAGE_HEAD, "<h1>OpenGigaFlow 3.0 maplet episodes</h1>",
             f"<p>Every episode of {seed_text} (ego) on every maplet, with four kinds of partners. Each episode is a "
             "self-contained HTML replay: open it in a browser to play, pause, scrub and inspect agents (works offline). PASS = the ego "
             "reached its destination with no collision or offroad (parking: also straight in the space). Files are sorted by "
             "category, then scenario; names are <code>scenario__partners__seed__result</code>.</p>"]
    current = None
    for section, heading, traffic, _ in SECTIONS:
        if section != current:
            index.append(f"<h2>{html.escape(section)}</h2>")
            current = section
        index.append(f"<h3>{html.escape(heading)}</h3><table><thead><tr><th>Scenario</th><th>Video</th><th>Result</th></tr></thead><tbody>")
        for spec in order:
            name = spec["name"]
            vids, res = [], []
            for seed in seeds:
                word, long_text, files = rows.get((traffic, name, seed), ("?", "no result", {}))
                links = f'<a href="{files["html"]}">replay</a>' if "html" in files else "-"
                vids.append(f"{seed[5:]}: {links}")
                res.append(f'<span class="{word.lower()}" title="{html.escape(long_text)}">{seed[5:]} {word}</span>')
            index.append(f"<tr><td>{html.escape(spec['title'])}<div class='sub'>{html.escape(spec['category'])} · <code>{name}</code></div></td>"
                         f"<td>{'<br>'.join(vids)}</td><td>{'<br>'.join(res)}</td></tr>")
        index.append("</tbody></table>")
    index.append("</body></html>")
    (folder / "index.html").write_text("\n".join(index))
    (folder / "README.txt").write_text(
        "Open index.html in a browser for the tables with links. Folders: category / scenario / "
        "<scenario>__<partners>__seed<N>__<PASS|FAIL>.html (self-contained replays: open in a browser, run offline).\n"
        "partners: all-self-driven = every car on the same policy; idm-partners / pdm-partners = other cars driven by IDM / PDM; "
        "scripted-partners = other cars replay fixed scripts (no reaction).\n")
    (G / "downloads").mkdir(exist_ok=True)
    zip_path = G / "downloads" / f"{bundle}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(out_root).as_posix())
    episodes = len(rows)
    print("episodes", episodes, "missing", len(missing), missing[:5], "zip", zip_path, round(zip_path.stat().st_size / 1e6, 1), "MB")


PAGE_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maplet Episodes</title><style>
:root{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--good:#1f7a4d;--bad:#b42318;--accent:#2457c5}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}
body{margin:0 auto;max-width:1100px;padding:20px 16px;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent)} table{border-collapse:collapse;width:100%;margin-bottom:24px} th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top;font-size:14px}
.sub{font-size:12px;color:var(--muted)} .pass{color:var(--good);font-weight:600} .fail{color:var(--bad);font-weight:600} code{font-size:12px}
</style></head><body>"""

if __name__ == "__main__":
    main()
