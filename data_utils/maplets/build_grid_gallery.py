"""Gallery page for the traffic x ego maplet grid:
python build_grid_gallery.py <suite_dir> <gallery_dir> <results_dir> [insights_json] [stale_video_names]

results_dir holds results_grid_<traffic>.json (analyze_maplets.py output) for each traffic type; insights_json maps
maplet -> {traffic: text}; stale_video_names is a comma list of maplets whose old self-play videos no longer match."""

import html
import json
import os
import sys
from pathlib import Path

from build_gallery_page import CATEGORY_ORDER, PAGE_HEAD, fmt

TRAFFIC = [
    ("scripted", "Scripted traffic", "every other car replays its pre-computed script and never reacts"),
    ("idm", "IDM traffic", "every moving car up to 6 m runs the simulator's IDM: it follows its route's lane centre and brakes for whatever is ahead in its lane"),
    ("pdm", "PDM traffic", "every moving car up to 6 m runs PDM-Closed: rollouts at lane offsets 0 / +-1 m and five speeds along its route, best-scored one driven"),
    ("selfplay", "Self-play traffic", "every moving car up to 6 m is driven by a frozen policy (the ego's own seed; for a non-policy ego, each of the three seeds in turn)"),
]
EGOS = [
    ("reference", "Scripted ego", "replays the scenario's own solution (in scripted traffic: the solvability check)"),
    ("idm", "IDM ego", "the simulator's IDM drives the ego along its route"),
    ("pdm", "PDM ego", "PDM-Closed drives the ego along its route"),
    ("seed_1000", "Policy 1000", "weights/opengigaflow_v_1_0_0_seed_1000"),
    ("seed_2000", "Policy 2000", "weights/opengigaflow_v_1_0_0_seed_2000"),
    ("seed_3000", "Policy 3000", "weights/opengigaflow_v_1_0_0_seed_3000"),
]
POLICY_EGOS = ("seed_1000", "seed_2000", "seed_3000")
TRAFFIC_SEEDS = ("seed_1000", "seed_2000", "seed_3000")
SCENE_FIELDS = [("policy_cars", "Driven cars"), ("finished_route", "Finished"), ("collided", "Crashed"),
                ("at_fault_collided", "At fault"), ("offroad", "Offroad"), ("stuck_at_end", "Stuck"), ("driving_at_end", "Still driving")]


def run_tags(traffic, ego):
    """(tag, label) of every run in one grid cell: self-play traffic with a non-policy ego has one run per traffic seed."""
    if traffic == "selfplay" and ego not in POLICY_EGOS:
        return [(f"{ego}_traffic_{seed}", f"traffic {seed[5:]}") for seed in TRAFFIC_SEEDS]
    return [(ego, "")]


def verdict(entry):
    if not entry or "success" not in entry:
        return "missing", "no result", "?", "?"
    if entry["collision"]:
        if entry.get("at_fault_collision", True):
            return "bad", f"collision at {entry['collision_t_s']:.1f} s (at fault)", "COLL", "C"
        return "hit", f"hit by another agent at {entry['collision_t_s']:.1f} s (simulator: not at fault)", "HIT", "H"
    if entry["offroad"]:
        return "bad", f"offroad at {entry['offroad_t_s']:.1f} s", "OFF", "O"
    if entry.get("park_judged"):
        if entry["success"]:
            return "good", f"parked straight in the space at {entry['parked_at_s']:.1f} s", f"{entry['parked_at_s']:.0f}s", "✓"
        return "warn", entry["park_fail"], "NOPARK", "P"
    if entry["success"] and entry.get("parked_straight") is False:
        return ("warn", f"goal in {entry['time_to_goal_s']:.1f} s but parked crooked ({entry['park_heading_err_deg']:.0f} deg, "
                f"{entry['park_lateral_m']:.2f} m off the space centre line)", "CROOKED", "K")
    if entry["success"]:
        return "good", f"goal in {entry['time_to_goal_s']:.1f} s", f"{entry['time_to_goal_s']:.0f}s", "✓"
    if entry["stuck_at_end"]:
        return "warn", f"standing still for the last 20 s, {entry['final_goal_dist_m']:.0f} m from goal", "STUCK", "S"
    return "warn", f"did not reach the goal ({entry['final_goal_dist_m']:.0f} m short)", "DNF", "D"


def solved(entry):
    return bool(entry and entry.get("success") and not entry["collision"] and not entry["offroad"] and entry.get("parked_straight") is not False)


def link_renders(results, gallery):
    links = {}
    for traffic, by_name in results.items():
        for name, by_tag in by_name.items():
            for tag, entry in by_tag.items():
                if not entry.get("html"):
                    continue
                rel = f"renders/grid_{traffic}/{tag}/{name}.html"
                dest = gallery / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_symlink() or dest.exists():
                    dest.unlink()
                os.symlink(entry["html"], dest)
                links[(traffic, name, tag)] = rel
    return links


def main():
    suite_dir, gallery, results_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    insights = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 and sys.argv[4] else {}
    stale_videos = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] else set()
    sampled = json.loads(Path(sys.argv[6]).read_text()) if len(sys.argv) > 6 and sys.argv[6] else {}
    sampled_links = link_sampled(sampled, gallery)
    results = {}
    for traffic, _, _ in TRAFFIC:
        path = results_dir / f"results_grid_{traffic}.json"
        results[traffic] = json.loads(path.read_text()) if path.exists() else {}
    specs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in suite_dir.glob("*.json")}
    ordered = sorted(specs.values(), key=lambda s: (CATEGORY_ORDER.index(s["category"]) if s["category"] in CATEGORY_ORDER else 99, s["name"]))
    links = link_renders(results, gallery)

    def entry_of(traffic, name, tag):
        return results[traffic].get(name, {}).get(tag)

    out = [PAGE_HEAD.replace("</style>", GRID_CSS + "</style>")]
    out.append('<header><h1>Maplet stress tests: OpenGigaFlow 3.0, every ego against every kind of traffic</h1>')
    out.append(f'<p class="lede">{len(ordered)} hand-built scenarios cut from the CARLA towns. Each one is run with four kinds of '
               'traffic (who drives the other cars) and six egos (who drives the car under test), deterministic mean action for '
               'the policies. With self-play traffic and a non-policy ego, the traffic is driven by each of the three policy seeds '
               'in turn, so that cell holds three runs. Every result links to its interactive replay.</p>')
    out.append('<div class="legend">' + "".join(f'<div><b>{html.escape(label)}</b>: {html.escape(desc)}</div>' for _, label, desc in TRAFFIC)
               + "".join(f'<div><b>{html.escape(label)}</b>: {html.escape(desc)}</div>' for _, label, desc in EGOS) + '</div>')
    out.append('<h2 class="tothead">Egos solved, per kind of traffic</h2><div class="scroll"><table class="totgrid"><thead><tr><th></th>'
               + "".join(f'<th>{html.escape(label)}</th>' for _, label, _ in EGOS) + '</tr></thead><tbody>')
    for traffic, tlabel, _ in TRAFFIC:
        cells = []
        for ego, _, _ in EGOS:
            parts = []
            for tag, _ in run_tags(traffic, ego):
                entries = [entry_of(traffic, s["name"], tag) for s in ordered]
                have = sum(1 for e in entries if e and "success" in e)
                parts.append(f'{sum(solved(e) for e in entries)}<span>/{have}</span>')
            cells.append('<td>' + ' &middot; '.join(parts) + '</td>')
        out.append(f'<tr><th>{html.escape(tlabel)}</th>' + "".join(cells) + '</tr>')
    out.append('</tbody></table></div><p class="note">Solved = the ego reached its final goal before any collision or offroad '
               '(parking: also straight in the space). Self-play row, non-policy egos: one count per traffic seed (1000 &middot; 2000 &middot; 3000).</p></header>')

    out.append(eval_sections(ordered, results, links, gallery))
    out.append('<section><h2>Results at a glance</h2><div class="scroll"><table class="matrix gridm"><thead><tr class="group"><th></th>')
    for traffic, tlabel, tdesc in TRAFFIC:
        out.append(f'<th colspan="{len(EGOS)}" class="g" title="{html.escape(tdesc)}">{html.escape(tlabel)}</th>')
    out.append('</tr><tr><th>Scenario</th>')
    for _ in TRAFFIC:
        for idx, (_, label, desc) in enumerate(EGOS):
            out.append(f'<th class="{"g" if idx == 0 else ""}" title="{html.escape(desc)}">{html.escape(label.replace(" ego", ""))}</th>')
    out.append('</tr></thead><tbody>')
    current = None
    for spec in ordered:
        if spec["category"] != current:
            current = spec["category"]
            out.append(f'<tr class="cat"><td colspan="{1 + len(TRAFFIC) * len(EGOS)}">{html.escape(current)}</td></tr>')
        out.append(f'<tr><td><a href="#{spec["name"]}">{html.escape(spec["title"])}</a><div class="sub">{spec["town"]}</div></td>')
        for traffic, _, _ in TRAFFIC:
            for idx, (ego, _, _) in enumerate(EGOS):
                tags = run_tags(traffic, ego)
                group_cls = " g" if idx == 0 else ""
                if len(tags) == 1:
                    entry = entry_of(traffic, spec["name"], tags[0][0])
                    cls, long_text, short, _ = verdict(entry)
                    link = links.get((traffic, spec["name"], tags[0][0]))
                    cell = f'<a href="{link}" target="_blank">{short}</a>' if link else short
                    out.append(f'<td class="{cls}{group_cls}" title="{html.escape(long_text)}">{cell}</td>')
                    continue
                marks = []
                for tag, tlabel in tags:
                    cls, long_text, _, mark = verdict(entry_of(traffic, spec["name"], tag))
                    link = links.get((traffic, spec["name"], tag))
                    body = f'<a href="{link}" target="_blank">{mark}</a>' if link else mark
                    marks.append(f'<span class="m {cls}" title="{html.escape(tlabel + ": " + long_text)}">{body}</span>')
                out.append(f'<td class="multi{group_cls}">{"".join(marks)}</td>')
        out.append('</tr>')
    out.append('</tbody></table></div><p class="note">Ego outcome per run: time = reached the final goal; COLL = collision the ego '
               'caused (simulator at-fault rule); HIT = another agent ran into it; OFF = offroad; STUCK = standing still for the last '
               '20 s; DNF = moving but not at the goal when the scenario ended; CROOKED = parking goal reached but not straight in '
               'the space. Cells with three marks: self-play traffic driven by seed 1000, 2000, 3000 '
               '(✓ solved, C/H/O/S/D/K as above).</p></section>')

    current = None
    for spec in ordered:
        name = spec["name"]
        if spec["category"] != current:
            current = spec["category"]
            out.append(f'<h2 class="cathead">{html.escape(current)}</h2>')
        out.append(f'<article id="{name}" class="card"><div class="cardgrid"><div class="imgs">'
                   f'<figure><img src="previews/{name}.png" alt="scenario map of {html.escape(spec["title"])}" loading="lazy">'
                   '<figcaption>Scenario: ego reference coloured by time, red = scripted agents, grey = parked, star = goal</figcaption></figure>')
        if (gallery / "figures" / f"{name}.png").exists():
            out.append(f'<figure><img src="figures/{name}.png" alt="key moments of {html.escape(spec["title"])}" loading="lazy">'
                       '<figcaption>Key moments: blue = scripted ego, red (labelled) = scripted hazard, at the labelled times</figcaption></figure>')
        for traffic, tlabel, _ in TRAFFIC:
            img = f"paths_grid/{traffic}/{name}.png"
            if (gallery / img).exists():
                out.append(f'<figure><img src="{img}" alt="ego paths in {html.escape(tlabel.lower())}" loading="lazy">'
                           f'<figcaption>{html.escape(tlabel)}: ego paths (X = ego collision/offroad, dots = other cars\' first crash)</figcaption></figure>')
        out.append('</div><div>')
        out.append(f'<h3>{html.escape(spec["title"])}</h3><div class="meta">{spec["town"]} &middot; {spec["duration_s"]:.0f} s &middot; '
                   f'{spec["num_actors"] - 1} other agents &middot; <code>{name}</code></div>')
        out.append(f'<p>{html.escape(spec["test"])}</p><p class="succ"><b>Success:</b> {html.escape(spec["success"])}</p>')
        notes = [n for n in spec.get("notes", []) if not n.startswith("pruned")]
        if notes:
            out.append('<p class="notes">Reference: ' + html.escape("; ".join(notes)) + '</p>')
        for t_idx, (traffic, tlabel, tdesc) in enumerate(TRAFFIC):
            summary = []
            for ego, elabel, _ in EGOS:
                marks = "".join(verdict(entry_of(traffic, name, tag))[3] for tag, _ in run_tags(traffic, ego))
                summary.append(f'{elabel.replace(" ego", "")} {marks}')
            out.append(f'<details{" open" if t_idx == 0 else ""}><summary><b>{html.escape(tlabel)}</b> '
                       f'<span class="sub">{html.escape(" | ".join(summary))}</span></summary>')
            text = insights.get(name, {}).get(traffic)
            if text:
                out.append(f'<p class="insight"><b>What happened:</b> {html.escape(text)}</p>')
            show_scene = traffic != "scripted"
            out.append('<div class="scroll"><table class="detail"><thead><tr><th>Ego</th><th>Outcome</th><th>Path</th><th>Reversed</th>'
                       '<th>Max speed</th>' + ("".join(f"<th>{label}</th>" for _, label in SCENE_FIELDS) if show_scene else "")
                       + '<th>Replay</th><th>Video</th></tr></thead><tbody>')
            for ego, elabel, _ in EGOS:
                for tag, run_label in run_tags(traffic, ego):
                    e = entry_of(traffic, name, tag) or {}
                    cls, long_text, _, _ = verdict(e)
                    link = links.get((traffic, name, tag))
                    scene = e.get("scene") or {}
                    video = f'videos_allcars/{name}__{tag}.mp4'
                    has_video = traffic == "selfplay" and name not in stale_videos and (gallery / video).exists()
                    label = elabel + (f" ({run_label})" if run_label else "")
                    replay_cell = f'<a href="{link}" target="_blank">open</a>' if link else "-"
                    video_cell = f'<a href="{video}" target="_blank">mp4</a>' if has_video else "-"
                    out.append(f'<tr><td>{html.escape(label)}</td><td class="{cls}">{html.escape(long_text)}</td>'
                               f'<td>{fmt(e.get("path_m"), 0, " m")}</td><td>{fmt(e.get("reverse_m"), 1, " m")}</td>'
                               f'<td>{fmt(e.get("max_speed_mps"), 1, " m/s")}</td>'
                               + ("".join(f'<td>{scene.get(key, "-")}</td>' for key, _ in SCENE_FIELDS) if show_scene else "")
                               + f'<td>{replay_cell}</td><td>{video_cell}</td></tr>')
            out.append('</tbody></table></div></details>')
        if name in sampled:
            out.append(sampled_section(name, sampled[name], sampled_links))
        out.append('</div></div></article>')

    out.append(fulltown_section(gallery))
    out.append(PROTOCOL)
    out.append('</main></body></html>')
    (gallery / "index.html").write_text("\n".join(out))
    print("wrote", gallery / "index.html", "renders linked", len(links))


EVAL_SECTIONS = [
    ("Reactive Evals", "All Self-Driven Agents [Main evals]", "selfplay"),
    ("Reactive Evals", "Self-Driven Ego + IDM Partners", "idm"),
    ("Reactive Evals", "Self-Driven Ego + PDM Partners", "pdm"),
    ("Non-Reactive Evals", "Self-Driven Ego + Scripted Partners", "scripted"),
]
EVAL_EGOS = ("seed_1000",)  # best seed overall; the other seeds stay in the grid above and in the zip


def eval_sections(ordered, results, links, gallery):
    """Reactive / non-reactive tables: every scenario, the chosen policy egos, replay link, pass or fail."""
    out = ['<section id="evals"><h2>Evals by partner type</h2>']
    best_zip = gallery / "downloads" / "og3_eval_episodes_seed1000.zip"
    if best_zip.exists():
        out.append(f'<p class="lede"><a href="downloads/og3_eval_episodes_seed1000.zip" download>Download the episodes in these tables</a> '
                   f'({best_zip.stat().st_size / 1e6:.0f} MB zip, seed 1000 only, same layout as below).</p>')
    zip_path = gallery / "downloads" / "og3_eval_episodes.zip"
    if zip_path.exists():
        out.append(f'<p class="lede"><a href="downloads/og3_eval_episodes.zip" download>Download every episode</a> '
                   f'({zip_path.stat().st_size / 1e6:.0f} MB zip, all three seeds: one self-contained HTML replay per episode, sorted by '
                   'category and scenario, with an offline index.html; open any replay in a browser to play it).</p>')
    out.append(f'<p class="note">Ego = the frozen policy, seed {", ".join(s[5:] for s in EVAL_EGOS)} (best of the three seeds). PASS = reached its destination with no collision '
               'or offroad (parking: also straight in the space); hover a result for the detail.</p>')
    current = None
    for section, heading, traffic in EVAL_SECTIONS:
        if section != current:
            out.append(f'<h2 class="cathead">{html.escape(section)}</h2>')
            current = section
        out.append(f'<h3>{html.escape(heading)}</h3><div class="scroll"><table class="detail"><thead><tr><th>Scenario</th>'
                   '<th>Video</th><th>Result</th></tr></thead><tbody>')
        for spec in ordered:
            name = spec["name"]
            videos, marks = [], []
            for seed in EVAL_EGOS:
                entry = results[traffic].get(name, {}).get(seed)
                replay = links.get((traffic, name, seed))
                videos.append(f'{seed[5:]}: <a href="{replay}" target="_blank">replay</a>' if replay else f'{seed[5:]}: -')
                cls, long_text, _, _ = verdict(entry)
                word = "PASS" if solved(entry) else ("?" if cls == "missing" else "FAIL")
                marks.append(f'<span class="m {"good" if word == "PASS" else "bad"}" title="{html.escape(long_text)}">{seed[5:]} {word}</span>')
            out.append(f'<tr><td>{html.escape(spec["title"])}<div class="sub">{html.escape(spec["category"])} &middot; '
                       f'<code>{name}</code></div></td><td>{"<br>".join(videos)}</td><td>{"<br>".join(marks)}</td></tr>')
        out.append('</tbody></table></div>')
    out.append('</section>')
    return "\n".join(out)


def link_sampled(sampled, gallery):
    links = {}
    for name, by_run in sampled.items():
        for run, entry in by_run.items():
            if not entry.get("html"):
                continue
            rel = f"renders/sample_closures/{run}/{name}.html"
            dest = gallery / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            os.symlink(entry["html"], dest)
            links[(name, run)] = rel
    return links


def sampled_section(name, by_run, links):
    """Self-play traffic with sampled actions: one row per policy seed, one mark per sampling seed."""
    out = ['<details><summary><b>Self-play traffic, sampled actions</b> <span class="sub">(every car samples its action; 5 draws per policy seed)</span></summary>',
           '<div class="scroll"><table class="detail"><thead><tr><th>Policy</th><th>Draws (sampling seed 1-5)</th><th>Ego solved</th>'
           '<th>Cars finished</th><th>Crashed</th><th>Offroad</th></tr></thead><tbody>']
    for seed in POLICY_EGOS:
        runs = sorted(k for k in by_run if k.startswith(seed + "_"))
        marks = []
        for run in runs:
            cls, long_text, _, mark = verdict(by_run[run])
            link = links.get((name, run))
            body = f'<a href="{link}" target="_blank">{mark}</a>' if link else mark
            marks.append(f'<span class="m {cls}" title="{html.escape(run + ": " + long_text)}">{body}</span>')
        scenes = [by_run[r]["scene"] for r in runs]
        solved_count = sum(solved(by_run[r]) for r in runs)
        out.append(f'<tr><td>{seed.replace("seed_", "Policy ")}</td><td>{"".join(marks)}</td><td>{solved_count}/{len(runs)}</td>'
                   f'<td>{", ".join(str(sc["finished_route"]) for sc in scenes)}</td><td>{", ".join(str(sc["collided"]) for sc in scenes)}</td>'
                   f'<td>{", ".join(str(sc["offroad"]) for sc in scenes)}</td></tr>')
    out.append('</tbody></table></div></details>')
    return "\n".join(out)


def fulltown_section(gallery):
    """Whole-town maps with the maplet hazards placed in them (gallery/fulltown/manifest.json from build_fulltown.py)."""
    manifest_path = gallery / "fulltown" / "manifest.json"
    if not manifest_path.exists():
        return ""
    manifest = json.loads(manifest_path.read_text())
    out = ['<section><h2 id="fulltown">Whole CARLA towns with the hazards built in</h2><p class="lede">Each file is the full town, '
           'roads, lights and lane graph unchanged (so navigation stays stale), plus every static hazard of that town\'s maplets: '
           'barricades and works zones as road edges, and parked cars, barrels and stalled buses as static agents. Sets that would '
           'overlap were moved to another stretch with the same lanes. In gigaflow mode the simulator drops agents stored in the '
           'map file, so only the road-edge hazards exist there; in replay mode everything is present.</p>']
    for town, info in manifest.items():
        out.append(f'<article class="card"><h3>{html.escape(town)}: {len(info["hazards"])} hazard sites, {info["added_edges"]} new road '
                   f'edges, {info["static_agents"]} static agents</h3><div class="meta"><code>{html.escape(info["bin"])}</code></div>'
                   f'<figure><img src="fulltown/{town}_hazards.png" alt="{html.escape(town)} with hazards" loading="lazy">'
                   '<figcaption>Numbers match the list below; red = new road edges</figcaption></figure><ol>')
        for h in info["hazards"]:
            roles = ", ".join(f"{n} {r}" for r, n in h["statics"].items())
            out.append(f'<li>{html.escape(h["hazard"])} <span class="sub">({html.escape(", ".join(h["from_maplets"]))}; '
                       f'{html.escape(h["placement"])}; {h["edges"]} edges; {html.escape(roles)})</span></li>')
        out.append('</ol>')
        for variant in info.get("variants", []):
            out.append(f'<p class="insight"><b>Variant</b> <code>{html.escape(variant["bin"])}</code>: {html.escape(variant["what"])}</p><ul>')
            for run in variant["runs_90s_replay"]:
                out.append(f'<li><a href="{run["replay"]}" target="_blank">{html.escape(run["ego"])}</a>: {html.escape(run["outcome"])}</li>')
            out.append('</ul>')
        out.append('</article>')
    out.append('</section>')
    return "\n".join(out)


GRID_CSS = """
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:4px 16px;font-size:13px;color:var(--muted);margin-top:10px}
.totgrid th,.totgrid td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:center;font-size:15px;white-space:nowrap}
.totgrid th:first-child{text-align:left}.totgrid td span{font-size:12px;color:var(--muted)}
.gridm th,.gridm td{padding:4px 5px;font-size:12px}
.gridm .g{border-left:2px solid var(--line)}
td.multi{white-space:nowrap}
.m{display:inline-block;min-width:15px;padding:0 2px;margin:0 1px;border-radius:3px;font-weight:600}
.m.good{background:var(--goodbg);color:var(--good)}.m.bad{background:var(--badbg);color:var(--bad)}
.m.warn{background:var(--warnbg);color:var(--warn)}.m.hit{background:var(--hitbg);color:var(--hit)}
.m a{color:inherit;text-decoration:none}
details{margin:8px 0;border:1px solid var(--line);border-radius:8px;padding:6px 10px}
summary{cursor:pointer}
"""

PROTOCOL = """<section class="protocol"><h2>How these were run</h2><ul>
<li>Code: <code>3.0</code> at <code>cda8d310</code> in an isolated worktree (<code>aditya/og3-maplets</code>); maps, builder and checks in <code>data_utils/maplets/</code>.</li>
<li>Policies: the three released checkpoints <code>weights/opengigaflow_v_1_0_0_seed_{1000,2000,3000}/final_model.pt</code>, unmodified, with their own <code>config.yaml</code>; deterministic mean action (<code>eval.action_selection=mean</code>, the eval default: the probability-weighted average of the 12 jerk bins).</li>
<li>Evaluation: <code>opengigaflow eval</code>, one single-scenario benchmark per maplet, replay mode at 10 Hz, CPU float32, shared settings of <code>benchmark.yaml</code> (reward randomisation off, goal radius 10 m). Goals: one every 30 m along the ego's stored route (60 m on the highways), the last at the route end; closures and parking: one goal only, at the destination. Parking: goal radius 1 m and the car must be below 1 m/s.</li>
<li>Scripted traffic: <code>control_sdc_only</code>; every other agent replays its scripted log (position written each step, no physics, no reaction).</li>
<li>IDM, PDM and self-play traffic: <code>control_mode=control_vehicles</code> with <code>non_sdc_controller</code> = idm / pdm / policy. Every moving car up to 6 m gets a lane route from its scripted start lane to its scripted end lane (stale where the closure is: the lane graph is not updated). Cars that enter after the first frame join at their first scripted pose, speed and time once the spot plus 1 s of road ahead is free (<code>env.replay_late_spawn</code>, added in this worktree). Trucks and buses longer than 6 m, parked cars, barrels and pedestrians stay scripted. A car that crashes stops in place; a car is retired at its route end.</li>
<li>Egos: scripted = <code>env.sdc_controller=replay</code> (the reference); IDM = <code>idm</code>; PDM = <code>pdm</code>; policy = the checkpoint. Success = the simulator retired the ego at its route end before any collision or offroad.</li>
</ul></section>"""

if __name__ == "__main__":
    main()
