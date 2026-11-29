"""Gallery page for a maplet eval: python build_gallery_page.py <suite_dir> <results_json> <gallery_dir> [insights_json]
[all_policy_results_json all_policy_insights_json]."""

import html
import json
import shutil
import sys
from pathlib import Path

COLUMNS = [
    ("reference", "Scripted reference", "the scenario's own solution, replayed by the simulator (solvability check)"),
    ("pdm", "PDM-Closed", "rule-based planner baseline (env.sdc_controller=pdm)"),
    ("seed_1000", "Policy seed 1000", "weights/opengigaflow_v_1_0_0_seed_1000"),
    ("seed_2000", "Policy seed 2000", "weights/opengigaflow_v_1_0_0_seed_2000"),
    ("seed_3000", "Policy seed 3000", "weights/opengigaflow_v_1_0_0_seed_3000"),
]
POLICY_TAGS = ("seed_1000", "seed_2000", "seed_3000")
ALL_POLICY_COLUMNS = [
    ("seed_1000", "Seed 1000, all cars", "every moving car driven by weights/opengigaflow_v_1_0_0_seed_1000"),
    ("seed_2000", "Seed 2000, all cars", "every moving car driven by weights/opengigaflow_v_1_0_0_seed_2000"),
    ("seed_3000", "Seed 3000, all cars", "every moving car driven by weights/opengigaflow_v_1_0_0_seed_3000"),
]
SCENE_FIELDS = [("policy_cars", "Policy cars"), ("joined", "Joined"), ("finished_route", "Finished route"),
                ("collided", "Crashed"), ("at_fault_collided", "At fault"), ("offroad", "Offroad"),
                ("stuck_at_end", "Stuck at end"), ("driving_at_end", "Still driving")]
CATEGORY_ORDER = ["Road closure", "Emergency braking", "Cruising", "Reversal", "U-turn / K-turn", "Creative"]


def verdict(entry):
    if not entry or "success" not in entry:
        return "missing", "no result", "?"
    if entry["collision"]:
        if entry.get("at_fault_collision", True):
            return "bad", f"collision at {entry['collision_t_s']:.1f} s (at fault)", "COLLISION"
        return "hit", f"hit by another agent at {entry['collision_t_s']:.1f} s (simulator: not at fault)", "HIT BY OTHER"
    if entry["offroad"]:
        return "bad", f"offroad at {entry['offroad_t_s']:.1f} s", "OFFROAD"
    if entry["success"]:
        return "good", f"goal in {entry['time_to_goal_s']:.1f} s", f"{entry['time_to_goal_s']:.0f} s"
    if entry["stuck_at_end"]:
        return "warn", f"standing still for the last 20 s, {entry['final_goal_dist_m']:.0f} m from goal", "STUCK"
    return "warn", f"did not reach the goal ({entry['final_goal_dist_m']:.0f} m short)", "DNF"


def fmt(value, digits=1, unit=""):
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def scene_line(entry):
    scene = (entry or {}).get("scene")
    if not scene or scene["policy_cars"] <= 1:
        return ""
    others = scene["policy_cars"] - 1
    return f'{scene["finished_route"]}/{scene["policy_cars"]} done, {scene["collided"]} crashed ({others} others)'


def copy_renders(results, gallery, prefix):
    links = {}
    for name, by_tag in results.items():
        for tag, entry in by_tag.items():
            if entry.get("html"):
                dest = gallery / "renders" / f"{prefix}{tag}" / f"{name}.html"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry["html"], dest)
                links[(name, tag)] = f"renders/{prefix}{tag}/{name}.html"
    return links


def tally(ordered, results, columns):
    totals = {tag: {"ok": 0, "coll": 0, "hit": 0, "off": 0, "n": 0, "cars": 0, "crashed": 0, "at_fault": 0, "done": 0, "offroad_cars": 0}
              for tag, _, _ in columns}
    for spec in ordered:
        for tag, _, _ in columns:
            entry = results.get(spec["name"], {}).get(tag)
            if not entry or "success" not in entry:
                continue
            t = totals[tag]
            t["n"] += 1
            t["ok"] += int(entry["success"] and not entry["collision"] and not entry["offroad"])
            t["coll"] += int(entry["collision"] and entry.get("at_fault_collision", True))
            t["hit"] += int(entry["collision"] and not entry.get("at_fault_collision", True))
            t["off"] += int(entry["offroad"])
            scene = entry.get("scene") or {}
            t["cars"] += scene.get("joined", 0)
            t["crashed"] += scene.get("collided", 0)
            t["at_fault"] += scene.get("at_fault_collided", 0)
            t["done"] += scene.get("finished_route", 0)
            t["offroad_cars"] += scene.get("offroad", 0)
    return totals


def main():
    suite_dir, results_path, gallery = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    results = json.loads(results_path.read_text())
    insights = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else {}
    all_results = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else {}
    all_insights = json.loads(Path(sys.argv[6]).read_text()) if len(sys.argv) > 6 else {}
    specs = {json.loads(p.read_text())["name"]: json.loads(p.read_text()) for p in suite_dir.glob("*.json")}
    (gallery / "renders").mkdir(parents=True, exist_ok=True)
    links = copy_renders(results, gallery, "")
    all_links = copy_renders(all_results, gallery, "allcars_")

    ordered = sorted(specs.values(), key=lambda s: (CATEGORY_ORDER.index(s["category"]) if s["category"] in CATEGORY_ORDER else 99, s["name"]))
    totals = tally(ordered, results, COLUMNS)
    all_totals = tally(ordered, all_results, ALL_POLICY_COLUMNS)
    all_cols = ALL_POLICY_COLUMNS if all_results else []

    out = []
    out.append(PAGE_HEAD)
    out.append('<header><h1>Maplet stress tests: OpenGigaFlow 3.0 frozen policies</h1>')
    out.append(f'<p class="lede">{len(ordered)} hand-built scenarios cut from the CARLA towns, each run once per policy '
               '(deterministic mean action), in two cases. <b>Case 1, ego only:</b> the policy drives the ego and every '
               'other car follows its script without reacting. <b>Case 2, all cars:</b> the same scene with every moving '
               'car up to 6 m long driven by the same policy, each joining at its scripted entry point and time and heading '
               'for its scripted destination. Every cell links to the interactive replay. '
               'The <b>scripted reference</b> column replays each scenario\'s own solution in the simulator: it '
               'proves the scenario is solvable within the car\'s limits.</p>')
    out.append('<h2 class="tothead">Case 1: only the ego on the policy, other cars scripted</h2><div class="totals">')
    for tag, label, _ in COLUMNS:
        t = totals[tag]
        out.append(f'<div class="tot"><div class="tl">{html.escape(label)}</div><div class="tv">{t["ok"]}<span>/{t["n"]}</span></div>'
                   f'<div class="ts">ego solved &middot; {t["coll"]} at-fault collisions &middot; {t["hit"]} hit by others &middot; {t["off"]} offroad</div></div>')
    out.append('</div>')
    if all_cols:
        out.append('<h2 class="tothead">Case 2: every car on the policy</h2><div class="totals">')
        for tag, label, _ in all_cols:
            t = all_totals[tag]
            out.append(f'<div class="tot"><div class="tl">{html.escape(label)}</div><div class="tv">{t["ok"]}<span>/{t["n"]}</span></div>'
                       f'<div class="ts">ego solved &middot; {t["coll"]} ego at-fault collisions &middot; {t["off"]} ego offroad<br>'
                       f'whole scenes: {t["cars"]} policy cars joined, {t["done"]} finished their route, {t["crashed"]} crashed '
                       f'({t["at_fault"]} at fault), {t["offroad_cars"]} ran off the road</div></div>')
        out.append('</div>')
    out.append('</header>')

    out.append('<section><h2>Results at a glance</h2><div class="scroll"><table class="matrix"><thead>')
    if all_cols:
        out.append(f'<tr class="group"><th></th><th colspan="{len(COLUMNS)}">Case 1: ego on the policy, other cars scripted</th>'
                   f'<th colspan="{len(all_cols)}" class="c2">Case 2: every car on the policy</th></tr>')
    out.append('<tr><th>Scenario</th>')
    for _, label, desc in COLUMNS:
        out.append(f'<th title="{html.escape(desc)}">{html.escape(label)}</th>')
    for idx, (_, label, desc) in enumerate(all_cols):
        out.append(f'<th title="{html.escape(desc)}" class="{"c2" if idx == 0 else ""}">{html.escape(label)}</th>')
    out.append('</tr></thead><tbody>')
    current = None
    for spec in ordered:
        if spec["category"] != current:
            current = spec["category"]
            out.append(f'<tr class="cat"><td colspan="{len(COLUMNS) + len(all_cols) + 1}">{html.escape(current)}</td></tr>')
        out.append(f'<tr><td><a href="#{spec["name"]}">{html.escape(spec["title"])}</a><div class="sub">{spec["town"]}</div></td>')
        for tag, _, _ in COLUMNS:
            entry = results.get(spec["name"], {}).get(tag)
            cls, long_text, short = verdict(entry)
            link = links.get((spec["name"], tag))
            rev = entry.get("reverse_m", 0.0) if entry else 0.0
            extra = f'<div class="sub">reversed {rev:.1f} m</div>' if rev and rev > 0.5 else ""
            cell = f'<a href="{link}" target="_blank">{short}</a>' if link else short
            out.append(f'<td class="{cls}" title="{html.escape(long_text)}">{cell}{extra}</td>')
        for idx, (tag, _, _) in enumerate(all_cols):
            entry = all_results.get(spec["name"], {}).get(tag)
            cls, long_text, short = verdict(entry)
            link = all_links.get((spec["name"], tag))
            cell = f'<a href="{link}" target="_blank">{short}</a>' if link else short
            line = scene_line(entry)
            extra = f'<div class="sub">{html.escape(line)}</div>' if line else ""
            out.append(f'<td class="{cls}{" c2" if idx == 0 else ""}" title="{html.escape(long_text)}">{cell}{extra}</td>')
        out.append('</tr>')
    out.append('</tbody></table></div><p class="note">Each cell is the ego car\'s outcome. Times are when the ego reached its '
               'final goal. COLLISION = the ego caused it (simulator at-fault rule); HIT BY OTHER = another agent ran into it '
               '(in case 1 the others replay fixed paths and never brake). STUCK = standing still for the last 20 s without '
               'reaching the goal; DNF = moving but not there when the scenario ended. Case 2 cells add the whole scene: '
               'how many policy cars (ego included) finished their route and how many crashed.</p></section>')

    current = None
    for spec in ordered:
        if spec["category"] != current:
            current = spec["category"]
            out.append(f'<h2 class="cathead">{html.escape(current)}</h2>')
        out.append(f'<article id="{spec["name"]}" class="card"><div class="cardgrid">')
        out.append(f'<div class="imgs"><figure><img src="previews/{spec["name"]}.png" alt="scenario map of {html.escape(spec["title"])}" loading="lazy">'
                   '<figcaption>Scenario: ego reference coloured by time, red lines = scripted agents, grey = parked, star = goal</figcaption></figure>'
                   f'<figure><img src="paths/{spec["name"]}.png" alt="paths driven in {html.escape(spec["title"])}" loading="lazy">'
                   '<figcaption>Case 1: what each run actually drove (X = first collision/offroad)</figcaption></figure>'
                   + (f'<figure><img src="paths_allcars/{spec["name"]}.png" alt="ego paths with every car on the policy in {html.escape(spec["title"])}" loading="lazy">'
                      '<figcaption>Case 2: the ego\'s path in each seed\'s run with every car on the policy (X = ego crash, dots = where other policy cars first crashed or left the road, star = goal)</figcaption></figure>'
                      if all_cols else '') + '</div>')
        out.append('<div>')
        out.append(f'<h3>{html.escape(spec["title"])}</h3><div class="meta">{spec["town"]} &middot; {spec["duration_s"]:.0f} s &middot; '
                   f'{spec["num_actors"] - 1} other agents &middot; <code>{spec["name"]}</code></div>')
        out.append(f'<p>{html.escape(spec["test"])}</p><p class="succ"><b>Success:</b> {html.escape(spec["success"])}</p>')
        if spec["name"] in insights:
            out.append(f'<p class="insight"><b>What happened:</b> {html.escape(insights[spec["name"]])}</p>')
        notes = [n for n in spec.get("notes", []) if not n.startswith("pruned")]
        if notes:
            out.append('<p class="notes">Reference: ' + html.escape("; ".join(notes)) + '</p>')
        zone = spec.get("speed_zone")
        zone_head = "<th>Zone max / over limit</th>" if zone else ""
        out.append('<table class="detail"><thead><tr><th></th><th>Outcome</th><th>Path</th><th>Reversed</th><th>Max speed</th>'
                   f'<th>Hardest brake</th>{zone_head}<th>Replay</th></tr></thead><tbody>')
        for tag, label, _ in COLUMNS:
            entry = results.get(spec["name"], {}).get(tag)
            cls, long_text, _ = verdict(entry)
            link = links.get((spec["name"], tag))
            e = entry or {}
            zone_cell = (f'<td>{fmt(e.get("zone_max_speed_mps"), 1, " m/s")} / {fmt(e.get("zone_over_limit_s"), 1, " s")}</td>'
                         if zone else "")
            brake = e.get("max_brake_mps2") if tag != "reference" else None
            replay_cell = f'<a href="{link}" target="_blank">open</a>' if link else "-"
            out.append(f'<tr><td>{html.escape(label)}</td><td class="{cls}">{html.escape(long_text)}</td>'
                       f'<td>{fmt(e.get("path_m"), 0, " m")}</td><td>{fmt(e.get("reverse_m"), 1, " m")}</td>'
                       f'<td>{fmt(e.get("max_speed_mps"), 1, " m/s")}</td><td>{fmt(brake, 1, " m/s&sup2;")}</td>'
                       f'{zone_cell}<td>{replay_cell}</td></tr>')
        out.append('</tbody></table>')
        if all_cols:
            all_spec = all_results.get(spec["name"], {})
            out.append('<h4>Case 2: every car on the policy</h4>')
            if spec["name"] in all_insights:
                out.append(f'<p class="insight"><b>What happened:</b> {html.escape(all_insights[spec["name"]])}</p>')
            out.append('<table class="detail"><thead><tr><th></th><th>Ego outcome</th>'
                       + "".join(f"<th>{label}</th>" for _, label in SCENE_FIELDS) + '<th>Replay</th><th>Video</th></tr></thead><tbody>')
            for tag, label, _ in all_cols:
                entry = all_spec.get(tag)
                cls, long_text, _ = verdict(entry)
                scene = (entry or {}).get("scene") or {}
                link = all_links.get((spec["name"], tag))
                replay_cell = f'<a href="{link}" target="_blank">open</a>' if link else "-"
                video = f'videos_allcars/{spec["name"]}__{tag}.mp4'
                video_cell = f'<a href="{video}" target="_blank">mp4</a>' if (gallery / video).exists() else "-"
                out.append(f'<tr><td>{html.escape(label)}</td><td class="{cls}">{html.escape(long_text)}</td>'
                           + "".join(f'<td>{scene.get(key, "-")}</td>' for key, _ in SCENE_FIELDS)
                           + f'<td>{replay_cell}</td><td>{video_cell}</td></tr>')
            out.append('</tbody></table>')
        out.append('</div></div></article>')

    out.append(PROTOCOL)
    out.append('</main></body></html>')
    (gallery / "index.html").write_text("\n".join(out))
    print("wrote", gallery / "index.html")


PAGE_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maplet Stress Tests</title>
<style>
:root{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6b6b70;--card:#ffffff;--line:#e2e2e0;--good:#1f7a4d;--goodbg:#e6f4ec;--bad:#b42318;--badbg:#fdecea;--warn:#9a6700;--warnbg:#fff4d6;--hit:#9a3412;--hitbg:#fde9dc;--accent:#2457c5;--hl:#eef3ff}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--card:#1d1d21;--line:#2e2e34;--good:#6fd19b;--goodbg:#14301f;--bad:#ff8a80;--badbg:#3a1714;--warn:#f2c661;--warnbg:#3a2e10;--hit:#ffb48a;--hitbg:#3a2210;--accent:#8fb0ff;--hl:#1c2540}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--card:#1d1d21;--line:#2e2e34;--good:#6fd19b;--goodbg:#14301f;--bad:#ff8a80;--badbg:#3a1714;--warn:#f2c661;--warnbg:#3a2e10;--hit:#ffb48a;--hitbg:#3a2210;--accent:#8fb0ff;--hl:#1c2540}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:8px 0 6px}h2{font-size:20px;margin:36px 0 12px}h3{margin:0 0 4px;font-size:17px}
a{color:var(--accent)} .lede{color:var(--muted);max-width:900px}
.totals{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:16px}
.tot{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tl{font-size:13px;color:var(--muted)}.tv{font-size:26px;font-weight:650}.tv span{font-size:15px;color:var(--muted)}.ts{font-size:12px;color:var(--muted)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%}
.matrix th,.matrix td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:center;font-size:14px;white-space:nowrap}
.matrix td:first-child,.matrix th:first-child{text-align:left;white-space:normal;min-width:220px}
.matrix tr.cat td{background:transparent;font-weight:650;text-align:left;padding-top:14px;color:var(--muted);font-size:13px;text-transform:uppercase;letter-spacing:.04em}
td.good{background:var(--goodbg);color:var(--good)}td.bad{background:var(--badbg);color:var(--bad);font-weight:600}td.warn{background:var(--warnbg);color:var(--warn)}
td.hit{background:var(--hitbg);color:var(--hit);font-weight:600}
td.good a,td.bad a,td.warn a,td.hit a{color:inherit}
.imgs{display:flex;flex-direction:column;gap:8px}figure{margin:0}figcaption{font-size:11px;color:var(--muted);margin-top:2px}
.insight{background:var(--hl);border-left:3px solid var(--accent);padding:6px 10px;border-radius:4px}
.sub{font-size:11px;color:var(--muted);font-weight:400}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin:12px 0}
.cardgrid{display:grid;grid-template-columns:minmax(0,420px) minmax(0,1fr);gap:16px}
@media (max-width:820px){.cardgrid{grid-template-columns:1fr}}
.card img{width:100%;border-radius:8px;border:1px solid var(--line);background:#fff}
.meta{font-size:12px;color:var(--muted);margin-bottom:6px}.succ{font-size:14px}.notes{font-size:12px;color:var(--muted)}
.detail th,.detail td{border-bottom:1px solid var(--line);padding:4px 6px;font-size:13px;text-align:left}
code{font-size:12px}.note{font-size:12px;color:var(--muted)}
.cathead{border-top:1px solid var(--line);padding-top:18px}
.protocol li{margin:4px 0}
.tothead{font-size:16px;margin:18px 0 0}
.matrix tr.group th{font-size:12px;color:var(--muted);font-weight:600;border-bottom:none}
.matrix .c2{border-left:2px solid var(--line)}
h4{margin:14px 0 6px;font-size:15px}
</style></head><body><main>"""

PROTOCOL = """<section class="protocol"><h2>How these were run</h2><ul>
<li>Code: <code>3.0</code> at <code>cda8d310</code> in an isolated worktree (<code>aditya/og3-maplets</code>); maps, builder and checks in <code>data_utils/maplets/</code>.</li>
<li>Policies: the three released checkpoints <code>weights/opengigaflow_v_1_0_0_seed_{1000,2000,3000}/final_model.pt</code>, unmodified, with their own <code>config.yaml</code>.</li>
<li>Evaluation: <code>opengigaflow eval</code> with one single-scenario benchmark per maplet; replay mode, <code>control_sdc_only</code> (only the ego is driven by the policy; every other agent follows its scripted log and does not react), 10 Hz, deterministic mean action, CPU float32, shared eval settings of <code>benchmark.yaml</code> (goal radius 10 m, goals every 30 m along the route, reward randomisation off).</li>
<li>Goals: the ego's route is stored in the map; goals sit every 30 m along it (60 m on the highways; closures: one goal at the destination) and the final goal is the route end. A goal counts once the car is within 10 m, at any speed (<code>goal_reach_requires_speed=false</code>, as in the repo's <code>nuplan_single</code> benchmark).</li>
<li>Road closures are all stale-navigation: a road-edge barrier plus barrels, but the lane graph and each car's stored route stay as they were before the closure, so the goal and the lane-distance observations point through the barrier. Each closure maplet has a single goal, at the destination (goal spacing longer than the route), because 30 m breadcrumbs would put goals on the closed stretch where no driver can reach them. The scripted reference shows a detour exists.</li>
<li>Success = the simulator retired the ego at its route end before any collision or offroad. A collision is listed even when the other agent caused it; the tooltip says when the simulator judged it not at fault.</li>
<li>Case 2 (every car on the policy): replay mode with <code>control_mode=control_vehicles</code>, so every vehicle with a route is driven by the same checkpoint. Each moving car up to 6 m long gets a lane route from its scripted start lane to its scripted end lane. A car that changes lanes mid-lane is routed to the lane next to its scripted end, and a car that turns around at a closure starts its route on the lane after the turn, as the ego's does. Cars that enter after the first frame join through a new, off-by-default option, <code>env.replay_late_spawn</code> (added in this worktree only): each joins at its first scripted pose, speed and time, and waits while that spot, plus 1 s of road ahead, is occupied. Trucks and buses longer than 6 m (the simulator's limit for policy cars), parked or stalled cars, barrels and pedestrians stay scripted. A car that crashes stops in place (the eval's <code>collision_behavior=stop</code>); a car is retired within 10 m of its route end.</li>
</ul></section>"""

if __name__ == "__main__":
    main()
