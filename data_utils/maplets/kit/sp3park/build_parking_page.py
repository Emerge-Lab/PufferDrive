"""Gallery page of the parking and leaving-parking videos recorded without the red scripted reference, with download links
and links to the matching HTML replays. Usage: build_parking_page.py <gallery_root>"""
import html
import sys
from pathlib import Path

VIDEOS = Path("/scratch/ag11023/og3_selected_videos_selfplay_settings")
# (heading, videos folder, replay category folder, scenario, what it tests)
SECTIONS = [
    ("Parking a car", "06_parallel_park_town01", "3_parking", "parallel_park_town01",
     "Reverse into the space between two parked cars; the goal (1 m radius) is the space centre."),
    ("Parallel parking test: judged on the final pose (new)", "14_parallel_park_test_town01", "3_parking", "parallel_park_test_town01",
     "Same street and 8.0 m space. The goal only marks the space, so the episode never ends early on a crooked arrival. After 60 s the "
     "car passes only if it is fully inside the space (0.1 m clear of both parked cars), within 0.5 m of the parked line, within 10 deg "
     "of straight, stopped, and never touched anything. Any number of moves is allowed."),
    ("Parking a car, three goals stepping into the space (new)", "15_parallel_park_goal_chain_town01", "3_parking",
     "parallel_park_goal_chain_town01",
     "The original test with three 1 m goals instead of one: the space centre, then 0.7 m and 1.4 m further forward. The first two "
     "count at any speed, the last below 1 m/s, so reaching the first one crooked no longer ends the episode."),
    ("Parking a car, goal on the front car (new)", "12_parallel_park_forward_town01", "3_parking", "parallel_park_forward_town01",
     "Same space, but the goal sits on the front parked car with a 6.41 m radius whose edge is 0.1 m behind the space centre, "
     "so it only counts once the car is nearly parked."),
    ("Parking a car, small goal almost over the front car (new)", "13_parallel_park_front_small_goal_town01", "3_parking",
     "parallel_park_front_small_goal_town01",
     "Same space and the same 1 m goal radius, but the goal sits almost over the front parked car (0.3 m of the goal circle is "
     "behind it). No car can reach it without touching the front car, so this shows how deep and how straight each ego parks."),
    ("Getting out of parking (1): tight spot", "07_tight_unpark_town01", "3_parking", "tight_unpark_town01",
     "Boxed in tight at the kerb: several moves to get out, then drive down the street."),
    ("Getting out of parking (2): reverse out", "08_reverse_unpark_town01", "4_reversal", "reverse_unpark_town01",
     "Boxed in at the kerb: reverse to get out, then drive down the street."),
]
# self-play chain sweep, 60 s episodes: (scenario, card label)
SWEEP_FOLDER = "16_chain_sweep_selfplay"
SWEEP = [("parallel_park_goal_chain_60s_town01", "Goals 0.7 m apart (x = 50, 50.7, 51.4)"),
         ("parallel_park_goal_chain_2m_town01", "Goals 2 m apart (x = 50, 52, 54)"),
         ("parallel_park_goal_chain_4m_town01", "Goals 4 m apart (x = 50, 54, 58: last over the front car)"),
         ("parallel_park_goal_chain_4m_120s_town01", "Goals 4 m apart, 120 s episode"),
         ("parallel_park_goal_chain_6m_town01", "Goals 6 m apart (x = 50, 56, 62: last over the next parked car)")]
# (file-name partners tag, file-name ego tag, card label)
CARDS = [("all-self-driven", "seed1000", "Policy 1000, self-driven partners"),
         ("scripted-partners", "seed1000", "Policy 1000, scripted partners"),
         ("scripted-partners", "scripted-ego", "Scripted reference ego")]


def card(label, word, video_rel, replay_rel):
    return (f'<div class="card"><div class="cardhead"><span>{html.escape(label)}</span><span class="{word.lower()}">{word}</span></div>'
            f'<video controls preload="metadata" src="{video_rel}"></video>'
            f'<div class="links"><a href="{video_rel}" download>Download video</a><a href="{replay_rel}">HTML replay</a></div></div>')


def main():
    root = Path(sys.argv[1])
    body = []
    for heading, folder, category, name, test in SECTIONS:
        cards = []
        for partners, ego, label in CARDS:
            found = sorted((VIDEOS / folder).glob(f"{name}__{partners}__{ego}__*.mp4"))
            if not found:
                continue
            assert len(found) == 1, found
            stem = found[0].stem
            cards.append(card(label, stem.rsplit("__", 1)[1], f"selected_videos/{folder}/{found[0].name}",
                              f"selfplay_settings/{category}/{name}/{stem}.html"))
        body.append(f'<section><h2>{html.escape(heading)}</h2><p class="sub">{html.escape(test)} <code>{name}</code></p>'
                    f'<div class="grid">{"".join(cards)}</div></section>')
    sweep_cards = []
    for name, label in SWEEP:
        found = sorted((VIDEOS / SWEEP_FOLDER).glob(f"{name}__all-self-driven__seed1000__*.mp4"))
        if len(found) != 1:
            continue
        sweep_cards.append(card(label, found[0].stem.rsplit("__", 1)[1], f"selected_videos/{SWEEP_FOLDER}/{found[0].name}",
                                f"selected_videos/{SWEEP_FOLDER}/{found[0].stem}.html"))
    sweep = ("<section><h2>Self-play chain sweep: three goals stepping forward, 60 s episodes (new)</h2><p class=\"sub\">Policy 1000 with every car self-driven. Goal 1 is the space centre; goals 2 and 3 step forward by the spacing (they may sit over the parked cars). Each goal counts within 1 m, the last only below 1 m/s.</p>"
             f'<div class="grid">{"".join(sweep_cards)}</div></section>')
    page = PAGE_HEAD + sweep + "".join(body) + PAGE_TAIL
    (root / "parking_videos.html").write_text(page)
    print("wrote", root / "parking_videos.html", len(body), "sections")


PAGE_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Parking Videos</title><style>
:root{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6b6b70;--card:#ffffff;--line:#e2e2e0;--good:#1f7a4d;--bad:#b42318;--accent:#2457c5}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--card:#1d1d21;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececef;--muted:#a0a0a8;--card:#1d1d21;--line:#2e2e34;--good:#6fd19b;--bad:#ff8a80;--accent:#8fb0ff}
body{margin:0 auto;max-width:1400px;padding:20px 16px;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent);text-decoration:none} h2{margin:28px 0 4px} .sub{color:var(--muted);margin:0 0 12px;font-size:14px} code{font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
.cardhead{display:flex;justify-content:space-between;font-weight:600;margin-bottom:6px;font-size:14px}
video{width:100%;border-radius:6px;background:#000;display:block} .links{display:flex;gap:16px;margin-top:6px;font-size:14px}
.pass{color:var(--good)} .fail{color:var(--bad)}
</style></head><body>
<p><a href="index.html">&larr; Gallery</a> &middot; <a href="selfplay_settings/index.html">All HTML replays</a></p>
<h1>Parking videos, without the red scripted reference</h1>
<p class="sub">3.0 self-play eval settings (15 Hz). Ego = policy seed 1000 unless the card says otherwise; 2x speed, camera on the ego.
The red dashed box and line of the scripted reference are hidden. Only parked cars share these streets, so every partner type
gives the same episode. The HTML replays open with the red reference off too (press G to show it).
<a href="downloads/og3_leaving_parking_no_red_reference.zip" download>Download the leaving-parking videos (zip)</a> &middot;
<a href="downloads/og3_selected_videos_selfplay_settings.zip" download>all 49 selected videos (zip)</a></p>
"""
PAGE_TAIL = "</body></html>\n"

if __name__ == "__main__":
    main()
