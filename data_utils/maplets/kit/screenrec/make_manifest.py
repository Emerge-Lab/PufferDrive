"""Manifest of the 44 selected seed-1000 episodes (11 scenarios x 4 partner types) for the screen recorder.
Usage: make_manifest.py <out_root> <manifest.json> [speed] [hide_hud 0/1] [video_fps] [episodes_dir]"""
import json
import sys
from pathlib import Path

EPISODES = Path("/scratch/ag11023/tmp/claude/og3maplets/episodes_build_seed1000/og3_eval_episodes_seed1000")
# (scenario, camera zoom in px per metre) in the order the user listed them
SCENARIOS = [
    ("stale_detour_sparse_town05", 9.0),
    ("stale_highway_bottleneck_town04", 7.0),
    ("stale_highway_short_blockade_town04", 7.0),
    ("ebrake_cutin_town06", 7.0),
    ("ebrake_lead_tight_town06", 7.0),
    ("parallel_park_town01", 25.0),
    ("tight_unpark_town01", 25.0),
    ("reverse_unpark_town01", 25.0),
    ("unprotected_left_town05", 10.0),
    ("ped_dart_town01", 14.0),
    ("stale_oncoming_short_town03", 9.0),
]
PARTNERS = ("all-self-driven", "idm-partners", "pdm-partners", "scripted-partners")


def main():
    out_root = Path(sys.argv[1])
    speed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    hide_hud = len(sys.argv) > 4 and sys.argv[4] == "1"
    video_fps = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    episodes = Path(sys.argv[6]) if len(sys.argv) > 6 else EPISODES
    jobs = []
    for number, (name, zoom) in enumerate(SCENARIOS, start=1):
        for partners in PARTNERS:
            found = sorted(episodes.glob(f"*/{name}/{name}__{partners}__seed1000__*.html"))
            assert len(found) == 1, (name, partners, found)
            stem = found[0].stem
            jobs.append({"html": str(found[0]), "zoom": zoom, "speed": speed, "hide_hud": hide_hud, "video_fps": video_fps,
                         "result": stem.rsplit("__", 1)[1],
                         "mp4": str(out_root / f"{number:02d}_{name}" / f"{stem}.mp4")})
    Path(sys.argv[2]).write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "episodes")


if __name__ == "__main__":
    main()
