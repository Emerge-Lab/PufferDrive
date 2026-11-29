"""Self-play chain sweep: print each run's outcome and write the recorder manifest for policy seed 1000.
Usage: chain_sweep_post.py <results_json> <manifest_out> <videos_root>"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_grid_gallery import solved, verdict  # noqa: E402

NAMES = ["parallel_park_goal_chain_60s_town01", "parallel_park_goal_chain_2m_town01", "parallel_park_goal_chain_4m_town01",
         "parallel_park_goal_chain_6m_town01"]
SEEDS = ("seed_1000", "seed_2000", "seed_3000")
results = json.loads(Path(sys.argv[1]).read_text())
jobs = []
for name in NAMES:
    for seed in SEEDS:
        entry = results[name][seed]
        print(name, seed, "PASS" if solved(entry) else "FAIL", "|", verdict(entry)[1],
              f"| goals {entry.get('goals_reached', -1):.0f} head {entry['park_heading_err_deg']:.0f} lat {entry['park_lateral_m']:.2f} "
              f"rev {entry['reverse_m']:.1f} goal_dist {entry['final_goal_dist_m']:.1f}")
    entry = results[name]["seed_1000"]
    word = "PASS" if solved(entry) else "FAIL"
    jobs.append({"html": entry["html"], "zoom": 25.0, "speed": 2, "hide_hud": True, "hide_ghost": True, "video_fps": 60, "result": word,
                 "mp4": str(Path(sys.argv[3]) / "16_chain_sweep_selfplay" / f"{name}__all-self-driven__seed1000__{word}.mp4")})
Path(sys.argv[2]).write_text(json.dumps(jobs, indent=1))
print(len(jobs), "videos in", sys.argv[2])
