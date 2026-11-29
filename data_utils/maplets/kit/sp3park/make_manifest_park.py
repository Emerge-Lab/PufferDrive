"""Recorder manifest for the forward-goal parking videos: policy seed 1000 with each partner type, plus the scripted reference ego.
Usage: make_manifest_park.py <episodes_dir> <out_root> <manifest.json> <folder_number> <scenario>"""
import json
import sys
from pathlib import Path

ZOOM_PX_PER_M = 25.0
EGOS = [(partners, "seed1000") for partners in ("all-self-driven", "idm-partners", "pdm-partners", "scripted-partners")] + [
    ("scripted-partners", "scripted-ego")]


def main():
    episodes, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    name = sys.argv[5]
    folder = f"{int(sys.argv[4]):02d}_{name}"
    jobs = []
    for partners, ego in EGOS:
        found = sorted(episodes.glob(f"*/{name}/{name}__{partners}__{ego}__*.html"))
        assert len(found) == 1, (partners, ego, found)
        jobs.append({"html": str(found[0]), "zoom": ZOOM_PX_PER_M, "speed": 2, "hide_hud": True, "hide_ghost": True, "video_fps": 60,
                     "result": found[0].stem.rsplit("__", 1)[1], "mp4": str(out_root / folder / f"{found[0].stem}.mp4")})
    Path(sys.argv[3]).write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "episodes")


if __name__ == "__main__":
    main()
