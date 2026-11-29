"""Every video's duration must equal its replay's frame count x dt / playback speed."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from replay_header import header  # noqa: E402

bad = []
for job in json.loads(Path(sys.argv[1]).read_text()):
    replay = header(job["html"])
    frames, dt_s = replay["frames"], replay.get("dt_seconds", 0.1)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=width,height", "-of", "json", job["mp4"]],
                           capture_output=True, text=True, check=True)
    info = json.loads(probe.stdout)
    duration = float(info["format"]["duration"])
    size = (info["streams"][0]["width"], info["streams"][0]["height"])
    if abs(duration - frames * dt_s / job.get("speed", 1)) > 0.05 or size != (1920, 1080):
        bad.append((Path(job["mp4"]).name, frames, duration, size))
print("videos", len(json.loads(Path(sys.argv[1]).read_text())), "mismatched", bad)
