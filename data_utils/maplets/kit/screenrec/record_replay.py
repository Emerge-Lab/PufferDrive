"""Screen-record self-contained replay HTMLs in headless Chromium: open the page, follow the ego at the job's playback speed,
capture every frame, encode to H.264 mp4. Usage: record_replay.py <manifest.json> <index> [max_frames]"""
import json
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEW_W, VIEW_H = 1920, 1080
DEFAULT_DT_S = 0.1  # pages written before the header carried dt_seconds are 10 Hz
DEFAULT_VIDEO_FPS = 30
HIDE_HUD_CSS = "#hud-telemetry, #obs-container { display: none !important; }"
JPEG_QUALITY = 92
LOAD_TIMEOUT_MS = 180_000
SCREENSHOT_TIMEOUT_MS = 120_000  # a loaded shared node can stall one frame past the 30 s default

SETUP_JS = """([zoom, speed, hideGhost]) => {
    document.getElementById('speedSel').value = String(speed); changeSpeed();
    followedId = agentAt(0, 0).id; isEgoCam = false;
    cam.z = zoom;
    if (hideGhost) { showGhost = false; document.getElementById('ghost-key').style.display = 'none'; }
    play = true; updateBtn();
    step = 0; draw(true);
    return {frames: H.frames, ego: followedId, dt_s: H.dt_seconds || 0.0, ghost: showGhost};
}"""


def record(job, max_frames):
    out = Path(job["mp4"])
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.mp4")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-gpu", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
        page.goto(Path(job["html"]).as_uri())
        page.wait_for_function("typeof H !== 'undefined' && H && document.getElementById('loading-overlay').style.display === 'none'",
                               timeout=LOAD_TIMEOUT_MS)
        page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        if job.get("hide_hud"):
            page.add_style_tag(content=HIDE_HUD_CSS)
        speed = job.get("speed", 1)
        info = page.evaluate(SETUP_JS, [job["zoom"], speed, bool(job.get("hide_ghost"))])
        frame_count = min(info["frames"], max_frames) if max_frames else info["frames"]
        input_fps = speed / (info["dt_s"] or DEFAULT_DT_S)
        encoder = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", f"{input_fps:.6f}", "-i", "-",
             "-vf", f"fps={job.get('video_fps', DEFAULT_VIDEO_FPS)}", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(partial)], stdin=subprocess.PIPE)
        for frame in range(frame_count):
            page.evaluate("f => { step = f; draw(true); }", frame)
            encoder.stdin.write(page.screenshot(type="jpeg", quality=JPEG_QUALITY, timeout=SCREENSHOT_TIMEOUT_MS))
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out}")
        browser.close()
    partial.rename(out)
    print("wrote", out, "frames", frame_count, "ego id", info["ego"], "ghost shown", info["ghost"], flush=True)


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    record(jobs[int(sys.argv[2])], max_frames)


if __name__ == "__main__":
    main()
