"""Top-down mp4 of one maplet eval replay: python render_maplet_video.py <suite_dir> <experiments_root> <outname> <out_dir> <tag:name> [...]."""

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror_map_bin import read_bin  # noqa: E402
from opengigaflow.viz import read_replay_zlib  # noqa: E402

FRAME_W_PX, FRAME_H_PX, DPI = 1600, 900, 100
OUTPUT_FPS = 20  # replay frames are 0.1 s apart, so 20 fps plays at 2x
INVALID_COORD_M = -9000.0
STATIC_MOTION_M = 0.3
ZOOM_WIDTH_M = 90.0
VIEW_MARGIN_M = 12.0
TRAIL_FRAMES = 60
WIDE_ASPECT = 2.5
AGENT_I32_TYPE, AGENT_I32_VALID, AGENT_I32_ACTIVE, AGENT_I32_REMOVED = 1, 2, 3, 5
METRIC_COLLISION, METRIC_OFFROAD = 0, 1
PEDESTRIAN_TYPE = 2
COLORS = {"ego": "#16a34a", "policy": "#2563eb", "scripted": "#f59e0b", "static": "#9ca3af", "pedestrian": "#a855f7",
          "crashed": "#dc2626"}
LIGHT_COLORS = {1: "#dc2626", 2: "#f59e0b", 3: "#16a34a"}
LABELS = {"ego": "ego (policy)", "policy": "other policy cars", "scripted": "scripted moving vehicle (truck/bus)",
          "static": "parked / stalled / barrier", "pedestrian": "pedestrian", "crashed": "crashed or offroad (frozen)"}
# MAPLET_VIDEO_TRAFFIC: who drives the other cars -> (subtitle, legend for driven partners, status-line name, legend for scripted movers)
TRAFFIC_TEXT = {
    "selfplay": ("every car on the {seed} policy", "other policy cars", "policy cars", "scripted moving vehicle (truck/bus)"),
    "idm": ("ego on the {seed} policy, other cars driven by IDM", "IDM cars", "ego + IDM cars", "scripted moving vehicle (truck/bus)"),
    "pdm": ("ego on the {seed} policy, other cars driven by PDM", "PDM cars", "ego + PDM cars", "scripted moving vehicle (truck/bus)"),
    "scripted": ("ego on the {seed} policy, other cars replay their scripts (no reaction)", "other policy cars", "ego",
                 "scripted car (replays its log)"),
}


def agent_polygons(xs, ys, hs, lengths, widths):
    """Box with a pointed nose so heading is visible; returns (n, 5, 2)."""
    half_l, half_w = lengths / 2.0, widths / 2.0
    local_x = np.stack([-half_l, 0.6 * half_l, half_l, 0.6 * half_l, -half_l], axis=1)
    local_y = np.stack([-half_w, -half_w, np.zeros_like(half_w), half_w, half_w], axis=1)
    cos_h, sin_h = np.cos(hs)[:, None], np.sin(hs)[:, None]
    world_x = xs[:, None] + local_x * cos_h - local_y * sin_h
    world_y = ys[:, None] + local_x * sin_h + local_y * cos_h
    return np.stack([world_x, world_y], axis=2)


def classify(f32, i32):
    live = (i32[:, :, AGENT_I32_VALID] == 1) & (i32[:, :, AGENT_I32_REMOVED] == 0) & (f32[:, :, 0] > INVALID_COORD_M)
    kinds = []
    for slot in range(f32.shape[1]):
        if slot == 0:
            kinds.append("ego")
        elif i32[:, slot, AGENT_I32_TYPE].max() == PEDESTRIAN_TYPE:
            kinds.append("pedestrian")
        elif (i32[:, slot, AGENT_I32_ACTIVE] == 1).any():
            kinds.append("policy")
        elif live[:, slot].any() and np.ptp(f32[live[:, slot], slot, 0]) + np.ptp(f32[live[:, slot], slot, 1]) > STATIC_MOTION_M:
            kinds.append("scripted")
        else:
            kinds.append("static")
    return live, kinds


def draw_map(ax, data):
    lanes, edges = [], []
    for road in data["roads"]:
        pts = np.stack([road["x"], road["y"]], axis=1)
        if 0 <= road["type"] <= 9:
            lanes.append(pts)
        elif 20 <= road["type"] <= 29:
            edges.append(pts)
    ax.add_collection(LineCollection(lanes, colors="#d6dde8", linewidths=0.8, zorder=1))
    ax.add_collection(LineCollection(edges, colors="#1f2937", linewidths=1.3, zorder=2))
    lights = [t for t in data["traffic"] if t["states"]]
    segments = [[(t["stop_line"][0], t["stop_line"][1]), (t["stop_line"][3], t["stop_line"][4])] for t in lights]
    light_lines = LineCollection(segments, colors="#9ca3af", linewidths=3.0, zorder=3)
    ax.add_collection(light_lines)
    return lights, light_lines


def scene_view(f32, live, spec):
    xs, ys = f32[:, :, 0][live], f32[:, :, 1][live]
    x0, x1, y0, y1 = spec["crop_bbox"]
    view = [max(x0, xs.min() - VIEW_MARGIN_M), min(x1, xs.max() + VIEW_MARGIN_M),
            max(y0, ys.min() - VIEW_MARGIN_M), min(y1, ys.max() + VIEW_MARGIN_M)]
    return view


def render(spec, data, replay_path, out_path, tag, traffic="selfplay"):
    subtitle, partner_label, status_name, scripted_label = TRAFFIC_TEXT[traffic]
    labels = {**LABELS, "policy": partner_label, "scripted": scripted_label}
    _, chunks = read_replay_zlib(replay_path, ["agent_f32", "agent_i32", "metrics_f32"])
    f32, i32, metrics = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    frame_count, slot_count = f32.shape[0], f32.shape[1]
    live, kinds = classify(f32, i32)
    crashed_by = np.maximum.accumulate((metrics[:, :, METRIC_COLLISION] > 0) | (metrics[:, :, METRIC_OFFROAD] > 0), axis=0)
    finished_by = np.zeros((frame_count, slot_count), bool)
    for slot in range(slot_count):
        idx = np.nonzero(live[:, slot])[0]
        if len(idx) and idx[-1] + 1 < frame_count and i32[idx[-1] + 1, slot, AGENT_I32_REMOVED] == 1 and not crashed_by[-1, slot]:
            finished_by[idx[-1] + 1:, slot] = True
    policy_slots = [s for s, k in enumerate(kinds) if k in ("ego", "policy")]

    view = scene_view(f32, live, spec)
    wide = (view[1] - view[0]) / max(view[3] - view[2], 1.0) > WIDE_ASPECT
    fig = plt.figure(figsize=(FRAME_W_PX / DPI, FRAME_H_PX / DPI), dpi=DPI)
    if wide:
        ax_full = fig.add_axes([0.02, 0.62, 0.96, 0.26])
        ax_zoom = fig.add_axes([0.02, 0.04, 0.96, 0.55])
    else:
        ax_full = fig.add_axes([0.01, 0.04, 0.49, 0.84])
        ax_zoom = fig.add_axes([0.51, 0.04, 0.48, 0.84])
    panels = []
    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("#f8fafc")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        lights, light_lines = draw_map(ax, data)
        ax.plot(*spec["goal_xy"], marker="*", color="gold", ms=16, mec="black", zorder=6)
        boxes = PolyCollection([], zorder=5, linewidths=0.6, edgecolors="#111827")
        ax.add_collection(boxes)
        trail, = ax.plot([], [], color=COLORS["ego"], lw=2.0, alpha=0.6, zorder=4)
        panels.append((ax, boxes, light_lines, trail))
    ax_full.set_xlim(view[0], view[1])
    ax_full.set_ylim(view[2], view[3])
    ax_full.set_title("whole scene", fontsize=10, loc="left")
    zoom_title = ax_zoom.set_title("following the ego", fontsize=10, loc="left")
    first_crash = {s: int(np.argmax(crashed_by[:, s])) for s in policy_slots if crashed_by[-1, s]}
    zoom_aspect = (ax_zoom.get_position().height * FRAME_H_PX) / (ax_zoom.get_position().width * FRAME_W_PX)
    seed = tag.replace("seed_", "seed ")
    fig.text(0.01, 0.965, f"{spec['title']}", fontsize=15, weight="bold", va="center")
    fig.text(0.01, 0.925, f"{subtitle.format(seed=seed)}  ·  {spec['town']}  ·  played at 2x speed", fontsize=11, va="center", color="#374151")
    status = fig.text(0.99, 0.945, "", fontsize=12, ha="right", va="center", family="monospace")
    fig.legend(handles=[Patch(facecolor=COLORS[k], edgecolor="#111827", label=labels[k]) for k in
                        ("ego", "policy", "scripted", "static", "pedestrian", "crashed") if k in kinds or k == "crashed"],
               loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.005))

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{FRAME_W_PX}x{FRAME_H_PX}",
           "-r", str(OUTPUT_FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "veryfast",
           "-movflags", "+faststart", str(out_path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ego_center = (f32[0, 0, 0], f32[0, 0, 1])
    lengths, widths = f32[:, :, 4], f32[:, :, 5]
    for frame in range(frame_count):
        on = np.nonzero(live[frame])[0]
        polys = agent_polygons(f32[frame, on, 0], f32[frame, on, 1], f32[frame, on, 3], lengths[frame, on], widths[frame, on])
        colors = [COLORS["crashed"] if crashed_by[frame, s] else COLORS[kinds[s]] for s in on]
        crashes_so_far = [(t, s) for s, t in first_crash.items() if t <= frame]
        if live[frame, 0]:
            ego_center = (f32[frame, 0, 0], f32[frame, 0, 1])
            zoom_center = ego_center
        elif crashes_so_far:
            crash_t, crash_slot = max(crashes_so_far)
            zoom_center = (f32[crash_t, crash_slot, 0], f32[crash_t, crash_slot, 1])
            zoom_title.set_text("ego finished: zoom on the latest crash")
        else:
            zoom_center = ego_center
            zoom_title.set_text("ego finished")
        trail_idx = [t for t in range(max(0, frame - TRAIL_FRAMES), frame + 1) if live[t, 0]]
        for ax, boxes, light_lines, trail in panels:
            boxes.set_verts(list(polys))
            boxes.set_facecolors(colors)
            light_lines.set_colors([LIGHT_COLORS.get(t["states"][min(frame, len(t["states"]) - 1)], "#9ca3af") for t in lights])
            trail.set_data(f32[trail_idx, 0, 0], f32[trail_idx, 0, 1])
        half_w = ZOOM_WIDTH_M / 2.0
        ax_zoom.set_xlim(zoom_center[0] - half_w, zoom_center[0] + half_w)
        ax_zoom.set_ylim(zoom_center[1] - half_w * zoom_aspect, zoom_center[1] + half_w * zoom_aspect)
        on_road = sum(1 for s in policy_slots if live[frame, s])
        done = int(finished_by[frame, policy_slots].sum())
        crashed = int(crashed_by[frame, policy_slots].sum())
        ego_state = "finished" if finished_by[frame, 0] else ("CRASHED" if crashed_by[frame, 0] else f"{f32[frame, 0, 6]:4.1f} m/s")
        status.set_text(f"t = {frame / 10:5.1f} s   ego {ego_state}\n"
                        f"{status_name}: {on_road:2d} driving  {done:2d} finished  {crashed:d} crashed")
        fig.canvas.draw()
        encoder.stdin.write(fig.canvas.buffer_rgba().tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    plt.close(fig)


def main():
    suite, root, outname, out_dir = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[5:]:
        tag, name = job.split(":")
        spec = json.loads((suite / f"{name}.json").read_text())
        replay = glob.glob(f"{root}/{tag}/{outname}/maplet_{name}/run/replays_zlib/*.replay.zlib")[0]
        out_path = out_dir / f"{name}__{tag}.mp4"
        render(spec, read_bin(suite / f"{name}.bin"), replay, out_path, tag, os.environ.get("MAPLET_VIDEO_TRAFFIC", "selfplay"))
        print("ok", out_path, flush=True)


if __name__ == "__main__":
    main()
