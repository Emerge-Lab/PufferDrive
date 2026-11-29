"""Preview a maplet .bin: roads, the ego reference path, scripted actors and boxes at a few times."""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_map_bin import read_bin  # noqa: E402
from maplet_lib import box_corners  # noqa: E402


def draw(bin_path, png_path, snapshot_s=(), title=None, mark_frames=(), view_override=None, highlight_agents=(), others_at_s=None, stagger_labels=False):
    data = read_bin(Path(bin_path))
    spec_path = Path(bin_path).with_suffix(".json")
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    agents_pre = data["agents"]
    pts = []
    for idx, agent in enumerate(agents_pre):
        cols = agent["cols"]
        valid = np.asarray(cols["valid"], bool)
        if not valid.any():
            continue
        xs_a, ys_a = np.asarray(cols["x"])[valid], np.asarray(cols["y"])[valid]
        pts.append(np.stack([xs_a, ys_a], axis=1) if idx == 0 else np.array([[xs_a[0], ys_a[0]]]))
    if spec.get("goal_xy"):
        pts.append(np.array([spec["goal_xy"]]))
    allp = np.concatenate(pts)
    margin = 18.0
    view = [allp[:, 0].min() - margin, allp[:, 0].max() + margin, allp[:, 1].min() - margin, allp[:, 1].max() + margin]
    bbox0 = spec.get("crop_bbox")
    if view_override is not None:
        view = list(view_override)
    elif bbox0:
        view = [max(view[0], bbox0[0]), min(view[1], bbox0[1]), max(view[2], bbox0[2]), min(view[3], bbox0[3])]
    aspect = (view[3] - view[2]) / max(view[1] - view[0], 1.0)
    fig, ax = plt.subplots(figsize=(10, float(np.clip(10 * aspect + 1.2, 3.6, 10.5))))
    for road in data["roads"]:
        xs, ys = np.asarray(road["x"]), np.asarray(road["y"])
        t = road["type"]
        if 0 <= t <= 9:
            ax.plot(xs, ys, color="#9fb7d6", lw=0.7, zorder=1)
        elif 20 <= t <= 29:
            ax.plot(xs, ys, color="black", lw=1.2, zorder=2)
        elif 10 <= t <= 19:
            ax.plot(xs, ys, color="0.85", lw=0.5, zorder=1)
    route = spec.get("ego_route", [])
    for lane_id in route:
        road = data["roads"][lane_id]
        ax.plot(road["x"], road["y"], color="#f2a541", lw=3.0, alpha=0.5, zorder=2)
    dt = float(data["log_dt"])
    agents = data["agents"]
    for idx, agent in enumerate(agents):
        cols = agent["cols"]
        valid = np.asarray(cols["valid"], bool)
        xs, ys = np.asarray(cols["x"])[valid], np.asarray(cols["y"])[valid]
        if idx == 0:
            sc = ax.scatter(xs, ys, c=np.nonzero(valid)[0] * dt, cmap="viridis", s=3, zorder=5)
            fig.colorbar(sc, ax=ax, label="reference time (s)", shrink=0.8, orientation="horizontal", pad=0.08, aspect=40)
        elif idx in highlight_agents and len(xs):
            ax.plot(xs, ys, color="#c0392b", lw=1.8, ls="--", alpha=0.9, zorder=3)
        elif np.ptp(xs) + np.ptp(ys) > 0.5 if len(xs) else False:
            ax.plot(xs, ys, color="#c0392b", lw=0.6, alpha=0.6, zorder=3)
    for snap_idx, t_s in enumerate(snapshot_s):
        frame = int(round(t_s / dt))
        for idx, agent in enumerate(agents):
            cols = agent["cols"]
            if frame >= agent["T"] or not cols["valid"][frame]:
                continue
            is_static = agent["type"] == 1 and abs(cols["vx"][frame]) + abs(cols["vy"][frame]) < 0.05
            background_mover = others_at_s is not None and idx != 0 and idx not in highlight_agents and not is_static
            if background_mover and abs(t_s - others_at_s) > 1e-6:
                continue
            corners = box_corners(cols["x"][frame], cols["y"][frame], cols["h"][frame], cols["len"][frame], cols["wid"][frame])
            color = "#2e86de" if idx == 0 else ("#7f8c8d" if is_static else "#c0392b")
            ax.fill(corners[:, 0], corners[:, 1], color=color, alpha=0.15 if background_mover else 0.35, zorder=4)
            if idx == 0 and stagger_labels:
                ax.annotate(f"{t_s:g}s", (cols["x"][frame], cols["y"][frame]), xytext=(0, 11 if snap_idx % 2 == 0 else -15),
                            textcoords="offset points", ha="center", fontsize=7, zorder=6)
            elif idx == 0:
                ax.text(cols["x"][frame], cols["y"][frame], f"{t_s:g}s", fontsize=7, zorder=6)
            elif idx in highlight_agents:
                ax.annotate(f"{t_s:g}s", (cols["x"][frame], cols["y"][frame]), xytext=(0, 11), textcoords="offset points",
                            ha="center", fontsize=7, color="#922b21", zorder=6)
    for frame in mark_frames:
        cols = agents[0]["cols"]
        ax.plot(cols["x"][frame], cols["y"][frame], "x", color="red", ms=10, zorder=7)
    if spec.get("goal_xy"):
        ax.plot(*spec["goal_xy"], marker="*", color="gold", ms=18, mec="black", zorder=8)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")
    ax.set_title(title or spec.get("title", Path(bin_path).stem), fontsize=11)
    ax.grid(True, lw=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    bin_path, png_path = sys.argv[1], sys.argv[2]
    snaps = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 and sys.argv[3] else ()
    marks = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 and sys.argv[4] else ()
    draw(bin_path, png_path, snaps, mark_frames=marks)
    print("wrote", png_path)
