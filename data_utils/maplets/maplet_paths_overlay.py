"""Overlay the ego paths driven in each eval run on a maplet:
python maplet_paths_overlay.py <suite_dir> <experiments_root> <outname> <out_dir> [all_policy | grid:<scripted|idm|pdm|selfplay>]."""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror_map_bin import read_bin  # noqa: E402
from opengigaflow.viz import read_replay_zlib  # noqa: E402

RUNS = [("reference", "#555555", "--", "reference"), ("pdm", "#9b59b6", ":", "PDM"),
        ("seed_1000", "#1f77b4", "-", "seed 1000"), ("seed_2000", "#2ca02c", "-", "seed 2000"), ("seed_3000", "#d62728", "-", "seed 3000")]
RUNS_ALL_POLICY = [("seed_1000", "#1f77b4", "-", "seed 1000"), ("seed_2000", "#2ca02c", "-", "seed 2000"),
                   ("seed_3000", "#d62728", "-", "seed 3000")]
GRID_TRAFFIC_LABELS = {"scripted": "scripted traffic", "idm": "IDM traffic", "pdm": "PDM traffic", "selfplay": "self-play traffic"}
GRID_SELFPLAY_TRAFFIC_SEED = "seed_1000"  # with self-play traffic a non-policy ego has one run per traffic seed: draw this one
INVALID_COORD_M = -9000.0


def grid_runs(traffic):
    suffix = f"_traffic_{GRID_SELFPLAY_TRAFFIC_SEED}" if traffic == "selfplay" else ""
    note = " (traffic 1000)" if traffic == "selfplay" else ""
    return [(f"reference{suffix}", "#555555", "--", f"scripted ego{note}"), (f"idm{suffix}", "#e67e22", "-.", f"IDM ego{note}"),
            (f"pdm{suffix}", "#9b59b6", ":", f"PDM ego{note}")] + RUNS_ALL_POLICY
AGENT_I32_ACTIVE = 3


def ego_track(replay_path):
    _, chunks = read_replay_zlib(replay_path, ["agent_f32", "agent_i32", "metrics_f32"])
    f, i, m = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    live = (i[:, 0, 2] == 1) & (i[:, 0, 5] == 0) & (f[:, 0, 0] > INVALID_COORD_M)
    bad = np.nonzero((m[:, 0, 0] > 0) | (m[:, 0, 1] > 0))[0]
    return f[live, 0, 0], f[live, 0, 1], (f[bad[0], 0, 0], f[bad[0], 0, 1]) if len(bad) else None


def other_policy_crashes(replay_path):
    _, chunks = read_replay_zlib(replay_path, ["agent_f32", "agent_i32", "metrics_f32"])
    f, i, m = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    points = []
    for slot in np.nonzero((i[:, 1:, AGENT_I32_ACTIVE] == 1).any(axis=0))[0] + 1:
        bad = np.nonzero((m[:, slot, 0] > 0) | (m[:, slot, 1] > 0))[0]
        if len(bad):
            points.append((f[bad[0], slot, 0], f[bad[0], slot, 1]))
    return points


def main():
    suite, root, outname, out_dir = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else ""
    grid_traffic = mode.split(":", 1)[1] if mode.startswith("grid:") else None
    all_policy = mode == "all_policy" or (grid_traffic is not None and grid_traffic != "scripted")
    runs = grid_runs(grid_traffic) if grid_traffic else (RUNS_ALL_POLICY if all_policy else RUNS)
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec_path in sorted(suite.glob("*.json")):
        spec = json.loads(spec_path.read_text())
        name = spec["name"]
        data = read_bin(suite / f"{name}.bin")
        tracks, crashes = {}, {}
        for tag, *_ in runs:
            paths = glob.glob(f"{root}/{tag}/{outname}/maplet_{name}/run/replays_zlib/*.replay.zlib")
            if paths:
                tracks[tag] = ego_track(paths[0])
                crashes[tag] = other_policy_crashes(paths[0]) if all_policy else []
        if not tracks:
            continue
        allx = np.concatenate([t[0] for t in tracks.values()] + [[spec["goal_xy"][0]]])
        ally = np.concatenate([t[1] for t in tracks.values()] + [[spec["goal_xy"][1]]])
        margin = 15.0
        view = [allx.min() - margin, allx.max() + margin, ally.min() - margin, ally.max() + margin]
        aspect = (view[3] - view[2]) / max(view[1] - view[0], 1.0)
        fig, ax = plt.subplots(figsize=(10, float(np.clip(10 * aspect + 1.0, 3.4, 10.5))))
        for road in data["roads"]:
            t = road["type"]
            if 0 <= t <= 9:
                ax.plot(road["x"], road["y"], color="#c9d6e8", lw=0.6, zorder=1)
            elif 20 <= t <= 29:
                ax.plot(road["x"], road["y"], color="black", lw=1.1, zorder=2)
        for agent in data["agents"][1:]:
            cols = agent["cols"]
            valid = np.asarray(cols["valid"], bool)
            if valid.any() and np.ptp(np.asarray(cols["x"])[valid]) + np.ptp(np.asarray(cols["y"])[valid]) < 0.3:
                ax.plot(cols["x"][0], cols["y"][0], "s", color="#7f8c8d", ms=3, zorder=2)
        for tag, color, style, label in runs:
            if tag not in tracks:
                continue
            xs, ys, bad = tracks[tag]
            ax.plot(xs, ys, style, color=color, lw=1.8 if tag.startswith("seed") else 1.4, label=label, zorder=4, alpha=0.9)
            if bad is not None:
                ax.plot(*bad, "X", color=color, ms=12, mec="black", zorder=6)
            for cx, cy in crashes[tag]:
                if view[0] <= cx <= view[1] and view[2] <= cy <= view[3]:
                    ax.plot(cx, cy, "o", color=color, ms=6, mec="black", mew=0.6, zorder=5, alpha=0.85)
        ax.plot(*spec["goal_xy"], marker="*", color="gold", ms=17, mec="black", zorder=7)
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_aspect("equal")
        ax.legend(loc="best", fontsize=8, framealpha=0.85)
        if grid_traffic:
            title = f"ego paths in {GRID_TRAFFIC_LABELS[grid_traffic]}" + (" (dots = other cars' first crash/offroad)" if all_policy else "")
        else:
            title = "every car on the policy" if all_policy else "driven paths (X = collision/offroad, star = goal)"
        ax.set_title(f"{spec['title']}: {title}", fontsize=10)
        ax.grid(True, lw=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=100)
        plt.close(fig)
        print("ok", name)


if __name__ == "__main__":
    main()
