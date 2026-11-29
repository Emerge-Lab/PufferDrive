"""Storyboard figures: map, scripted ego path and boxes at key times, the scripted hazard actor, and a speed timeline.
Usage: scenario_figures.py <out_dir> [maplet names]"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

sys.path.insert(0, "data_utils/maplets")
sys.path.insert(0, "data_utils")
import build_maplets as bm  # noqa: E402
import maplet_lib as ml  # noqa: E402
from scenario import Scenario  # noqa: E402

DT = ml.LOG_DT_S
CMAP = plt.get_cmap("viridis")
CAPTURED = {}


def capture(self, out_dir, crop_bbox, extra=None):
    CAPTURED["sc"] = self
    CAPTURED["crop"] = crop_bbox
    return {"checks": {"ok": True}}


Scenario.write = capture

FIGURES = {
    "stale_detour_sparse_town05": {"label": "Street closed past the junction (detour)", "hazards": [], "mode": "route"},
    "parallel_park_town01": {"label": "Parallel parking between two parked cars", "hazards": [], "mode": "park", "pad": 9.0},
    "tight_unpark_town01": {"label": "Getting out of a tight parking spot", "hazards": [], "mode": "park", "pad": 9.0, "until_x": 45.0},
    "ebrake_cutin_town06": {"label": "Cut-in and brake", "hazards": ["cutter"], "mode": "brake"},
    "ebrake_lead_2s_town06": {"label": "Lead car slams on the brakes (2 s gap)", "hazards": ["lead"], "mode": "brake"},
    "ped_dart_town01": {"label": "Pedestrian darts out between parked cars (proximity trigger)", "hazards": ["pedestrian"], "mode": "ped"},
}


def arrays(frames):
    valid = np.asarray(frames["valid"], bool)
    x, y, h = (np.asarray(frames[k], float) for k in ("x", "y", "h"))
    vx, vy = np.asarray(frames["vx"], float), np.asarray(frames["vy"], float)
    signed = vx * np.cos(h) + vy * np.sin(h)
    return valid, x, y, h, signed


def draw_box(ax, x, y, h, size, face, edge, alpha, hatch=None, lw=1.2, z=5):
    c = ml.box_corners(x, y, h, size[0], size[1])
    ax.add_patch(Polygon(c, closed=True, facecolor=face, edgecolor=edge, alpha=alpha, hatch=hatch, lw=lw, zorder=z))


def snapshot_times(cfg, ego, hazards, duration):
    t = np.arange(len(ego[1])) * DT
    valid, x, y, h, v = ego
    if cfg["mode"] == "brake":
        hz = hazards[0][1]
        hv = hz[4]
        accel = np.gradient(hv, DT)
        onset = float(t[np.argmax((accel < -2.0) & hz[0])])
        lateral = np.abs(hz[2] - hz[2][np.argmax(hz[0])])
        if (lateral > 0.5).any():
            cut = float(t[np.argmax(lateral > 0.5)])
            times = [0.0, cut, onset - 1.0, onset, onset + 1.0, onset + 2.0, onset + 4.0]
        else:
            times = [0.0, onset - 2.0, onset, onset + 1.0, onset + 2.0, onset + 3.0, onset + 6.0]
        return sorted({round(max(0.0, tt), 1) for tt in times if tt < duration}), onset
    if cfg["mode"] == "ped":
        hz = hazards[0][1]
        appear = float(t[np.argmax(hz[0])])
        times = [appear - 2.0, appear, appear + 1.0, appear + 2.0, appear + 3.0, appear + 5.0]
        return sorted({round(max(0.0, tt), 1) for tt in times}), appear
    if cfg["mode"] == "park":
        moving = np.abs(v) > 0.05
        idx = [int(np.argmax(valid))]
        for k in range(1, len(v)):
            if valid[k] and moving[k - 1] and not moving[k]:
                idx.append(k)
            if cfg.get("until_x") is not None and x[k] > cfg["until_x"]:
                break
        return sorted({round(i * DT, 1) for i in idx}), None
    last = int(np.nonzero(valid)[0][-1])
    return [round(tt, 1) for tt in np.arange(0.0, last * DT, 8.0)] + [round(last * DT, 1)], None


def view_box(cfg, ego, hazards, times, crop):
    valid, x, y, _, _ = ego
    idx = [int(round(tt / DT)) for tt in times]
    xs = [x[i] for i in idx if valid[i]]
    ys = [y[i] for i in idx if valid[i]]
    for _, hz in hazards:
        xs += [hz[1][i] for i in idx if hz[0][i]]
        ys += [hz[2][i] for i in idx if hz[0][i]]
    if cfg["mode"] == "route":
        xs += list(x[valid]); ys += list(y[valid])
    pad = cfg.get("pad", 15.0)
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    if cfg["mode"] in ("brake", "park", "ped") and (y1 - y0) < 26.0:
        mid = 0.5 * (y0 + y1); y0, y1 = mid - 13.0, mid + 13.0
    return x0, x1, y0, y1


def draw_map(ax, sc, box):
    x0, x1, y0, y1 = box
    base = len(sc.town.roads)
    for idx, road in enumerate(sc.roads):
        rx, ry = np.asarray(road["x"]), np.asarray(road["y"])
        if not ((rx > x0 - 30) & (rx < x1 + 30) & (ry > y0 - 30) & (ry < y1 + 30)).any():
            continue
        if 0 <= road["type"] <= 9:
            ax.plot(rx, ry, color="#b8c9e2", lw=0.7, zorder=1)
        elif 20 <= road["type"] <= 29:
            ax.plot(rx, ry, color="#d62728" if idx >= base else "black", lw=2.2 if idx >= base else 1.1, zorder=2)
        elif 10 <= road["type"] <= 19:
            ax.plot(rx, ry, color="#d9d9d9", lw=0.6, ls="--", zorder=1)


def figure(name, out_dir):
    cfg = FIGURES[name]
    bm.SCENARIOS[name]("/dev/null")
    sc, crop = CAPTURED["sc"], CAPTURED["crop"]
    ego = arrays(sc.ego.frames)
    hazards = [(a, arrays(a.frames), a.size_m) for a in sc.actors if a.name in cfg["hazards"]]
    hz_pairs = [(a.name, arr) for a, arr, _ in hazards]
    times, event = snapshot_times(cfg, ego, hz_pairs, sc.duration_s)
    box = view_box(cfg, ego, hz_pairs, times, crop)
    aspect = (box[3] - box[2]) / (box[1] - box[0])
    width = 15.0
    map_h = float(np.clip(width * aspect, 3.0, 9.0))
    fig = plt.figure(figsize=(width, map_h + 3.6), dpi=140)
    gs = fig.add_gridspec(2, 1, height_ratios=[map_h, 3.0], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    draw_map(ax, sc, box)
    t_all = np.arange(len(ego[1])) * DT
    tmax = max(times) if times else sc.duration_s
    for a in sc.actors:
        if a.name in cfg["hazards"]:
            continue
        av, ax_, ay, ah, _ = arrays(a.frames)
        k = int(round((event if event is not None else 0.0) / DT))
        if a.role in ("parked", "barrier", "script") and av[k]:
            draw_box(ax, ax_[k], ay[k], ah[k], a.size_m, "#8c8c8c" if a.role != "barrier" else "#e67e22", "#4d4d4d", 0.85, z=3)
        elif cfg["mode"] == "brake" and av[k]:
            draw_box(ax, ax_[k], ay[k], ah[k], a.size_m, "#d9d9d9", "#9a9a9a", 0.6, z=3)
    valid, x, y, h, v = ego
    show = valid & (t_all <= tmax + 0.05) if cfg["mode"] != "route" else valid
    pts = np.stack([x[show], y[show]], axis=1)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=CMAP, norm=plt.Normalize(0.0, tmax), lw=3.0, zorder=4)
    lc.set_array(t_all[show][:-1])
    ax.add_collection(lc)
    for tt in times:
        k = int(round(tt / DT))
        col = CMAP(tt / max(tmax, 1e-6))
        if valid[k]:
            draw_box(ax, x[k], y[k], h[k], sc.ego.size_m, col, "black", 0.55, lw=1.4, z=6)
            ax.annotate(f"{tt:g}s", (x[k], y[k]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color="black", zorder=9)
        for a, hz, size in hazards:
            if hz[0][k]:
                draw_box(ax, hz[1][k], hz[2][k], hz[3][k], size, col, "#b2182b", 0.55, hatch="///", lw=1.6, z=7)
                ax.annotate(f"{tt:g}s", (hz[1][k], hz[2][k]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color="#b2182b", zorder=9)
    for a, hz, size in hazards:
        hv = hz[0] & (t_all <= tmax + 0.05)
        ax.plot(hz[1][hv], hz[2][hv], ls="--", color="#b2182b", lw=1.6, zorder=4, label=f"scripted {a.name} (hatched)")
    gx, gy = sc.roads[sc.ego.route[-1]]["x"][-1], sc.roads[sc.ego.route[-1]]["y"][-1]
    if box[0] <= gx <= box[1] and box[2] <= gy <= box[3] and cfg["mode"] != "park":
        ax.plot(gx, gy, marker="*", color="gold", ms=18, mec="black", zorder=8, label="destination")
    ax.plot([], [], color=CMAP(0.6), lw=3, label="scripted ego path (colour = time)")
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_title(f"{cfg['label']}  ({name}, {sc.town_name})", fontsize=11)
    ax.grid(alpha=0.2)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0.0, tmax))
    fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01, label="time (s)")
    bx = fig.add_subplot(gs[1])
    tv = valid & (t_all <= (tmax + 3.0 if cfg["mode"] != "route" else t_all[-1]))
    bx.plot(t_all[tv], v[tv], color="#2166ac", lw=2.0, label="scripted ego speed" + (" (negative = reverse)" if cfg["mode"] == "park" else ""))
    for a, hz, size in hazards:
        hv = hz[0] & (t_all <= tmax + 3.0)
        bx.plot(t_all[hv], np.abs(hz[4][hv]), color="#b2182b", lw=2.0, ls="--", label=f"scripted {a.name} speed")
    if cfg["mode"] == "brake" and hazards:
        hz = hazards[0][1]
        both = valid & hz[0] & (t_all <= tmax + 3.0)
        gap = np.hypot(hz[1] - x, hz[2] - y) - 0.5 * (sc.ego.size_m[0] + hazards[0][2][0])
        cx = bx.twinx()
        cx.plot(t_all[both], gap[both], color="#4d4d4d", lw=1.4, ls=":", label="bumper gap (m)")
        cx.set_ylabel("bumper gap (m)")
        cx.legend(loc="upper right", fontsize=8)
    for tt in times:
        bx.axvline(tt, color=CMAP(tt / max(tmax, 1e-6)), lw=1.0, alpha=0.8)
    bx.axhline(0.0, color="black", lw=0.6)
    bx.set_xlabel("time (s)"); bx.set_ylabel("speed (m/s)")
    bx.legend(loc="upper left", fontsize=8); bx.grid(alpha=0.3)
    out = Path(out_dir) / f"{name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("ok", name, "snapshots", times)


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or list(FIGURES):
        figure(name, out_dir)


if __name__ == "__main__":
    main()
