"""Gallery-style scenario figures (same look as the previews) with boxes at key moments for the ego and the scripted hazard.
Usage: gallery_figures.py <suite_dir> <out_dir> [names]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "data_utils/maplets")
sys.path.insert(0, "data_utils")
import build_maplets as bm  # noqa: E402
import maplet_lib as ml  # noqa: E402
from maplet_preview import draw  # noqa: E402
from scenario import Scenario  # noqa: E402

DT = ml.LOG_DT_S
CAPTURED = {}


def capture(self, out_dir, crop_bbox, extra=None):
    CAPTURED["sc"] = self
    return {"checks": {"ok": True}}


Scenario.write = capture

FIGURES = {
    "stale_detour_sparse_town05": {"mode": "route", "hazards": ()},
    "parallel_park_town01": {"mode": "park", "hazards": ()},
    "tight_unpark_town01": {"mode": "unpark", "hazards": (), "out_x": (31.0,), "view": (11.0, 38.0, 10.0, 22.5)},
    "reverse_unpark_town01": {"mode": "unpark", "hazards": (), "out_x": (31.0, 40.0), "view": (4.0, 46.0, 9.0, 24.0)},
    "ebrake_cutin_town06": {"mode": "brake", "hazards": ("cutter",)},
    "ebrake_lead_2s_town06": {"mode": "brake", "hazards": ("lead",)},
    "ebrake_lead_tight_town06": {"mode": "brake", "hazards": ("lead",)},
    "stale_highway_bottleneck_town04": {"mode": "corridor", "hazards": (), "cross_x": (60.0, 100.0, 140.0, 180.0, 220.0, 260.0, 290.0),
                                        "others_x": 140.0, "view": (40.0, 305.0, -60.0, -28.0)},
    "ped_dart_town01": {"mode": "ped", "hazards": ("pedestrian",)},
    "unprotected_left_town05": {"mode": "left", "hazards": (), "conflict_x": 2.0, "view": (-42.0, 32.0, -16.0, 40.0)},
}


def trim_top_whitespace(png_path, margin_px=8):
    """Equal-aspect strips leave blank rows above the title; crop them."""
    from PIL import Image
    image = Image.open(png_path).convert("RGB")
    pixels = np.asarray(image)
    inked_rows = np.nonzero((pixels < 250).any(axis=(1, 2)))[0]
    top = max(0, int(inked_rows[0]) - margin_px)
    image.crop((0, top, image.width, image.height)).save(png_path)


def series(frames):
    valid = np.asarray(frames["valid"], bool)
    x, y, h = (np.asarray(frames[k], float) for k in ("x", "y", "h"))
    v = np.asarray(frames["vx"], float) * np.cos(h) + np.asarray(frames["vy"], float) * np.sin(h)
    return valid, x, y, v


def stops(valid, v):
    """Frames where the car comes to rest after moving (ends of the manoeuvre's moves)."""
    moving = np.abs(v) > 0.05
    return [k for k in range(1, len(v)) if valid[k] and moving[k - 1] and not moving[k]]


def plan(name, cfg, sc):
    ego = series(sc.ego.frames)
    valid, x, y, v = ego
    t = np.arange(len(x)) * DT
    hazards = [(1 + sc.actors.index(a), series(a.frames)) for a in sc.actors if a.name in cfg["hazards"]]
    ys_crop = (min(y[valid]) - 12.0, max(y[valid]) + 12.0)
    if cfg["mode"] == "brake":
        hv, hx, hy, hs = hazards[0][1]
        accel = np.gradient(hs, DT)
        onset = float(t[np.argmax((accel < -4.0) & hv)])
        lateral = np.abs(hy - hy[np.argmax(hv)])
        times = [0.0, onset - 2.0, onset, onset + 1.0, onset + 2.0, onset + 3.0, onset + 6.0]
        if (lateral > 0.5).any():
            times += [float(t[np.argmax(lateral > 0.5)])]
        times = sorted({round(max(0.0, tt), 1) for tt in times})
        last = int(round(times[-1] / DT))
        x_hi = max(x[last], hx[last]) + 25.0
        return times, (x[0] - 20.0, x_hi, ys_crop[0] - 6.0, ys_crop[1] + 6.0), [hazards[0][0]], onset
    if cfg["mode"] == "ped":
        pv, px, py, _ = hazards[0][1]
        k_appear = int(np.argmax(pv))
        appear = float(t[k_appear])
        times = sorted({round(max(0.0, tt), 1) for tt in (appear - 2.0, appear, appear + 1.0, appear + 2.0, appear + 3.0, appear + 5.0)})
        k0 = int(round(times[0] / DT))
        return times, (x[k0] - 12.0, px[k_appear] + 30.0, 3.0, 32.0), [hazards[0][0]], None
    if cfg["mode"] == "left":
        moving = np.abs(v) > 0.05
        hold = [k for k in range(1, len(v)) if valid[k] and moving[k - 1] and not moving[k]][0]
        go = next(k for k in range(hold, len(v)) if moving[k])
        north = np.unwrap(np.asarray(sc.ego.frames["h"], float))
        turned = next(k for k in range(go, len(v)) if abs(north[k] - north[go]) > np.pi / 4)
        exit_k = next(k for k in range(turned, len(v)) if abs(north[k] - north[go]) > np.pi / 2 - 0.05)
        crossings = []
        for idx, a in enumerate(sc.actors, start=1):
            av, ax_, _, _ = series(a.frames)
            k = np.nonzero(av & (ax_ <= cfg["conflict_x"]))[0]
            if len(k) and k[0] > 0 and av[k[0] - 1]:
                crossings.append((int(k[0]), idx))
        before = [c for c in crossings if c[0] <= go][-2:]
        after = [c for c in crossings if c[0] > go][:1]
        times = sorted({round(k * DT, 1) for k in (max(0, hold - 40), hold, go, turned, exit_k, exit_k + 25)})
        return times, cfg["view"], [idx for _, idx in before + after], go * DT
    if cfg["mode"] == "corridor":
        crossings = [int(np.argmax(valid & (x >= cross_x))) for cross_x in cfg["cross_x"]]
        others_k = int(np.argmax(valid & (x >= cfg["others_x"])))
        return sorted({round(k * DT, 1) for k in crossings}), cfg["view"], [], others_k * DT
    if cfg["mode"] in ("park", "unpark"):
        ends = stops(valid, v)
        times = [round(k * DT, 1) for k in ends]
        if cfg["mode"] == "unpark":
            times = [0.0] + times
            for ox in cfg["out_x"]:
                times.append(round(float(t[np.argmax(valid & (x > ox))]), 1))
        times = sorted(set(times))
        ks = [int(round(tt / DT)) for tt in times]
        view = cfg.get("view") or (min(x[k] for k in ks) - 14.0, max(x[k] for k in ks) + 14.0, 3.0, 32.0)
        return times, view, [], None
    last = int(np.nonzero(valid)[0][-1])
    return [round(tt, 1) for tt in np.arange(0.0, last * DT, 10.0)] + [round(last * DT, 1)], None, [], None


def main():
    suite, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or list(FIGURES):
        cfg = FIGURES[name]
        bm.SCENARIOS[name]("/dev/null")
        sc = CAPTURED["sc"]
        times, view, highlight, others_at = plan(name, cfg, sc)
        others_at = None if others_at is None else min(times, key=lambda tt: abs(tt - others_at))
        spec = json.loads((suite / f"{name}.json").read_text())
        if cfg["mode"] == "left":
            title = spec["title"] + "  (blue = ego; labelled red = oncoming cars around its gap)"
        elif cfg["mode"] == "corridor":
            title = spec["title"] + f"\n(blue boxes = ego at the labelled times; faint red = other cars at {others_at:g} s)"
        elif cfg["hazards"]:
            title = spec["title"] + "  (blue = ego, red = " + ", ".join(cfg["hazards"]) + "; labels = time)"
        else:
            title = spec["title"] + "  (blue boxes = ego at the labelled times)"
        draw(suite / f"{name}.bin", out_dir / f"{name}.png", snapshot_s=times, title=title, view_override=view, highlight_agents=highlight,
             others_at_s=others_at, stagger_labels=cfg["mode"] in ("park", "unpark", "brake", "left", "corridor"))
        trim_top_whitespace(out_dir / f"{name}.png")
        print("ok", name, "snapshots", times, "view", None if view is None else [round(v, 1) for v in view], "highlight", highlight)


if __name__ == "__main__":
    main()
