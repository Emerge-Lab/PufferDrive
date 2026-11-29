"""Per-maplet outcomes from eval replays: python analyze_maplets.py <experiments_root> <output_dir_name> <suite_dir> <out_json>."""

import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

from opengigaflow.viz import read_replay_zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror_map_bin import read_bin  # noqa: E402

AGENT_I32_REMOVED, AGENT_I32_STOPPED, AGENT_I32_ACTIVE, AGENT_I32_VALID = 5, 4, 3, 2
METRIC_COLLISION, METRIC_OFFROAD, METRIC_RED_LIGHT, METRIC_AT_FAULT = 0, 1, 2, 12
STUCK_SPEED_MPS = 0.2
INVALID_COORD_M = -9000.0
PARK_MAX_HEADING_ERR_DEG = 10.0
PARK_MAX_LATERAL_M = 0.5


def judged_parking(judge, xs, ys, hs, speeds, live, first_infraction, dt):
    """Driving-test parking: the last live pose must be inside the space, on the parked line, straight and at rest, with no
    collision or offroad at any time. Returns (success, fields)."""
    heading_err_deg = np.abs(np.degrees(np.arctan2(np.sin(hs - judge["heading_rad"]), np.cos(hs - judge["heading_rad"]))))
    lateral_m = np.abs(ys - judge["y"])
    in_space = (xs >= judge["x_min"]) & (xs <= judge["x_max"])
    posed = in_space & (lateral_m <= judge["max_lateral_m"]) & (heading_err_deg <= judge["max_heading_deg"])
    parked = live & posed & (speeds <= judge["max_end_speed_mps"])
    last = int(np.nonzero(live)[0][-1]) if live.any() else 0
    success = bool(parked[last]) and first_infraction == len(xs)
    unparked = np.nonzero(~parked[: last + 1])[0]
    parked_at_s = float((int(unparked[-1]) + 1 if len(unparked) else 0) * dt) if success else None
    centre_x = 0.5 * (judge["x_min"] + judge["x_max"])
    fail = None
    if not in_space[last] or lateral_m[last] > 2.0 * judge["max_lateral_m"]:
        fail = (f"ended outside the space ({xs[last] - centre_x:+.1f} m along the street from its centre, "
                f"{lateral_m[last]:.1f} m off the parked line, {heading_err_deg[last]:.0f} deg)")
    elif lateral_m[last] > judge["max_lateral_m"]:
        fail = f"in the space but {lateral_m[last]:.2f} m out from the parked line ({heading_err_deg[last]:.0f} deg)"
    elif heading_err_deg[last] > judge["max_heading_deg"]:
        fail = f"in the space but crooked ({heading_err_deg[last]:.0f} deg)"
    elif speeds[last] > judge["max_end_speed_mps"]:
        fail = f"in the space but still moving ({speeds[last]:.1f} m/s)"
    return success, {"park_judged": True, "parked_at_s": parked_at_s, "park_fail": fail, "parked_straight": None,
                     "park_heading_err_deg": float(heading_err_deg[last]), "park_lateral_m": float(lateral_m[last]),
                     "park_offset_m": float(xs[last] - centre_x)}


def ego_outcome(replay_path, spec, dt):
    header, chunks = read_replay_zlib(replay_path, ["agent_f32", "agent_i32", "metrics_f32"])
    f32, i32, metrics = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    ego_f, ego_i, ego_m = f32[:, 0], i32[:, 0], metrics[:, 0]
    frames = len(ego_f)
    removed = np.nonzero(ego_i[:, AGENT_I32_REMOVED] == 1)[0]
    collided = np.nonzero(ego_m[:, METRIC_COLLISION] > 0)[0]
    offroad = np.nonzero(ego_m[:, METRIC_OFFROAD] > 0)[0]
    red_light = np.nonzero(ego_m[:, METRIC_RED_LIGHT] > 0)[0]
    at_fault = bool((ego_m[:, METRIC_AT_FAULT] > 0).any())
    live = (ego_i[:, AGENT_I32_VALID] == 1) & (ego_i[:, AGENT_I32_REMOVED] == 0) & (ego_f[:, 0] > INVALID_COORD_M)
    xs, ys, hs, speeds = ego_f[:, 0], ego_f[:, 1], ego_f[:, 3], ego_f[:, 6]
    last = int(np.nonzero(live)[0][-1]) if live.any() else 0
    step_dx, step_dy = np.diff(xs[: last + 1]), np.diff(ys[: last + 1])
    forward = step_dx * np.cos(hs[1 : last + 1]) + step_dy * np.sin(hs[1 : last + 1])
    reverse_m = float(-forward[forward < 0].sum())
    path_m = float(np.hypot(step_dx, step_dy).sum())
    accel = ego_f[: last + 1, 8]
    goal_x, goal_y = spec["goal_xy"]
    final_goal_dist = float(math.hypot(xs[last] - goal_x, ys[last] - goal_y))
    first_infraction = min([int(a[0]) for a in (collided, offroad) if len(a)] or [frames])
    success = len(removed) > 0 and int(removed[0]) <= first_infraction and final_goal_dist < 15.0
    zone = spec.get("speed_zone")
    zone_over_s, zone_max = None, None
    if zone:
        in_zone = (xs >= zone[0]) & (xs <= zone[1]) & (ys >= zone[2]) & (ys <= zone[3]) & live
        if in_zone.any():
            zone_max = float(np.max(speeds[in_zone]))
            zone_over_s = float(np.sum(speeds[in_zone] > zone[4] + 0.5) * dt)
    tail = speeds[max(0, last - int(20.0 / dt)) : last + 1]
    stuck = (not success) and len(tail) > 0 and float(np.max(tail)) < STUCK_SPEED_MPS
    parking = {}
    spot = spec.get("parking_spot")
    if spot:
        heading_err_deg = abs(math.degrees(math.atan2(math.sin(hs[last] - spot["heading_rad"]), math.cos(hs[last] - spot["heading_rad"]))))
        lateral_m = abs(-(xs[last] - spot["x"]) * math.sin(spot["heading_rad"]) + (ys[last] - spot["y"]) * math.cos(spot["heading_rad"]))
        parking = {"park_heading_err_deg": heading_err_deg, "park_lateral_m": float(lateral_m),
                   "parked_straight": bool(success and heading_err_deg <= PARK_MAX_HEADING_ERR_DEG and lateral_m <= PARK_MAX_LATERAL_M)}
    time_to_goal_s = float(removed[0] * dt) if success else None
    judge = spec.get("parking_judge")
    if judge:
        success, parking = judged_parking(judge, xs, ys, hs, speeds, live, first_infraction, dt)
        time_to_goal_s = parking["parked_at_s"]
        stuck = (not success) and len(tail) > 0 and float(np.max(tail)) < STUCK_SPEED_MPS
    return {**parking,
        "success": bool(success),
        "time_to_goal_s": time_to_goal_s,
        "collision": bool(len(collided)), "collision_t_s": float(collided[0] * dt) if len(collided) else None,
        "offroad": bool(len(offroad)), "offroad_t_s": float(offroad[0] * dt) if len(offroad) else None,
        "red_light": bool(len(red_light)), "at_fault_collision": at_fault,
        "reverse_m": reverse_m, "path_m": path_m, "max_speed_mps": float(np.max(speeds[: last + 1])),
        "max_brake_mps2": float(-np.min(accel)) if len(accel) else 0.0,
        "final_goal_dist_m": final_goal_dist, "stuck_at_end": bool(stuck),
        "frames": frames, "zone_over_limit_s": zone_over_s, "zone_max_speed_mps": zone_max,
    }


def scene_outcome(replay_path, dt, bin_path):
    """Outcomes of every policy-driven car in the scene (the ego included)."""
    _, chunks = read_replay_zlib(replay_path, ["agent_f32", "agent_i32", "metrics_f32"])
    f32, i32, metrics = chunks["agent_f32"], chunks["agent_i32"], chunks["metrics_f32"]
    agents = read_bin(bin_path)["agents"]
    policy_slots = np.nonzero((i32[:, :, AGENT_I32_ACTIVE] == 1).any(axis=0))[0]
    routed = [slot for slot, agent in enumerate(agents) if agent["route"] and not agent["mark_as_expert"]]
    counts = {"policy_cars": int(len(policy_slots)), "routed_cars": len(routed),
              "routed_not_policy": [slot for slot in routed if slot not in set(policy_slots.tolist())],
              "joined": 0, "never_joined": 0, "finished_route": 0, "collided": 0,
              "at_fault_collided": 0, "offroad": 0, "stuck_at_end": 0, "driving_at_end": 0}
    join_delays_s = []
    tail_frames = int(20.0 / dt)
    for slot in policy_slots:
        live = (i32[:, slot, AGENT_I32_VALID] == 1) & (i32[:, slot, AGENT_I32_REMOVED] == 0) & (f32[:, slot, 0] > INVALID_COORD_M)
        if not live.any():
            counts["never_joined"] += 1
            continue
        counts["joined"] += 1
        first_live, last_live = int(np.nonzero(live)[0][0]), int(np.nonzero(live)[0][-1])
        first_logged = int(np.nonzero(np.asarray(agents[slot]["cols"]["valid"]) == 1)[0][0])
        join_delays_s.append((first_live - first_logged) * dt)
        collided = bool((metrics[:, slot, METRIC_COLLISION] > 0).any())
        offroad = bool((metrics[:, slot, METRIC_OFFROAD] > 0).any())
        counts["collided"] += int(collided)
        counts["at_fault_collided"] += int(bool((metrics[:, slot, METRIC_AT_FAULT] > 0).any()))
        counts["offroad"] += int(offroad)
        if collided or offroad:
            continue
        if last_live < len(live) - 1 and i32[last_live + 1, slot, AGENT_I32_REMOVED] == 1:
            counts["finished_route"] += 1
        elif float(np.max(f32[max(first_live, last_live - tail_frames) : last_live + 1, slot, 6])) < STUCK_SPEED_MPS:
            counts["stuck_at_end"] += 1
        else:
            counts["driving_at_end"] += 1
    counts["max_join_delay_s"] = float(max(join_delays_s)) if join_delays_s else 0.0
    counts["delayed_joins"] = int(sum(1 for d in join_delays_s if d > 0.05))
    return counts


def main():
    root, outname, suite_dir, out_json = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    results = {}
    for run_dir in sorted(glob.glob(f"{root}/*/{outname}/maplet_*/run")):
        parts = Path(run_dir).parts
        tag, bench = parts[-4], parts[-2]
        name = bench[len("maplet_"):]
        spec_path = suite_dir / f"{name}.json"
        if not spec_path.exists():
            continue
        spec = json.loads(spec_path.read_text())
        zlibs = sorted(glob.glob(f"{run_dir}/replays_zlib/*.replay.zlib"))
        htmls = sorted(glob.glob(f"{run_dir}/rendered_replays/*.html"))
        htmls = [h for h in htmls if not h.endswith("index.html")]
        metrics_rows = list(csv.DictReader(open(f"{run_dir}/episode_metrics.csv"))) if Path(f"{run_dir}/episode_metrics.csv").exists() else []
        entry = {"html": htmls[0] if htmls else None}
        if zlibs:
            entry.update(ego_outcome(zlibs[0], spec, spec["dt"]))
            entry["scene"] = scene_outcome(zlibs[0], spec["dt"], suite_dir / f"{name}.bin")
        if metrics_rows:
            row = metrics_rows[0]
            entry["goals_reached"] = float(row["num_goals_reached"])
            entry.setdefault("at_fault_collision", float(row.get("at_fault_collision_rate", 0.0)) > 0)
            entry["comfort_score"] = float(row.get("comfort_score", 0.0))
        results.setdefault(name, {})[tag] = entry
    out_json.write_text(json.dumps(results, indent=1))
    for name, by_tag in results.items():
        cells = []
        for tag, entry in sorted(by_tag.items()):
            if "success" not in entry:
                cells.append(f"{tag}:?")
                continue
            flag = "OK" if entry["success"] else ("COLL" if entry["collision"] else ("OFF" if entry["offroad"] else ("STUCK" if entry["stuck_at_end"] else "DNF")))
            t = f"{entry['time_to_goal_s']:.0f}s" if entry["time_to_goal_s"] else ""
            cells.append(f"{tag}:{flag}{t} rev={entry['reverse_m']:.1f}")
        print(f"{name:42s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
