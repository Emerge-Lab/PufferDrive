"""Copy a maplet suite so every moving car is policy-driven: python make_allpolicy_suite.py <suite_dir> <out_dir>.

Each moving car up to MAX_POLICY_LENGTH_M gets a lane route from its scripted start to its scripted end and joins at its
scripted entry time (env.replay_late_spawn). Longer vehicles, parked or stalled cars, barrels and pedestrians stay scripted.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maplet_lib as ml  # noqa: E402
from mirror_map_bin import read_bin, write_bin  # noqa: E402

MAX_POLICY_LENGTH_M = 6.0  # REPLAY_MAX_CONTROLLED_LENGTH_M: longer vehicles are made static by the sim
LANE_MATCH_DIST_M = 2.5  # REPLAY_SPAWN_MAX_LANE_DISTANCE_M
NEIGHBOR_LANE_DIST_M = 5.0  # a mid-lane change ends one lane over: route to the reachable lane beside the end
TRACK_SAMPLE_STEP = 5
SPAWN_EDGE_MARGIN_M = 0.6  # REPLAY_SPAWN_EDGE_CLEARANCE_M is 0.5: closer cars are made static, so they join once clear
LANE_MATCH_HEADING_RAD = math.radians(40.0)
CONTRAFLOW_START_LANE_DIST_M = 8.0  # one lane plus a painted median over
STATIC_MOTION_M = 0.3
ALL_POLICY_ENV = {
    "control_mode": "control_vehicles",
    "replay_late_spawn": 1,
    "replay_sdc_skips_spawn_check": 1,
    "replay_expert_agents": 1,
    "init_mode": "create_all_valid",
    "max_agents_per_env": 128,
}


def lane_candidates(lanes, x, y, heading_rad, max_dist_m=LANE_MATCH_DIST_M):
    found = []
    for lane_id, lane in lanes.items():
        s_m, _, dist_m = lane.project(x, y)
        if dist_m > max_dist_m:
            continue
        if abs(ml.wrap_angle(lane.pose_at(s_m)[3] - heading_rad)) > LANE_MATCH_HEADING_RAD:
            continue
        found.append((dist_m, lane_id))
    return [lane_id for _, lane_id in sorted(found)]


def shortest_route(roads, lanes, starts, ends):
    best = None
    for start_lane in starts:
        for end_lane in ends:
            try:
                chain = ml.route_with_changes(roads, start_lane, end_lane)
            except ValueError:
                continue
            length_m = sum(lanes[lane_id].length_m for lane_id in chain)
            if best is None or length_m < best[0]:
                best = (length_m, chain)
    return None if best is None else best[1]


def track_route(roads, lanes, cols):
    valid_steps = np.nonzero(np.asarray(cols["valid"]) == 1)[0]
    first = valid_steps[0]
    starts = lane_candidates(lanes, cols["x"][first], cols["y"][first], cols["h"][first])
    on_any_lane = any(lanes[lane_id].project(cols["x"][first], cols["y"][first])[2] <= LANE_MATCH_DIST_M for lane_id in lanes)
    if not starts and on_any_lane:
        # driving against its lane (contraflow): navigation still knows only the lanes of its own direction
        starts = lane_candidates(lanes, cols["x"][first], cols["y"][first], cols["h"][first], max_dist_m=CONTRAFLOW_START_LANE_DIST_M)
    if not starts:
        return None, "starts off every lane", False
    last = valid_steps[-1]
    for step in valid_steps[::-1]:
        if lane_candidates(lanes, cols["x"][step], cols["y"][step], cols["h"][step]):
            last = step
            break
    end_pose = (cols["x"][last], cols["y"][last], cols["h"][last])
    route = shortest_route(roads, lanes, starts, lane_candidates(lanes, *end_pose))
    if route is not None:
        return route, None, False
    route = shortest_route(roads, lanes, starts, lane_candidates(lanes, *end_pose, max_dist_m=NEIGHBOR_LANE_DIST_M))
    if route is not None:
        return route, None, True
    # a scripted turn-around leaves a dead-end lane: like the ego's closure route, start on the lane after the turn
    ends = lane_candidates(lanes, *end_pose)
    for step in valid_steps[::TRACK_SAMPLE_STEP]:
        later = [lane for lane in lane_candidates(lanes, cols["x"][step], cols["y"][step], cols["h"][step]) if lane not in starts]
        route = shortest_route(roads, lanes, later, ends) if later else None
        if route is not None:
            return route, None, True
    return None, "no lane route from its start to its end", False


def hide_until_clear(cols, edges):
    """Hide the frames before the car's box first clears every road edge (crop end caps sit across entry lanes)."""
    valid = list(cols["valid"])
    for step in np.nonzero(np.asarray(valid) == 1)[0]:
        size_m = (cols["len"][step], cols["wid"][step], cols["hgt"][step])
        if ml.box_clearance_ok(*edges, cols["x"][step], cols["y"][step], cols["z"][step], cols["h"][step], size_m, SPAWN_EDGE_MARGIN_M):
            return int(step)
        valid[step] = 0
        cols["valid"] = valid
    return None


def scripted_reason(agent):
    cols = agent["cols"]
    valid = np.asarray(cols["valid"]) == 1
    if not valid.any():
        return "never present"
    if agent["type"] != ml.VEHICLE_TYPE:
        return "pedestrian"
    xs, ys = np.asarray(cols["x"])[valid], np.asarray(cols["y"])[valid]
    if np.ptp(xs) + np.ptp(ys) < STATIC_MOTION_M:
        return "static (parked, stalled or barrier)"
    if float(np.asarray(cols["len"])[valid][0]) > MAX_POLICY_LENGTH_M:
        return "longer than 6 m (truck or bus)"
    return None


def convert(bin_path, spec, out_dir):
    data = read_bin(bin_path)
    roads = data["roads"]
    lanes = {r["id"]: ml.Lane(r) for r in roads if r["type"] in ml.DRIVABLE_LANE_TYPES}
    edges = ml.edge_segments(roads)
    policy_count = 0
    hidden_frames = 0
    neighbor_end_count = 0
    scripted = {}
    for agent in data["agents"][1:]:
        reason = scripted_reason(agent)
        route, neighbor_end = None, False
        original_valid = list(agent["cols"]["valid"])
        if reason is None and hide_until_clear(agent["cols"], edges) is None:
            reason = "never clear of the road edges"
        if reason is None:
            route, reason, neighbor_end = track_route(roads, lanes, agent["cols"])
        if route is None:
            agent["cols"]["valid"] = original_valid
            agent["mark_as_expert"] = 1
            scripted[reason] = scripted.get(reason, 0) + 1
            continue
        hidden_frames += sum(original_valid) - sum(agent["cols"]["valid"])
        neighbor_end_count += int(neighbor_end)
        agent["route"] = list(route)
        agent["route_gt_len"] = len(route)
        agent["mark_as_expert"] = 0
        policy_count += 1
    write_bin(data, out_dir / bin_path.name)
    check = read_bin(out_dir / bin_path.name)
    assert [list(a["route"]) for a in check["agents"]] == [list(a["route"]) for a in data["agents"]], bin_path
    spec = dict(spec)
    spec["variant"] = "all_policy"
    spec["policy_cars"] = 1 + policy_count
    spec["scripted_agents"] = scripted
    spec["routes_not_from_start_to_end"] = neighbor_end_count
    spec["entry_frames_hidden_for_edge_clearance"] = hidden_frames
    spec["env_overrides"] = {**spec.get("env_overrides", {}), **ALL_POLICY_ENV}
    (out_dir / f"{spec['name']}.json").write_text(json.dumps(spec, indent=1))
    return policy_count, scripted, neighbor_end_count, hidden_frames


def main():
    suite_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec_path in sorted(suite_dir.glob("*.json")):
        spec = json.loads(spec_path.read_text())
        policy_count, scripted, neighbor_end_count, hidden_frames = convert(suite_dir / f"{spec['name']}.bin", spec, out_dir)
        print(f"{spec['name']:34s} policy cars {1 + policy_count:3d}  adjusted routes {neighbor_end_count}  "
              f"entry frames hidden {hidden_frames:4d}  scripted {scripted}")


if __name__ == "__main__":
    main()
