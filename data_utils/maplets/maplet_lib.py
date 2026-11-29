"""Maplets: small scenario maps cut from the CARLA towns, with one policy car (agent 0) and scripted actors."""

import heapq
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror_map_bin import read_bin, write_bin  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CARLA_DIR = REPO_ROOT / "opengigaflow" / "resources" / "carla"

LOG_DT_S = 0.1
VEHICLE_TYPE, PEDESTRIAN_TYPE = 1, 2
DRIVABLE_LANE_TYPES = (1, 2)
ROAD_EDGE_BOUNDARY_TYPE = 21
TRAFFIC_LIGHT_TYPE = 1
LIGHT_RED, LIGHT_YELLOW, LIGHT_GREEN, LIGHT_OFF = 1, 2, 3, 4

CAR_SIZE_M = (4.6, 2.0, 1.5)
VAN_SIZE_M = (5.4, 2.1, 2.2)
BUS_SIZE_M = (11.0, 2.6, 3.2)
PEDESTRIAN_SIZE_M = (0.6, 0.6, 1.8)
BARREL_SIZE_M = (0.8, 0.8, 1.0)

WHEELBASE_RATIO = 0.6
MAX_STEER_RAD = 0.55
MAX_ACCEL_MPS2 = 2.5
MAX_BRAKE_MPS2 = 5.0
MAX_REVERSE_MPS = 2.0
REFERENCE_LAT_ACCEL_MPS2 = 2.5
REFERENCE_ACCEL_MPS2 = 1.8
REFERENCE_BRAKE_MPS2 = 3.0
PATH_SPACING_M = 0.2
HEADING_SMOOTH_POINTS = 3
CAP_HALF_WIDTH_M = 2.2
Z_BUFFER_M = 4.0
EDGE_SEARCH_RADIUS_M = 9.0


def min_turn_radius_m(length_m=CAR_SIZE_M[0]):
    return WHEELBASE_RATIO * length_m / math.tan(MAX_STEER_RAD)


class Lane:
    """Centerline of one lane: points, z, cumulative arc length, per-point width."""

    def __init__(self, road):
        self.id = road["id"]
        self.points = np.stack([np.asarray(road["x"], float), np.asarray(road["y"], float)], axis=1)
        self.z = np.asarray(road["z"], float)
        self.cum = np.asarray(road["cum_lengths"], float)
        self.length_m = float(road["length"])
        self.widths = np.asarray(road.get("widths", [3.5] * len(road["x"])), float)
        self.exits = tuple(road["exit_lanes"])
        self.entries = tuple(road["entry_lanes"])

    def pose_at(self, s_m):
        s_m = float(np.clip(s_m, 0.0, self.cum[-1]))
        idx = int(np.clip(np.searchsorted(self.cum, s_m, side="right") - 1, 0, len(self.points) - 2))
        seg = self.points[idx + 1] - self.points[idx]
        seg_len = max(float(np.linalg.norm(seg)), 1e-9)
        t = min(max((s_m - self.cum[idx]) / seg_len, 0.0), 1.0)
        xy = self.points[idx] + t * seg
        z = self.z[idx] + t * (self.z[idx + 1] - self.z[idx])
        return float(xy[0]), float(xy[1]), float(z), math.atan2(seg[1], seg[0])

    def project(self, x, y):
        """Arc length, signed lateral offset (left +) and distance of the closest centerline point."""
        a, b = self.points[:-1], self.points[1:]
        seg = b - a
        seg_len_sq = np.maximum((seg * seg).sum(axis=1), 1e-12)
        t = np.clip(((np.array([x, y]) - a) * seg).sum(axis=1) / seg_len_sq, 0.0, 1.0)
        foot = a + t[:, None] * seg
        dist = np.linalg.norm(foot - np.array([x, y]), axis=1)
        idx = int(np.argmin(dist))
        s_m = self.cum[idx] + t[idx] * math.sqrt(seg_len_sq[idx])
        normal = np.array([-seg[idx][1], seg[idx][0]]) / math.sqrt(seg_len_sq[idx])
        return float(s_m), float((np.array([x, y]) - foot[idx]) @ normal), float(dist[idx])

    def width_at(self, s_m):
        return float(np.interp(s_m, self.cum, self.widths))


class Town:
    def __init__(self, town_name):
        self.name = town_name
        self.data = read_bin(CARLA_DIR / f"opendrive__{town_name}.bin")
        self.roads = self.data["roads"]
        self.lanes = {r["id"]: Lane(r) for r in self.roads if 0 <= r["type"] <= 9}

    def find_lane(self, x, y, heading_deg, max_dist_m=3.0, max_heading_err_deg=40.0):
        """Nearest drivable lane at (x, y) running along heading_deg."""
        best, best_dist = None, max_dist_m
        heading = math.radians(heading_deg)
        for lane_id, lane in self.lanes.items():
            if self.roads[lane_id]["type"] not in DRIVABLE_LANE_TYPES:
                continue
            s_m, _, dist = lane.project(x, y)
            if dist >= best_dist:
                continue
            lane_heading = lane.pose_at(s_m)[3]
            if abs(wrap_angle(lane_heading - heading)) > math.radians(max_heading_err_deg):
                continue
            best, best_dist = lane_id, dist
        if best is None:
            raise ValueError(f"{self.name}: no lane near ({x:.1f}, {y:.1f}) heading {heading_deg}")
        return best

    def route(self, start_lane, goal_lane, banned=()):
        """Shortest lane chain from start_lane to goal_lane along exit links (weight = lane length)."""
        dist = {start_lane: 0.0}
        prev = {}
        queue = [(0.0, start_lane)]
        while queue:
            d, lane_id = heapq.heappop(queue)
            if lane_id == goal_lane:
                break
            if d > dist[lane_id]:
                continue
            for nxt in self.lanes[lane_id].exits:
                if nxt in banned:
                    continue
                cand = d + self.lanes[lane_id].length_m
                if cand < dist.get(nxt, math.inf):
                    dist[nxt] = cand
                    prev[nxt] = lane_id
                    heapq.heappush(queue, (cand, nxt))
        if goal_lane not in dist:
            raise ValueError(f"{self.name}: lane {goal_lane} unreachable from {start_lane}")
        chain = [goal_lane]
        while chain[-1] != start_lane:
            chain.append(prev[chain[-1]])
        return chain[::-1]


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------- paths


def lane_points(lane, s_from_m, s_to_m):
    count = max(2, int(abs(s_to_m - s_from_m) / PATH_SPACING_M) + 1)
    return np.array([lane.pose_at(s)[:3] for s in np.linspace(s_from_m, s_to_m, count)])


def chain_points(town, chain, s_start_m, s_end_m=None, lateral_offset_m=0.0):
    """Points along consecutive lanes: chain[0] from s_start_m, middle lanes whole, chain[-1] to s_end_m."""
    pieces = []
    for idx, lane_id in enumerate(chain):
        lane = town.lanes[lane_id]
        start = s_start_m if idx == 0 else 0.0
        end = lane.length_m if (idx < len(chain) - 1 or s_end_m is None) else s_end_m
        pts = lane_points(lane, start, end)
        if lateral_offset_m != 0.0:
            pts = offset_points(pts, lateral_offset_m)
        pieces.append(pts if idx == 0 else pts[1:])
    return dedupe(np.concatenate(pieces))


def offset_points(points, lateral_m):
    """Shift a polyline sideways (left +)."""
    _, heading, _ = path_geometry(points)
    out = points.copy()
    out[:, 0] -= lateral_m * np.sin(heading)
    out[:, 1] += lateral_m * np.cos(heading)
    return out


def blend(path_a, path_b, start_m, length_m):
    """Path that follows path_a, then moves onto path_b over length_m starting at arc length start_m of path_a."""
    s_a, _, _ = path_geometry(path_a)
    out = []
    for idx, point in enumerate(path_a):
        u = (s_a[idx] - start_m) / max(length_m, 1e-6)
        weight = float(smoothstep(u))
        if weight <= 0.0:
            out.append(point)
            continue
        nearest = np.argmin(np.linalg.norm(path_b[:, :2] - point[:2], axis=1))
        out.append((1.0 - weight) * point + weight * path_b[nearest])
        if weight >= 1.0:
            out.extend(path_b[nearest + 1 :])
            break
    return dedupe(np.array(out))


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def arc(start_xyz, heading_rad, radius_m, sweep_rad, left):
    """Circular arc from a pose; returns points (x, y, z) with the start pose's z."""
    sign = 1.0 if left else -1.0
    center = np.array(start_xyz[:2]) + sign * radius_m * np.array([-math.sin(heading_rad), math.cos(heading_rad)])
    count = max(6, int(abs(sweep_rad) * radius_m / PATH_SPACING_M))
    start_angle = math.atan2(start_xyz[1] - center[1], start_xyz[0] - center[0])
    angles = start_angle + sign * np.linspace(0.0, abs(sweep_rad), count)
    xy = center + radius_m * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return np.concatenate([xy, np.full((count, 1), start_xyz[2])], axis=1)


def straight(start_xyz, heading_rad, length_m):
    count = max(2, int(abs(length_m) / PATH_SPACING_M) + 1)
    s = np.linspace(0.0, length_m, count)
    return np.stack(
        [start_xyz[0] + s * math.cos(heading_rad), start_xyz[1] + s * math.sin(heading_rad), np.full(count, start_xyz[2])],
        axis=1,
    )


def join(*pieces, min_step_m=0.05):
    """Concatenate path pieces, dropping points of each next piece that do not lie ahead of the joint."""
    out = np.asarray(pieces[0], float)
    for piece in pieces[1:]:
        piece = np.asarray(piece, float)
        tangent = out[-1, :2] - out[-2, :2]
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-9)
        ahead = ((piece[:, :2] - out[-1, :2]) @ tangent) > min_step_m
        first = int(np.argmax(ahead)) if ahead.any() else len(piece)
        out = np.concatenate([out, piece[first:]])
    return dedupe(out)


def dedupe(points):
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1) > 1e-6])
    return points[keep]


def path_geometry(points):
    """Arc length, tangent heading and |curvature| (1/m) along a polyline of (x, y, z)."""
    seg = np.diff(points[:, :2], axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    heading = np.unwrap(np.concatenate([heading, heading[-1:]]))
    if len(heading) > 2 * HEADING_SMOOTH_POINTS + 1:
        kernel = np.ones(2 * HEADING_SMOOTH_POINTS + 1) / (2 * HEADING_SMOOTH_POINTS + 1)
        padded = np.concatenate([np.full(HEADING_SMOOTH_POINTS, heading[0]), heading, np.full(HEADING_SMOOTH_POINTS, heading[-1])])
        heading = np.convolve(padded, kernel, mode="valid")
    dheading = np.diff(heading)
    ds = np.maximum(seg_len, 1e-6)
    curvature = np.abs(np.concatenate([dheading / ds, [0.0]]))
    window = 7
    if len(curvature) > window:
        curvature = np.convolve(curvature, np.ones(window) / window, mode="same")
    return s, heading, curvature


# ---------------------------------------------------------------- timing


class Leg:
    """One stretch of motion along points in a gear (+1 forward, -1 reverse), or a standstill of wait_s."""

    def __init__(self, points=None, gear=1, cruise_mps=8.0, end_mps=None, wait_s=0.0,
                 accel_mps2=REFERENCE_ACCEL_MPS2, brake_mps2=REFERENCE_BRAKE_MPS2,
                 lat_accel_mps2=REFERENCE_LAT_ACCEL_MPS2, schedule=None):
        self.points = None if points is None else dedupe(np.asarray(points, float))
        self.gear = gear
        self.cruise_mps = cruise_mps
        self.end_mps = end_mps
        self.wait_s = wait_s
        self.accel_mps2 = accel_mps2
        self.brake_mps2 = brake_mps2
        self.lat_accel_mps2 = lat_accel_mps2
        self.schedule = schedule  # list of (duration_s, accel_mps2): explicit speed plan from the entry speed


def speed_profile(s, curvature, start_mps, cruise_mps, end_mps, accel, brake, lat_accel):
    limit = np.minimum(cruise_mps, np.sqrt(lat_accel / np.maximum(curvature, 1e-6)))
    speed = limit.copy()
    speed[0] = min(start_mps, limit[0])
    for idx in range(1, len(s)):
        speed[idx] = min(speed[idx], math.sqrt(speed[idx - 1] ** 2 + 2.0 * accel * (s[idx] - s[idx - 1])))
    speed[-1] = min(speed[-1], end_mps)
    for idx in range(len(s) - 2, -1, -1):
        speed[idx] = min(speed[idx], math.sqrt(speed[idx + 1] ** 2 + 2.0 * brake * (s[idx + 1] - s[idx])))
    return speed


def schedule_profile(s_total, start_mps, schedule, step_s=0.01, max_mps=math.inf):
    """Times and arc lengths of an explicit (duration, accel) plan, speed kept in [0, max_mps], cut at the path end."""
    times, arcs, speeds = [0.0], [0.0], [start_mps]
    t, s, v = 0.0, 0.0, start_mps
    for duration_s, accel in schedule:
        steps = max(1, int(round(duration_s / step_s)))
        for _ in range(steps):
            v_next = min(max_mps, max(0.0, v + accel * step_s))
            s = min(s_total, s + 0.5 * (v + v_next) * step_s)
            v = v_next if s < s_total else 0.0
            t += step_s
            times.append(t)
            arcs.append(s)
            speeds.append(v)
            if s >= s_total:
                return np.array(times), np.array(arcs), np.array(speeds)
    return np.array(times), np.array(arcs), np.array(speeds)


def timeline(legs, start_mps=0.0):
    """Concatenate legs into dense (t, x, y, z, heading, signed_speed) samples."""
    samples = []
    t0 = 0.0
    entry_mps = start_mps
    last_pose = None
    for leg_idx, leg in enumerate(legs):
        if leg.points is None:
            if last_pose is None:
                raise ValueError("a wait leg needs a preceding motion leg")
            for t in np.arange(0.0, leg.wait_s, 0.01):
                samples.append((t0 + t, *last_pose[:4], 0.0))
            t0 += leg.wait_s
            entry_mps = 0.0
            continue
        s, tangent, curvature = path_geometry(leg.points)
        next_leg = legs[leg_idx + 1] if leg_idx + 1 < len(legs) else None
        gear_change = next_leg is None or next_leg.points is None or next_leg.gear != leg.gear
        if leg.schedule is not None:
            times, arcs, speeds = schedule_profile(s[-1], entry_mps, leg.schedule, max_mps=max(leg.cruise_mps, entry_mps))
        else:
            end_mps = 0.0 if (gear_change and leg.end_mps is None) else (leg.end_mps if leg.end_mps is not None else leg.cruise_mps)
            speed = speed_profile(s, curvature, entry_mps, leg.cruise_mps, end_mps, leg.accel_mps2, leg.brake_mps2, leg.lat_accel_mps2)
            mean = np.maximum(0.5 * (speed[1:] + speed[:-1]), 1e-3)
            times = np.concatenate([[0.0], np.cumsum(np.diff(s) / mean)])
            arcs, speeds = s, speed
        heading_offset = 0.0 if leg.gear > 0 else math.pi
        for t, arc_m, v in zip(times, arcs, speeds):
            x = float(np.interp(arc_m, s, leg.points[:, 0]))
            y = float(np.interp(arc_m, s, leg.points[:, 1]))
            z = float(np.interp(arc_m, s, leg.points[:, 2]))
            heading = float(np.interp(arc_m, s, tangent)) + heading_offset
            samples.append((t0 + t, x, y, z, heading, leg.gear * v))
        t0 += float(times[-1])
        entry_mps = float(speeds[-1])
        last_pose = samples[-1][1:5]
    return np.array(samples)


def frames(samples, frame_count, start_s=0.0, hold_end=True, appear=False):
    """Log frames every LOG_DT_S from a dense timeline; before start_s the actor waits at its first pose (or is absent)."""
    t = samples[:, 0]
    frame_t = np.arange(frame_count) * LOG_DT_S - start_s
    clipped = np.clip(frame_t, 0.0, t[-1])
    heading = np.interp(clipped, t, np.unwrap(samples[:, 4]))
    speed = np.interp(clipped, t, samples[:, 5])
    speed[(frame_t < 0.0) | (frame_t > t[-1])] = 0.0
    out = {
        "x": np.interp(clipped, t, samples[:, 1]),
        "y": np.interp(clipped, t, samples[:, 2]),
        "z": np.interp(clipped, t, samples[:, 3]),
        "h": heading,
        "vx": speed * np.cos(heading),
        "vy": speed * np.sin(heading),
    }
    valid = np.ones(frame_count, dtype=bool)
    if not hold_end:
        valid &= frame_t <= t[-1]
    if appear:
        valid &= frame_t >= 0.0
    out["valid"] = valid.astype(int)
    return out


def static_frames(x, y, z, heading_rad, frame_count):
    return {"x": np.full(frame_count, x), "y": np.full(frame_count, y), "z": np.full(frame_count, z),
            "h": np.full(frame_count, heading_rad), "vx": np.zeros(frame_count), "vy": np.zeros(frame_count),
            "valid": np.ones(frame_count, dtype=int)}


class Actor:
    def __init__(self, name, frames_dict, size_m=CAR_SIZE_M, agent_type=VEHICLE_TYPE, route=(), role="traffic"):
        self.name = name
        self.frames = frames_dict
        self.size_m = size_m
        self.agent_type = agent_type
        self.route = tuple(route)
        self.role = role

    def record(self, agent_id, frame_count, mark_as_expert):
        cols = {key: tuple(float(v) for v in self.frames[key]) for key in ("x", "y", "z", "h", "vx", "vy")}
        cols["len"] = (float(self.size_m[0]),) * frame_count
        cols["wid"] = (float(self.size_m[1]),) * frame_count
        cols["hgt"] = (float(self.size_m[2]),) * frame_count
        cols["valid"] = tuple(int(v) for v in self.frames["valid"])
        last_valid = int(np.nonzero(self.frames["valid"])[0][-1])
        goal = (self.frames["x"][last_valid], self.frames["y"][last_valid], self.frames["z"][last_valid])
        return {"id": agent_id, "type": self.agent_type, "T": frame_count, "cols": cols, "route": self.route,
                "route_gt_len": len(self.route), "goal": tuple(float(v) for v in goal), "mark_as_expert": mark_as_expert}


def barrels_across(center_xy, z, heading_rad, half_width_m, spacing_m=1.3):
    """Barrel positions on a line across a road (perpendicular to heading_rad) through center_xy."""
    nx, ny = -math.sin(heading_rad), math.cos(heading_rad)
    count = int(2 * half_width_m / spacing_m) + 1
    offsets = np.linspace(-half_width_m, half_width_m, count)
    return [(center_xy[0] + o * nx, center_xy[1] + o * ny, z) for o in offsets]


# ---------------------------------------------------------------- map editing


def copy_road(road):
    return {key: (list(value) if isinstance(value, (list, tuple)) else value) for key, value in road.items()}


def split_lane(roads, lane_id, s_split_m):
    """Split a lane at arc length s_split_m into lane_id (head) and a new lane (tail); returns the tail id."""
    road = roads[lane_id]
    cum = np.asarray(road["cum_lengths"], float)
    if not 0.5 < s_split_m < cum[-1] - 0.5:
        raise ValueError(f"split of lane {lane_id} at {s_split_m:.1f} m outside its {cum[-1]:.1f} m")
    lane = Lane(road)
    x, y, z, _ = lane.pose_at(s_split_m)
    idx = int(np.searchsorted(cum, s_split_m))
    keys = ("x", "y", "z", "widths")
    head = {k: list(road[k][:idx]) for k in keys}
    tail = {k: list(road[k][idx:]) for k in keys}
    width = float(np.interp(s_split_m, cum, road["widths"]))
    for key, value in (("x", x), ("y", y), ("z", z), ("widths", width)):
        head[key].append(value)
        tail[key].insert(0, value)
    tail_id = len(roads)
    tail_road = finish_lane({**copy_road(road), **tail, "id": tail_id, "entry_lanes": [lane_id], "exit_lanes": list(road["exit_lanes"])})
    head_road = finish_lane({**copy_road(road), **head, "exit_lanes": [tail_id]})
    roads[lane_id] = head_road
    roads.append(tail_road)
    for other in roads:
        if 0 <= other["type"] <= 9 and other["id"] != lane_id:
            other["entry_lanes"] = [tail_id if e == lane_id else e for e in other["entry_lanes"]]
    tail_road["entry_lanes"] = [lane_id]
    return tail_id


def finish_lane(road):
    xs, ys = np.asarray(road["x"], float), np.asarray(road["y"], float)
    seg = np.stack([np.diff(xs), np.diff(ys)], axis=1)
    seg_len = np.linalg.norm(seg, axis=1)
    road["cum_lengths"] = [0.0] + [float(v) for v in np.cumsum(seg_len)]
    road["length"] = float(road["cum_lengths"][-1])
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    road["headings"] = [float(v) for v in np.concatenate([heading, heading[-1:]])]
    road["S"] = len(road["x"])
    return road


def disconnect(roads, from_lane, to_lane):
    """Remove the link from_lane -> to_lane (both directions of bookkeeping)."""
    roads[from_lane]["exit_lanes"] = [e for e in roads[from_lane]["exit_lanes"] if e != to_lane]
    roads[to_lane]["entry_lanes"] = [e for e in roads[to_lane]["entry_lanes"] if e != from_lane]


def edge_polyline(points_xyz):
    pts = np.asarray(points_xyz, float)
    seg = np.diff(pts[:, :2], axis=0)
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    return {"id": -1, "type": ROAD_EDGE_BOUNDARY_TYPE, "S": len(pts), "x": list(pts[:, 0]), "y": list(pts[:, 1]),
            "z": list(pts[:, 2]), "headings": list(np.concatenate([heading, heading[-1:]]))}


def barrier_across(town_or_roads_lane, s_m, half_width_m, z=None):
    """Road edge across a lane cross-section at arc length s_m (spanning +-half_width_m from its centerline)."""
    lane = town_or_roads_lane
    x, y, lz, heading = lane.pose_at(s_m)
    nx, ny = -math.sin(heading), math.cos(heading)
    zz = lz if z is None else z
    return edge_polyline([(x - half_width_m * nx, y - half_width_m * ny, zz), (x + half_width_m * nx, y + half_width_m * ny, zz)])


def end_cap(lane_road, at_end):
    idx, prev = (-1, -2) if at_end else (0, 1)
    x, y, z = lane_road["x"][idx], lane_road["y"][idx], lane_road["z"][idx]
    heading = math.atan2(lane_road["y"][idx] - lane_road["y"][prev], lane_road["x"][idx] - lane_road["x"][prev])
    nx, ny = -math.sin(heading) * CAP_HALF_WIDTH_M, math.cos(heading) * CAP_HALF_WIDTH_M
    return edge_polyline([(x + nx, y + ny, z), (x - nx, y - ny, z)])


def crop(roads, traffic, bbox, keep_traffic=True):
    """Roads with any point inside bbox (xmin, xmax, ymin, ymax), renumbered, cut links capped; traffic remapped."""
    xmin, xmax, ymin, ymax = bbox
    kept = []
    for road in roads:
        xs, ys = np.asarray(road["x"]), np.asarray(road["y"])
        if ((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)).any():
            kept.append(road)
    old_to_new = {road["id"]: idx for idx, road in enumerate(kept)}
    new_roads, caps = [], []
    for road in kept:
        new_road = copy_road(road)
        new_road["id"] = old_to_new[road["id"]]
        if 0 <= road["type"] <= 9:
            new_road["entry_lanes"] = [old_to_new[e] for e in road["entry_lanes"] if e in old_to_new]
            new_road["exit_lanes"] = [old_to_new[e] for e in road["exit_lanes"] if e in old_to_new]
            if road["type"] in DRIVABLE_LANE_TYPES and road["exit_lanes"] and not new_road["exit_lanes"]:
                caps.append(end_cap(road, at_end=True))
            if road["type"] in DRIVABLE_LANE_TYPES and road["entry_lanes"] and not new_road["entry_lanes"]:
                caps.append(end_cap(road, at_end=False))
        new_roads.append(new_road)
    for cap in caps:
        cap["id"] = len(new_roads)
        new_roads.append(cap)
    new_traffic = []
    if keep_traffic:
        for tc in traffic:
            lanes = [old_to_new[l] for l in tc["controlled_lanes"] if l in old_to_new]
            if not lanes or tc["type"] != TRAFFIC_LIGHT_TYPE:
                continue
            new_tc = dict(tc)
            new_tc["controlled_lanes"] = lanes
            new_tc["id"] = len(new_traffic)
            new_traffic.append(new_tc)
    return new_roads, new_traffic, old_to_new


def append_road(roads, road):
    road = dict(road)
    road["id"] = len(roads)
    roads.append(road)
    return road["id"]


def lane_graph(roads):
    """Start-to-start shortest lane-route distances (edge weight = source lane length), inf if unreachable."""
    lane_ids = [r["id"] for r in roads if 0 <= r["type"] <= 9]
    index = {lane_id: idx for idx, lane_id in enumerate(lane_ids)}
    n = len(lane_ids)
    distances = np.full((n, n), np.inf, dtype=np.float64)
    for source in range(n):
        distances[source, source] = 0.0
        queue = [(0.0, source)]
        while queue:
            dist, node = heapq.heappop(queue)
            if dist > distances[source, node]:
                continue
            road = roads[lane_ids[node]]
            for exit_lane in road["exit_lanes"]:
                nxt = index[exit_lane]
                candidate = dist + road["length"]
                if candidate < distances[source, nxt]:
                    distances[source, nxt] = candidate
                    heapq.heappush(queue, (candidate, nxt))
    return {"n": n, "lane_ids": tuple(lane_ids), "distances": tuple(float(v) for v in distances.astype(np.float32).ravel())}


def route_with_changes(roads, start_lane, goal_lane, banned=(), change_penalty_m=25.0, sibling_gap_m=4.5):
    """Shortest chain where a lane may also hand over to a parallel sibling of its exit (a lane change at the joint)."""
    lanes = {r["id"]: Lane(r) for r in roads if r["type"] in DRIVABLE_LANE_TYPES}
    starts = {lid: (lane.points[0], lane.pose_at(0.0)[3]) for lid, lane in lanes.items()}

    def siblings(exit_id):
        p0, h0 = starts[exit_id]
        out = []
        for lid, (p, h) in starts.items():
            if lid == exit_id or lid in banned:
                continue
            if np.linalg.norm(p - p0) < sibling_gap_m and abs(wrap_angle(h - h0)) < math.radians(15.0):
                out.append(lid)
        return out

    dist, prev = {start_lane: 0.0}, {}
    queue = [(0.0, start_lane)]
    while queue:
        d, lid = heapq.heappop(queue)
        if lid == goal_lane:
            break
        if d > dist[lid]:
            continue
        for nxt in lanes[lid].exits:
            if nxt in banned or nxt not in lanes:
                continue
            for cand_id, extra in [(nxt, 0.0)] + [(sib, change_penalty_m) for sib in siblings(nxt)]:
                cand = d + lanes[lid].length_m + extra
                if cand < dist.get(cand_id, math.inf):
                    dist[cand_id] = cand
                    prev[cand_id] = lid
                    heapq.heappush(queue, (cand, cand_id))
    if goal_lane not in dist:
        raise ValueError(f"lane {goal_lane} unreachable from {start_lane}")
    chain = [goal_lane]
    while chain[-1] != start_lane:
        chain.append(prev[chain[-1]])
    return chain[::-1]


def check_topology(roads):
    for road in roads:
        if not 0 <= road["type"] <= 9:
            continue
        for key in ("entry_lanes", "exit_lanes"):
            for other in road[key]:
                if not 0 <= other < len(roads) or not 0 <= roads[other]["type"] <= 9:
                    raise ValueError(f"lane {road['id']} {key} references non-lane {other}")
        if road["S"] < 2 or len(road["widths"]) != road["S"] or len(road["cum_lengths"]) != road["S"]:
            raise ValueError(f"lane {road['id']} has inconsistent per-point arrays")
    for idx, road in enumerate(roads):
        if road["id"] != idx:
            raise ValueError(f"road {idx} carries id {road['id']}")


def light_states(frame_count, phases):
    """Per-step light states from (state, duration_s) phases; the last phase holds to the end."""
    states = []
    for state, duration_s in phases:
        states.extend([state] * int(round(duration_s / LOG_DT_S)))
    states = states[:frame_count]
    states.extend([phases[-1][0]] * (frame_count - len(states)))
    return states


def write_maplet(path, name, roads, traffic, actors, frame_count, light_phases=None):
    """Write the maplet .bin: actors[0] is the policy car; light_phases maps traffic idx -> phases (else off)."""
    check_topology(roads)
    agents = [actor.record(idx, frame_count, mark_as_expert=0 if idx == 0 else 1) for idx, actor in enumerate(actors)]
    out_traffic = []
    for idx, tc in enumerate(traffic):
        phases = (light_phases or {}).get(idx, [(LIGHT_OFF, 1.0)])
        out_traffic.append({**tc, "id": idx, "states": tuple(light_states(frame_count + 1, phases)),
                            "junction_id": tc.get("junction_id", -1), "phase_idx": tc.get("phase_idx", -1)})
    zone_ids = {}
    for road in roads:
        if 0 <= road["type"] <= 9:
            original = road.get("speed_zone_idx", -1)
            if original >= 0 and original not in zone_ids:
                zone_ids[original] = len(zone_ids)
            road["speed_zone_idx"] = zone_ids.get(original, -1)
    data = {"agents": agents, "roads": roads, "traffic": out_traffic, "objects": [], "lane_graph": lane_graph(roads),
            "scenario_id": name.encode().ljust(128, b"\0")[:128], "dataset_name": b"maplet".ljust(32, b"\0"),
            "log_length": frame_count, "log_dt": LOG_DT_S, "objects_of_interest": (), "tracks_to_predict": (),
            "has_phase_section": True, "has_width_section": True, "has_zone_section": True}
    write_bin(data, path)
    roundtrip = read_bin(path)
    if len(roundtrip["agents"]) != len(agents) or len(roundtrip["roads"]) != len(roads):
        raise ValueError(f"{path}: round-trip mismatch")
    return data


# ---------------------------------------------------------------- checks


def box_corners(x, y, heading, length_m, width_m):
    c, sn = math.cos(heading), math.sin(heading)
    half = np.array([[length_m / 2, width_m / 2], [length_m / 2, -width_m / 2], [-length_m / 2, -width_m / 2], [-length_m / 2, width_m / 2]])
    return np.array([x, y]) + half @ np.array([[c, sn], [-sn, c]])


def boxes_overlap(corners_a, corners_b):
    for corners in (corners_a, corners_b):
        for idx in range(4):
            edge = corners[(idx + 1) % 4] - corners[idx]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = corners_a @ axis, corners_b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def segments_hit_box(seg_a, seg_b, x, y, heading, length_m, width_m):
    c, sn = math.cos(heading), math.sin(heading)
    rot = np.array([[c, -sn], [sn, c]])
    pa = (seg_a - np.array([x, y])) @ rot
    pb = (seg_b - np.array([x, y])) @ rot
    d = pb - pa
    t0, t1 = np.zeros(len(pa)), np.ones(len(pa))
    hit = np.ones(len(pa), dtype=bool)
    for axis, half in ((0, length_m / 2), (1, width_m / 2)):
        for p, q in ((-d[:, axis], pa[:, axis] + half), (d[:, axis], half - pa[:, axis])):
            parallel = np.abs(p) < 1e-12
            hit &= ~(parallel & (q < 0))
            r = np.where(parallel, 0.0, q / np.where(parallel, 1.0, p))
            t0 = np.where(~parallel & (p < 0), np.maximum(t0, r), t0)
            t1 = np.where(~parallel & (p > 0), np.minimum(t1, r), t1)
    return hit & (t0 <= t1)


def edge_segments(roads):
    seg_a, seg_b, seg_z = [], [], []
    for road in roads:
        if not 20 <= road["type"] <= 29 or road["S"] < 2:
            continue
        pts = np.stack([np.asarray(road["x"]), np.asarray(road["y"])], axis=1)
        seg_a.append(pts[:-1])
        seg_b.append(pts[1:])
        seg_z.append(np.asarray(road["z"])[:-1])
    return np.concatenate(seg_a), np.concatenate(seg_b), np.concatenate(seg_z)


def offroad_frames(roads, actor, margin_m=0.1):
    seg_a, seg_b, seg_z = edge_segments(roads)
    f = actor.frames
    hits = []
    for idx in range(len(f["x"])):
        if not f["valid"][idx]:
            continue
        x, y, z = f["x"][idx], f["y"][idx], f["z"][idx]
        near = (np.minimum(np.linalg.norm(seg_a - [x, y], axis=1), np.linalg.norm(seg_b - [x, y], axis=1)) < EDGE_SEARCH_RADIUS_M) & (np.abs(seg_z - z) <= Z_BUFFER_M)
        if near.any() and segments_hit_box(seg_a[near], seg_b[near], x, y, f["h"][idx], actor.size_m[0] + 2 * margin_m, actor.size_m[1] + 2 * margin_m).any():
            hits.append(idx)
    return hits


def collision_frames(actor_a, actor_b, margin_m=0.0):
    fa, fb = actor_a.frames, actor_b.frames
    hits = []
    reach = 0.5 * (math.hypot(*actor_a.size_m[:2]) + math.hypot(*actor_b.size_m[:2])) + 2 * margin_m
    for idx in range(len(fa["x"])):
        if not (fa["valid"][idx] and fb["valid"][idx]):
            continue
        if math.hypot(fa["x"][idx] - fb["x"][idx], fa["y"][idx] - fb["y"][idx]) > reach:
            continue
        ca = box_corners(fa["x"][idx], fa["y"][idx], fa["h"][idx], actor_a.size_m[0] + 2 * margin_m, actor_a.size_m[1] + 2 * margin_m)
        cb = box_corners(fb["x"][idx], fb["y"][idx], fb["h"][idx], actor_b.size_m[0], actor_b.size_m[1])
        if boxes_overlap(ca, cb):
            hits.append(idx)
    return hits


def min_gap_m(actor_a, actor_b):
    """Smallest center distance over frames where both are valid."""
    fa, fb = actor_a.frames, actor_b.frames
    both = np.asarray(fa["valid"], bool) & np.asarray(fb["valid"], bool)
    if not both.any():
        return math.inf
    d = np.hypot(np.asarray(fa["x"]) - np.asarray(fb["x"]), np.asarray(fa["y"]) - np.asarray(fb["y"]))
    return float(d[both].min())


def box_clearance_ok(seg_a, seg_b, seg_z, x, y, z, heading, size_m, margin_m):
    near = (np.minimum(np.linalg.norm(seg_a - [x, y], axis=1), np.linalg.norm(seg_b - [x, y], axis=1)) < EDGE_SEARCH_RADIUS_M) & (np.abs(seg_z - z) <= Z_BUFFER_M)
    if not near.any():
        return True
    return not segments_hit_box(seg_a[near], seg_b[near], x, y, heading, size_m[0] + 2 * margin_m, size_m[1] + 2 * margin_m).any()


def turn_around_legs(roads, start_xyz, heading_rad, target_heading_rad, radius_m, margin_m=0.35, size_m=CAR_SIZE_M,
                     max_legs=7, obstacles=()):
    """Multi-point turn: alternate forward-left / reverse-right arcs, each run until the next step would breach the
    margin (road edges or obstacle boxes), until the unwrapped heading reaches target_heading_rad (> heading_rad)."""
    seg_a, seg_b, seg_z = edge_segments(roads)
    x, y, z = start_xyz
    heading = heading_rad
    legs = []
    step_rad = PATH_SPACING_M / radius_m

    def clear(px, py, ph):
        if not box_clearance_ok(seg_a, seg_b, seg_z, px, py, z, ph, size_m, margin_m):
            return False
        corners = box_corners(px, py, ph, size_m[0] + 2 * margin_m, size_m[1] + 2 * margin_m)
        return not any(boxes_overlap(corners, ob) for ob in obstacles)

    for leg_idx in range(max_legs):
        gear = 1 if leg_idx % 2 == 0 else -1
        # forward-left and reverse-right both rotate the heading counter-clockwise
        cx = x - radius_m * math.sin(heading) if gear > 0 else x + radius_m * math.sin(heading)
        cy = y + radius_m * math.cos(heading) if gear > 0 else y - radius_m * math.cos(heading)
        pts = [(x, y, z)]
        while target_heading_rad - heading > 1e-3 and len(pts) < 2000:
            new_heading = heading + step_rad
            if gear > 0:
                nx_, ny_ = cx + radius_m * math.sin(new_heading), cy - radius_m * math.cos(new_heading)
            else:
                nx_, ny_ = cx - radius_m * math.sin(new_heading), cy + radius_m * math.cos(new_heading)
            if not clear(nx_, ny_, new_heading):
                break
            x, y, heading = nx_, ny_, new_heading
            pts.append((x, y, z))
        if len(pts) < 3:
            raise ValueError(f"turn-around leg {leg_idx} cannot move (margin {margin_m} m)")
        legs.append((np.array(pts), gear))
        if target_heading_rad - heading <= 1e-3:
            return legs, (x, y, z, heading)
    raise ValueError("turn-around did not finish within max_legs")
