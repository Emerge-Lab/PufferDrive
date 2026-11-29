"""Scenario assembly for maplets: edits on a full town, scripted actors, crop, checks and the .bin + spec output."""

import json
import math
from pathlib import Path

import numpy as np

import maplet_lib as ml

GOAL_CROP_MARGIN_M = 25.0


class Scenario:
    def __init__(self, name, town_name, duration_s, category, title, test, success, keep_lights=False):
        self.name = name
        self.town = ml.Town(town_name)
        self.town_name = town_name
        self.roads = [ml.copy_road(r) for r in self.town.roads]
        self.traffic = list(self.town.data["traffic"]) if keep_lights else []
        self.light_phases = {}
        self.frame_count = int(round(duration_s / ml.LOG_DT_S)) + 1
        self.duration_s = duration_s
        self.category = category
        self.title = title
        self.test = test
        self.success = success
        self.ego = None
        self.actors = []
        self.closed_lanes = []
        self.notes = []
        self.goal_spacing_m = 30.0
        self.check_margin_m = 0.3
        self.env_overrides = {}

    # ---- lanes on the edited map
    def lane(self, lane_id):
        return ml.Lane(self.roads[lane_id])

    def lane_at(self, x, y, heading_deg, max_dist_m=3.0):
        best, best_dist = None, max_dist_m
        heading = math.radians(heading_deg)
        for road in self.roads:
            if road["type"] not in ml.DRIVABLE_LANE_TYPES:
                continue
            lane = ml.Lane(road)
            s_m, _, dist = lane.project(x, y)
            if dist >= best_dist:
                continue
            if abs(ml.wrap_angle(lane.pose_at(s_m)[3] - heading)) > math.radians(40.0):
                continue
            best, best_dist = road["id"], dist
        if best is None:
            raise ValueError(f"{self.name}: no lane near ({x:.1f}, {y:.1f}) heading {heading_deg}")
        return best

    def s_on(self, lane_id, x, y):
        return self.lane(lane_id).project(x, y)[0]

    def route(self, start_lane, goal_lane, banned=()):
        view = _RoadsView(self.roads)
        return ml.Town.route(view, start_lane, goal_lane, banned)

    def route_with_changes(self, start_lane, goal_lane, banned=(), change_penalty_m=25.0, sibling_gap_m=4.5):
        try:
            return ml.route_with_changes(self.roads, start_lane, goal_lane, banned, change_penalty_m, sibling_gap_m)
        except ValueError as err:
            raise ValueError(f"{self.name}: {err}") from None

    def chain_points(self, chain, s_start_m, s_end_m=None, lateral_offset_m=0.0):
        return ml.chain_points(_RoadsView(self.roads), chain, s_start_m, s_end_m, lateral_offset_m)

    def smooth_chain_points(self, chain, s_start_m, s_end_m=None, change_len_m=18.0, finish_before_m=4.0):
        """Chain points where a jump between non-linked consecutive lanes becomes a lane change along the earlier lane."""
        pieces = []
        for idx, lane_id in enumerate(chain):
            lane = self.lane(lane_id)
            start = s_start_m if idx == 0 else 0.0
            end = lane.length_m if (idx < len(chain) - 1 or s_end_m is None) else s_end_m
            pts = ml.lane_points(lane, start, end)
            if idx + 1 < len(chain):
                nxt = self.lane(chain[idx + 1])
                if np.linalg.norm(lane.points[-1] - nxt.points[0]) > 0.5:
                    preds = [e for e in self.roads[chain[idx + 1]]["entry_lanes"]]
                    if not preds:
                        raise ValueError(f"{self.name}: lane {chain[idx + 1]} has no entry lane to change onto")
                    pred = min(preds, key=lambda e: np.linalg.norm(self.lane(e).points[-1] - lane.points[-1]))
                    pred_lane = self.lane(pred)
                    pred_pts = ml.lane_points(pred_lane, 0.0, pred_lane.length_m)
                    seg_len = end - start
                    blend_start = max(0.0, seg_len - change_len_m - finish_before_m)
                    pts = ml.blend(pts, pred_pts, blend_start, min(change_len_m, seg_len - finish_before_m - blend_start + change_len_m))
            pieces.append(pts)
        return ml.join(*pieces)

    # ---- map edits
    def close(self, cuts, half_width_m, barrels=True, nav_aware=True, barrier_lane=None, barrier_s=None):
        """Close a road: split each (lane_id, x, y) at its point and (nav_aware) unlink head -> tail; add a barrier."""
        for lane_id, x, y in cuts:
            s_m = self.s_on(lane_id, x, y)
            tail_id = ml.split_lane(self.roads, lane_id, s_m)
            if nav_aware:
                ml.disconnect(self.roads, lane_id, tail_id)
            self.closed_lanes.append((lane_id, tail_id))
        ref_lane, ref_x, ref_y = cuts[0] if barrier_lane is None else (barrier_lane, None, None)
        lane = self.lane(ref_lane)
        s_ref = lane.length_m if barrier_s is None else barrier_s
        x, y, z, heading = lane.pose_at(s_ref)
        return self.barrier(x, y, z, heading, half_width_m, barrels)

    def barrier(self, x, y, z, heading_rad, half_width_m, barrels=True, offset_m=0.0):
        """Road edge across the road at (x, y) perpendicular to heading_rad, centred offset_m to the left."""
        nx, ny = -math.sin(heading_rad), math.cos(heading_rad)
        cx, cy = x + offset_m * nx, y + offset_m * ny
        ml.append_road(self.roads, ml.edge_polyline([(cx - half_width_m * nx, cy - half_width_m * ny, z), (cx + half_width_m * nx, cy + half_width_m * ny, z)]))
        if barrels:
            back_x, back_y = cx - 0.6 * math.cos(heading_rad), cy - 0.6 * math.sin(heading_rad)
            for bx, by, bz in ml.barrels_across((back_x, back_y), z, heading_rad, half_width_m - 0.5):
                self.add_static(f"barrel_{len(self.actors)}", bx, by, bz, heading_rad, ml.BARREL_SIZE_M, role="barrier")
        return cx, cy

    # ---- actors
    def set_ego(self, legs, route, start_mps, start_s=0.0, hold_end=False):
        samples = ml.timeline(legs, start_mps)
        # the sim retires the ego at its goal, so after the reference ends it occupies no space (hold_end: it stays put)
        self.ego = ml.Actor("ego", ml.frames(samples, self.frame_count, start_s=start_s, hold_end=hold_end), ml.CAR_SIZE_M, route=route, role="ego")
        self.ego_legs = legs
        self.ego_samples = samples
        return self.ego

    def add_static(self, name, x, y, z, heading_rad, size_m=ml.CAR_SIZE_M, role="parked", agent_type=ml.VEHICLE_TYPE):
        actor = ml.Actor(name, ml.static_frames(x, y, z, heading_rad, self.frame_count), size_m, agent_type=agent_type, role=role)
        self.actors.append(actor)
        return actor

    def add_moving(self, name, legs, start_mps, start_s=0.0, size_m=ml.CAR_SIZE_M, role="traffic", appear=False,
                   hold_end=True, agent_type=ml.VEHICLE_TYPE):
        samples = ml.timeline(legs, start_mps)
        actor = ml.Actor(name, ml.frames(samples, self.frame_count, start_s=start_s, hold_end=hold_end, appear=appear),
                         size_m, agent_type=agent_type, role=role)
        if not np.asarray(actor.frames["valid"]).any():
            return actor
        self.actors.append(actor)
        return actor

    def flow(self, prefix, chain, s_start_m, speed_mps, headway_s, count, first_start_s=0.0, lateral_offset_m=0.0,
             s_end_m=None, size_m=ml.CAR_SIZE_M, appear=True):
        """Cars entering a lane chain at s_start_m every headway_s, driving it at speed_mps, gone at its end."""
        points = self.chain_points(chain, s_start_m, s_end_m, lateral_offset_m)
        made = []
        for idx in range(count):
            leg = ml.Leg(points, cruise_mps=speed_mps, end_mps=speed_mps)
            actor = self.add_moving(f"{prefix}_{idx}", [leg], speed_mps, start_s=first_start_s + idx * headway_s,
                                    size_m=size_m, appear=appear, hold_end=False)
            made.append(actor)
        return made

    def prune_traffic(self, margin_m=0.3, protect=("barrier", "parked", "script")):
        """Drop moving traffic that would overlap another actor; earlier-listed actors win."""
        kept = []
        dropped = []
        for actor in self.actors:
            if actor.role in protect:
                kept.append(actor)
                continue
            if any(ml.collision_frames(actor, other, margin_m) for other in kept):
                dropped.append(actor.name)
                continue
            kept.append(actor)
        self.actors = kept
        if dropped:
            self.notes.append(f"pruned {len(dropped)} conflicting traffic cars")
        return dropped

    def prune_against_ego(self, margin_m=0.6, protect=("barrier", "parked", "script"), drop_followers=False):
        """Drop moving traffic that the ego reference would touch, leaving gaps exactly where the reference goes."""
        hit_names = {a.name for a in self.actors if a.role not in protect and ml.collision_frames(self.ego, a, margin_m)}
        if drop_followers:
            for name in list(hit_names):
                prefix, _, index = name.rpartition("_")
                if index.isdigit():
                    hit_names.add(f"{prefix}_{int(index) + 1}")
        before = len(self.actors)
        self.actors = [a for a in self.actors if a.name not in hit_names]
        dropped = before - len(self.actors)
        if dropped:
            self.notes.append(f"opened gaps for the reference by removing {dropped} cars")
        return dropped

    # ---- checks
    def check(self, ego_margin_m=0.3, allow_ego_contact=False):
        report = {"ego_offroad_frames": ml.offroad_frames(self.roads, self.ego, margin_m=0.05)}
        contacts = {}
        for actor in self.actors:
            hits = ml.collision_frames(self.ego, actor, ego_margin_m)
            if hits:
                contacts[actor.name] = hits[:5]
        report["ego_contacts"] = contacts
        actor_offroad = {}
        for actor in self.actors:
            if actor.role in ("barrier",) or actor.agent_type != ml.VEHICLE_TYPE:
                continue
            hits = ml.offroad_frames(self.roads, actor, margin_m=0.0)
            if hits:
                actor_offroad[actor.name] = hits[:5]
        report["actor_offroad"] = actor_offroad
        pair_hits = {}
        movers = [a for a in self.actors if a.role not in ("barrier",)]
        for i in range(len(movers)):
            for j in range(i + 1, len(movers)):
                if movers[i].role in ("parked", "barrier") and movers[j].role in ("parked", "barrier"):
                    continue
                hits = ml.collision_frames(movers[i], movers[j], 0.0)
                if hits:
                    pair_hits[f"{movers[i].name}/{movers[j].name}"] = hits[:3]
        report["actor_pairs"] = pair_hits
        report["ok"] = not report["ego_offroad_frames"] and (allow_ego_contact or not contacts) and not actor_offroad and not pair_hits
        return report

    # ---- output
    def write(self, out_dir, crop_bbox, extra=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report = self.check(ego_margin_m=self.check_margin_m)
        goal_road = self.roads[self.ego.route[-1]]
        gx, gy = goal_road["x"][-1], goal_road["y"][-1]
        crop_bbox = (min(crop_bbox[0], gx - GOAL_CROP_MARGIN_M), max(crop_bbox[1], gx + GOAL_CROP_MARGIN_M),
                     min(crop_bbox[2], gy - GOAL_CROP_MARGIN_M), max(crop_bbox[3], gy + GOAL_CROP_MARGIN_M))
        roads, traffic, old_to_new = ml.crop(self.roads, self.traffic, crop_bbox, keep_traffic=bool(self.traffic))
        missing = [lane for lane in self.ego.route if lane not in old_to_new]
        if missing:
            raise ValueError(f"{self.name}: ego route lanes {missing} fall outside the crop")
        self.ego.route = tuple(old_to_new[lane] for lane in self.ego.route)
        light_phases = {}
        for old_idx, phases in self.light_phases.items():
            tc = self.traffic[old_idx]
            for new_idx, new_tc in enumerate(traffic):
                if new_tc is not None and new_tc.get("stop_line") == tc.get("stop_line"):
                    light_phases[new_idx] = phases
        bin_path = out_dir / f"{self.name}.bin"
        ml.write_maplet(bin_path, self.name, roads, traffic, [self.ego] + self.actors, self.frame_count, light_phases)
        ego_f = self.ego.frames
        goal_lane = roads[self.ego.route[-1]]
        spec = {
            "name": self.name, "town": self.town_name, "category": self.category, "title": self.title,
            "test": self.test, "success": self.success, "duration_s": self.duration_s,
            "scenario_length": self.frame_count - 1, "dt": ml.LOG_DT_S, "goal_spacing_m": self.goal_spacing_m,
            "crop_bbox": list(crop_bbox), "num_roads": len(roads), "num_actors": 1 + len(self.actors),
            "actor_roles": {role: sum(1 for a in self.actors if a.role == role) for role in sorted({a.role for a in self.actors})},
            "ego_start": [float(ego_f["x"][0]), float(ego_f["y"][0]), float(ego_f["h"][0]), float(math.hypot(ego_f["vx"][0], ego_f["vy"][0]))],
            "goal_xy": [float(goal_lane["x"][-1]), float(goal_lane["y"][-1])],
            "ego_route": list(self.ego.route), "reference_duration_s": float(self.ego_samples[-1, 0]),
            "closed_lanes": self.closed_lanes, "checks": report, "notes": self.notes,
        }
        spec["env_overrides"] = dict(self.env_overrides)
        if extra:
            spec.update(extra)
        (out_dir / f"{self.name}.json").write_text(json.dumps(spec, indent=1, default=_json_default))
        return spec


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value))


class _RoadsView:
    """Town-like view over an edited road list (lanes rebuilt on demand)."""

    def __init__(self, roads):
        self.roads = roads
        self.name = "edited"
        self.lanes = _LaneDict(roads)


class _LaneDict(dict):
    def __init__(self, roads):
        super().__init__()
        self._roads = roads

    def __missing__(self, key):
        road = self._roads[key]
        if not 0 <= road["type"] <= 9:
            raise KeyError(key)
        lane = ml.Lane(road)
        self[key] = lane
        return lane
