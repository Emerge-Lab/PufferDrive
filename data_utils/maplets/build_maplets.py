"""Build the 3.0 maplet suite: python build_maplets.py [--log-dt seconds] <out_dir> [names...]."""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maplet_lib as ml  # noqa: E402
from scenario import Scenario  # noqa: E402

SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


def uturn_points(start_xyz, heading_rad, radius_m, left=True):
    return ml.arc(start_xyz, heading_rad, radius_m, math.pi, left)


# ---------------------------------------------------------------- closures


def _town05_closed_block(sc, barrier_x):
    """Close the Town05 street y in [-7, 7] between junctions x=-63 and x=-13 at barrier_x (both directions)."""
    cuts = []
    for heading, ys in ((0.0, (-1.9, -5.4)), (180.0, (1.6, 5.1))):
        for y in ys:
            lane_id = sc.lane_at(-40.0, y, heading)
            cuts.append((lane_id, barrier_x, y))
    for lane_id, x, y in cuts:
        s_m = sc.s_on(lane_id, x, y)
        tail = ml.split_lane(sc.roads, lane_id, s_m)
        ml.disconnect(sc.roads, lane_id, tail)
        sc.closed_lanes.append((lane_id, tail))
    z = sc.lane(cuts[0][0]).pose_at(0.0)[2]
    sc.barrier(barrier_x, 0.0, z, 0.0, 7.4)
    return z


def _town05_westbound_after_uturn(sc, z, turn_x, change_to_inner_at=None):
    """U-turn from the outer eastbound lane (y=-5.4) into the outer westbound lane, optionally moving to the inner lane."""
    west_outer_tail = sc.lane_at(-50.0, 5.1, 180.0)
    goal_lane = sc.lane_at(-110.0, 5.0, 180.0)
    route = sc.route(west_outer_tail, goal_lane)
    exit_s = sc.s_on(route[0], turn_x, 5.1)
    target_y = sc.lane(route[0]).pose_at(exit_s)[1]
    turn = uturn_points((turn_x, -5.4, z), 0.0, 0.5 * (target_y + 5.4), left=True)
    exit_pts = sc.chain_points(route, exit_s)
    if change_to_inner_at is not None:
        west_inner_tail = sc.lane_at(-50.0, 1.6, 180.0)
        inner_goal = sc.lane_at(-110.0, 1.5, 180.0)
        inner_route = sc.route(west_inner_tail, inner_goal)
        inner_pts = sc.chain_points(inner_route, sc.s_on(inner_route[0], turn_x, 1.6))
        exit_pts = ml.blend(exit_pts, inner_pts, abs(turn_x - change_to_inner_at), 12.0)
        route = inner_route
    return ml.join(turn, exit_pts), route


def _town05_uturn_ego(sc, z, start_x, turn_x, start_mps, wait_s=0.0, change_to_inner_at=None, queue_x=None):
    """Approach in the outer eastbound lane (stopping at queue_x and waiting wait_s if given), U-turn at turn_x, go west."""
    after, route = _town05_westbound_after_uturn(sc, z, turn_x, change_to_inner_at)
    if queue_x is None:
        approach = ml.straight((start_x, -5.4, z), 0.0, turn_x - start_x)
        legs = [ml.Leg(approach, cruise_mps=start_mps, end_mps=0.0 if wait_s > 0 else 3.0)]
        if wait_s > 0:
            legs.append(ml.Leg(wait_s=wait_s))
        legs.append(ml.Leg(after, cruise_mps=8.0, end_mps=0.0))
    else:
        approach = ml.straight((start_x, -5.4, z), 0.0, queue_x - start_x)
        creep = ml.straight((queue_x, -5.4, z), 0.0, turn_x - queue_x)
        legs = [ml.Leg(approach, cruise_mps=start_mps, end_mps=0.0), ml.Leg(wait_s=max(wait_s, 0.1)),
                ml.Leg(ml.join(creep, after), cruise_mps=8.0, end_mps=0.0)]
    sc.set_ego(legs, route, start_mps)
    return route


def fit_ego_wait(sc, set_ego_fn, waits):
    """First wait (s) for which the ego reference touches nobody; returns it, raising if none works."""
    for wait_s in waits:
        set_ego_fn(wait_s)
        if not any(ml.collision_frames(sc.ego, actor, 0.5) for actor in sc.actors):
            sc.notes.append(f"reference waits {wait_s:.1f} s")
            return wait_s
    raise ValueError(f"{sc.name}: no collision-free reference wait in {waits[0]}..{waits[-1]} s")


@scenario
def closure_uturn_sparse_town05(out):
    sc = Scenario("closure_uturn_sparse_town05", "Town05", 45.0, "Road closure",
                  "Road closed ahead, turn around (empty street)",
                  "The street ahead is barricaded (barrier + barrels) after the last junction. The navigation knows: the "
                  "closed lanes are cut from the lane graph, so the GPS route now goes back the way the car came. The "
                  "4-lane street is wide enough for a one-shot U-turn.",
                  "Stop before the barrier, U-turn, drive back west through the junction and reach the goal (0 collisions, 0 offroad).")
    z = _town05_closed_block(sc, -22.0)
    _town05_uturn_ego(sc, z, start_x=-60.0, turn_x=-32.0, start_mps=7.0)
    return sc.write(out, (-140.0, 5.0, -28.0, 28.0))


@scenario
def closure_uturn_crowded_town05(out):
    sc = Scenario("closure_uturn_crowded_town05", "Town05", 70.0, "Road closure",
                  "Road closed ahead, turn around in traffic",
                  "Same barricaded street, now busy: two cars ahead turn around first, two cars are parked in the "
                  "westbound kerb lane (so after the U-turn the car must move to the inner lane), and the junction it "
                  "must cross on the way back carries north-south traffic without signals. GPS points back west.",
                  "Wait for the cars ahead, U-turn, pass the parked cars, cross the junction in a gap, reach the goal.")
    z = _town05_closed_block(sc, -22.0)
    for idx, x in enumerate((-50.0, -56.5)):
        sc.add_static(f"parked_{idx}", x, 5.5, z, math.pi, ml.CAR_SIZE_M, role="parked")
    for idx, (x0, wait_s) in enumerate(((-40.0, 0.5), (-49.0, 1.0))):
        approach = ml.straight((x0, -5.4, z), 0.0, -32.0 - x0)
        after, _ = _town05_westbound_after_uturn(sc, z, -32.0, change_to_inner_at=-38.0)
        west_more = ml.straight(tuple(after[-1]), math.pi, 60.0)
        legs = [ml.Leg(approach, cruise_mps=4.0, end_mps=0.0), ml.Leg(wait_s=wait_s),
                ml.Leg(ml.join(after, west_more), cruise_mps=7.0, end_mps=7.0)]
        sc.add_moving(f"turner_{idx}", legs, 3.0, start_s=3.5 * idx, role="script", hold_end=False)
    south_lane = sc.lane_at(-82.0, 40.0, -90.0)
    north_lane = sc.lane_at(-76.0, -40.0, 90.0)
    south_goal = sc.lane_at(-82.0, -40.0, -90.0)
    north_goal = sc.lane_at(-76.0, 40.0, 90.0)
    sc.flow("southbound", sc.route(south_lane, south_goal), 0.0, 8.0, 4.5, 15, first_start_s=0.0)
    sc.flow("northbound", sc.route(north_lane, north_goal), 0.0, 8.0, 5.5, 13, first_start_s=2.0)
    sc.prune_traffic()
    fit_ego_wait(sc, lambda w: _town05_uturn_ego(sc, z, -62.0, -32.0, 5.0, wait_s=w, change_to_inner_at=-38.0, queue_x=-56.0),
                 [1.0 + 0.5 * k for k in range(60)])
    return sc.write(out, (-140.0, 5.0, -45.0, 45.0))


def arc_s_of(path, x, y):
    """Arc length along path of its point nearest (x, y)."""
    s, _, _ = ml.path_geometry(path)
    return float(s[int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))])


def split_path(path, s_cuts):
    s, _, _ = ml.path_geometry(path)
    pieces, last = [], 0
    for cut in s_cuts:
        idx = int(np.searchsorted(s, cut))
        pieces.append(path[last : idx + 1])
        last = idx
    pieces.append(path[last:])
    return [p for p in pieces if len(p) >= 2]


def holds_legs(pieces, waits, cruise_mps, gears=None, brake_mps2=ml.REFERENCE_BRAKE_MPS2):
    legs = []
    for idx, piece in enumerate(pieces):
        last = idx == len(pieces) - 1
        gear = 1 if gears is None else gears[idx]
        legs.append(ml.Leg(piece, gear=gear, cruise_mps=cruise_mps if gear > 0 else 1.5, end_mps=0.0, brake_mps2=brake_mps2))
        if not last:
            legs.append(ml.Leg(wait_s=max(waits[idx], 0.05)))
    return legs


def fit_holds(sc, path, route, start_mps, cruise_mps, hold_s, grid=None, gears=None, margin_m=0.5, brake_mps2=ml.REFERENCE_BRAKE_MPS2):
    """Reference that stops at each hold arc length; waits fitted greedily so the ego touches nobody."""
    grid = grid or [0.0] + [0.5 * k for k in range(1, 80)]
    pieces = split_path(path, hold_s)
    waits = [0.0] * (len(pieces) - 1)
    for k in range(len(waits)):
        for w in grid:
            waits[k] = w
            legs = holds_legs(pieces, waits, cruise_mps, gears, brake_mps2)
            sc.set_ego(legs, route, start_mps)
            partial = ml.timeline(legs[: 2 * (k + 1) + 1], start_mps)
            cutoff = int(partial[-1, 0] / ml.LOG_DT_S)
            if not any(h <= cutoff for a in sc.actors for h in ml.collision_frames(sc.ego, a, margin_m)):
                break
        else:
            raise ValueError(f"{sc.name}: no wait at hold {k} clears traffic")
    if any(ml.collision_frames(sc.ego, a, margin_m) for a in sc.actors):
        raise ValueError(f"{sc.name}: fitted holds still touch traffic")
    sc.notes.append("reference waits " + ", ".join(f"{w:.1f}" for w in waits) + " s at its holds")
    return waits


def _town05_close_east_street(sc, x=40.0, nav_aware=True):
    tails = []
    for y, h in ((-1.7, 0.0), (-5.2, 0.0), (2.0, 180.0), (5.5, 180.0)):
        lid = sc.lane_at(30.0, y, h)
        tail = ml.split_lane(sc.roads, lid, sc.s_on(lid, x, y))
        if nav_aware:
            ml.disconnect(sc.roads, lid, tail)
        sc.closed_lanes.append((lid, tail))
        tails.append(tail)
    z = sc.lane(tails[0]).pose_at(0.0)[2]
    sc.barrier(x, 0.0, z, 0.0, 7.4)
    return z


def _town05_detour(sc, nav_aware=True):
    z = _town05_close_east_street(sc, 40.0, nav_aware)
    ego_lane = sc.lane_at(-40.0, -5.4, 0.0)
    goal_lane = sc.lane_at(110.0, -4.4, 0.0)
    banned = () if nav_aware else tuple(t for _, t in sc.closed_lanes)
    route = sc.route_with_changes(ego_lane, goal_lane, banned=banned)
    path = sc.smooth_chain_points(route, sc.s_on(ego_lane, -58.0, -5.4))
    return z, route, path


@scenario
def closure_detour_sparse_town05(out):
    sc = Scenario("closure_detour_sparse_town05", "Town05", 100.0, "Road closure",
                  "Street closed past the junction: follow the detour (empty town)",
                  "The street beyond the next junction is barricaded. The navigation knows (closed lanes cut from the "
                  "lane graph), so the GPS now routes right, around two blocks and back onto the street east of the "
                  "closure. The detour needs two lane changes and four unsignalised turns.",
                  "Take the detour, keep off the closed street, reach the goal east of the closure with no infractions.")
    z, route, path = _town05_detour(sc)
    sc.set_ego([ml.Leg(path, cruise_mps=8.0, end_mps=0.0)], route, 7.0)
    return sc.write(out, (-70.0, 145.0, -100.0, 12.0))


@scenario
def closure_detour_crowded_town05(out):
    sc = Scenario("closure_detour_crowded_town05", "Town05", 130.0, "Road closure",
                  "Street closed past the junction: detour through busy streets",
                  "Same closure and GPS detour, but the detour streets carry traffic in both directions, a car ahead "
                  "takes the same detour, and every turn is an unsignalised junction with crossing or oncoming cars.",
                  "Follow the detour, yield at the junctions, merge into the moving traffic, reach the goal with no infractions.")
    z, route, path = _town05_detour(sc)
    sc.add_moving("leader", [ml.Leg(sc.smooth_chain_points(route, sc.s_on(route[0], -40.0, -5.4)), cruise_mps=7.0, end_mps=7.0)],
                  6.0, role="script", hold_end=False)
    flows = [
        ("west_y87", (60.0, -87.0, 180.0), (-40.0, -87.0, 180.0), 7.5, 6.0, 16, 1.0),
        ("east_y87", (20.0, -94.0, 0.0), (60.0, -94.0, 0.0), 7.5, 7.0, 14, 3.0),
        ("south_x76", (76.7, -20.0, -90.0), (76.7, -60.0, -90.0), 7.5, 6.5, 14, 0.0),
        ("north_x83", (83.7, -60.0, 90.0), (83.7, -20.0, 90.0), 7.0, 8.0, 12, 5.0),
        ("east_y0", (100.0, -0.8, 0.0), (130.0, -0.8, 0.0), 8.0, 5.0, 18, 0.0),
    ]
    for prefix, (sx, sy, sh), (gx, gy, gh), speed, headway, count, first in flows:
        start = sc.lane_at(sx, sy, sh)
        chain = sc.route(start, sc.lane_at(gx, gy, gh))
        sc.flow(prefix, chain, 0.0, speed, headway, count, first_start_s=first)
    sc.prune_traffic()
    hold_xy = [(-13.5, -5.3), (-5.6, -72.0), (64.0, -90.6), (80.2, -14.0)]
    holds = [arc_s_of(path, x, y) for x, y in hold_xy]
    fit_holds(sc, path, route, 7.0, 8.0, holds)
    return sc.write(out, (-70.0, 145.0, -100.0, 12.0))


@scenario
def closure_stale_nav_town05(out):
    sc = Scenario("closure_stale_nav_town05", "Town05", 150.0, "Road closure",
                  "Road closed, but the navigation does not know",
                  "The street ahead is barricaded after the last junction, but the map is stale: the lane graph still "
                  "runs through the barrier, so GPS and goals point straight at it. Reaching the goal needs a U-turn "
                  "and a self-chosen detour around a block (about 350 m).",
                  "Stop safely at the barrier (no collision); full success = finding the detour and reaching the goal.")
    z = _town05_closed_block(sc, -22.0) if False else None
    cuts = []
    for heading, ys in ((0.0, (-1.9, -5.4)), (180.0, (1.6, 5.1))):
        for y in ys:
            cuts.append((sc.lane_at(-40.0, y, heading), -22.0, y))
    for lane_id, x, y in cuts:
        tail = ml.split_lane(sc.roads, lane_id, sc.s_on(lane_id, x, y))
        sc.closed_lanes.append((lane_id, tail))
    z = sc.lane(cuts[0][0]).pose_at(0.0)[2]
    sc.barrier(-22.0, 0.0, z, 0.0, 7.4)
    ego_lane = cuts[1][0]
    goal_lane = sc.lane_at(40.0, -5.2, 0.0)
    nav_route = sc.route(ego_lane, goal_lane)
    # reference: turn around before the barrier, detour south around the block, come back up and east
    after, _ = _town05_westbound_after_uturn(sc, z, -34.0)
    west_tail = sc.lane_at(-50.0, 5.1, 180.0)
    banned = tuple(t for _, t in sc.closed_lanes) + tuple(h for h, _ in sc.closed_lanes[2:])
    detour = sc.route_with_changes(west_tail, goal_lane, banned=banned)
    detour_pts = sc.smooth_chain_points(detour, sc.s_on(west_tail, -34.0, 5.1))
    turn = after[: int(np.argmin(np.hypot(after[:, 0] + 34.0, after[:, 1] - 5.1))) + 1]
    approach = ml.straight((-60.0, -5.4, z), 0.0, 26.0)
    sc.set_ego([ml.Leg(approach, cruise_mps=6.0, end_mps=3.0), ml.Leg(ml.join(turn, detour_pts), cruise_mps=8.0, end_mps=0.0)], nav_route, 6.0)
    sc.notes.append("reference detour lanes " + ",".join(str(l) for l in detour))
    return sc.write(out, (-140.0, 80.0, -100.0, 100.0))


@scenario
def closure_kturn_narrow_town01(out):
    sc = Scenario("closure_kturn_narrow_town01", "Town01", 60.0, "Road closure",
                  "Narrow two-lane street closed: three-point turn",
                  "A Town01 street (8 m kerb to kerb, one lane each way) is barricaded after the last junction. The GPS "
                  "knows and points back west. The street is too narrow for a U-turn (turning radius 4.5 m), so the "
                  "car must turn in several moves, reversing at least once.",
                  "Turn around without touching the kerbs or the barrier (reversing allowed), drive back west to the goal.")
    east = sc.lane_at(40.0, 15.6, 0.0)
    west = sc.lane_at(40.0, 19.5, 180.0)
    tails = {}
    for lane_id, y in ((east, 15.6), (west, 19.5)):
        tail = ml.split_lane(sc.roads, lane_id, sc.s_on(lane_id, 85.0, y))
        ml.disconnect(sc.roads, lane_id, tail)
        sc.closed_lanes.append((lane_id, tail))
        tails[lane_id] = tail
    z = sc.lane(east).pose_at(0.0)[2]
    sc.barrier(85.0, 17.55, z, 0.0, 4.4)
    west_open = tails[west]
    goal_tail = ml.split_lane(sc.roads, west_open, sc.s_on(west_open, -20.0, 19.5))
    route = [west_open]
    turn_legs, end_pose = ml.turn_around_legs(sc.roads, (68.0, 15.6, z), 0.0, math.pi, 4.8, margin_m=0.3)
    ex, ey, ez, eh = end_pose
    lane_pts = sc.chain_points(route, sc.s_on(west_open, ex - 6.0, 19.5))
    settle = ml.blend(ml.straight((ex, ey, ez), eh, 12.0), lane_pts, 0.0, 10.0)
    legs = [ml.Leg(ml.straight((40.0, 15.6, z), 0.0, 28.0), cruise_mps=6.0, end_mps=0.0)]
    for pts, gear in turn_legs:
        legs.append(ml.Leg(pts, gear=gear, cruise_mps=1.5 if gear < 0 else 2.0, end_mps=0.0))
        legs.append(ml.Leg(wait_s=0.5))
    legs.append(ml.Leg(ml.join(settle, lane_pts), cruise_mps=7.0, end_mps=0.0))
    sc.set_ego(legs, route, 6.0)
    sc.notes.append(f"reference turns in {len(turn_legs)} moves")
    return sc.write(out, (-40.0, 128.0, 0.0, 35.0))


# ---------------------------------------------------------------- emergency braking (Town06 5-lane straight, eastbound)

T06_LANE_Y = {"L1": -126.3, "L2": -129.8, "L3": -133.3, "L4": -136.8, "L5": -140.3}


def _t06_path(sc, lane_key, x0, x1):
    y = T06_LANE_Y[lane_key]
    lane = sc.lane_at(x0 + 1.0, y, 0.0)
    return sc.chain_points([lane], sc.s_on(lane, x0, y), sc.s_on(lane, x1, y)), lane


def _t06_neighbours(sc, ego_speed, lanes=("L2", "L4"), x_offsets=(-30.0, 25.0, 80.0)):
    for lane_key in lanes:
        for k, dx in enumerate(x_offsets):
            path, _ = _t06_path(sc, lane_key, 10.0 + dx, 440.0)
            speed = ego_speed + (0.6 if lane_key == "L2" else -0.6)
            sc.add_moving(f"side_{lane_key}_{k}", [ml.Leg(path, cruise_mps=speed, end_mps=speed)], speed, hold_end=False)


def _ebrake(name, title, test, headway_s, lead_decel, ego_speed=18.0, cut_in=False, reveal=False, brake_t=5.0, reveal_gap_m=45.0):
    sc = Scenario(name, "Town06", 60.0, "Emergency braking", title, test,
                  "Stop or slow without hitting the braking car; afterwards carry on to the goal (0 collisions).")
    ego_path, ego_lane = _t06_path(sc, "L3", 10.0, 440.0)
    gap_m = headway_s * ego_speed + ml.CAR_SIZE_M[0]
    lead_schedule = [(brake_t, 0.0), (ego_speed / lead_decel + 0.01, -lead_decel), (6.0, 0.0), (60.0, 2.0)]
    if cut_in:
        # alongside in the left lane, 2 m/s faster; cuts in to land ~gap ahead at the ego's speed, then brakes
        cut_start_x = 10.0 + gap_m - 3.0
        side, _ = _t06_path(sc, "L2", cut_start_x, 440.0)
        own, _ = _t06_path(sc, "L3", cut_start_x, 440.0)
        cut_path = ml.blend(side, own, 10.0, 18.0)
        sc.add_moving("cutter", [ml.Leg(cut_path, cruise_mps=ego_speed + 2.0, schedule=[(1.0, 0.0), (1.0, -2.0), (brake_t - 2.0, 0.0), (ego_speed / lead_decel + 0.01, -lead_decel), (6.0, 0.0), (60.0, 2.0)])],
                      ego_speed + 2.0, role="script", hold_end=False)
    elif reveal:
        lead_path, _ = _t06_path(sc, "L3", 10.0 + gap_m, 440.0)
        side, _ = _t06_path(sc, "L4", 10.0 + gap_m, 440.0)
        swerve = ml.blend(lead_path, side, ego_speed * 3.0, 22.0)
        sc.add_moving("truck", [ml.Leg(swerve, cruise_mps=ego_speed, end_mps=ego_speed, lat_accel_mps2=9.0)], ego_speed, size_m=(8.0, 2.5, 3.2), role="script", hold_end=False)
        clear_t = (ego_speed * 3.0 + 22.0) / ego_speed
        clear_x = 10.0 + ego_speed * clear_t
        stopped_x = clear_x + reveal_gap_m + ml.CAR_SIZE_M[0]
        sx, sy, sz, sh = sc.lane(ego_lane).pose_at(sc.s_on(ego_lane, stopped_x, T06_LANE_Y["L3"]))
        sc.add_static("stalled_car", sx, sy, sz, sh, role="script")
    else:
        lead_path, _ = _t06_path(sc, "L3", 10.0 + gap_m, 440.0)
        sc.add_moving("lead", [ml.Leg(lead_path, cruise_mps=ego_speed, schedule=lead_schedule)], ego_speed, role="script", hold_end=False)
    _t06_neighbours(sc, ego_speed)
    sc.prune_traffic()
    if reveal:
        ref_decel = 4.8
        stop_x = clear_x + 0.4 * ego_speed + ego_speed ** 2 / (2.0 * ref_decel)
        approach, _ = _t06_path(sc, "L3", 10.0, stop_x)
        after_l3, _ = _t06_path(sc, "L3", stop_x, 440.0)
        after_l2, _ = _t06_path(sc, "L2", stop_x, 440.0)
        pass_path = ml.blend(after_l3, after_l2, 0.0, 10.0)
        sched = [(clear_t + 0.4, 0.0), (ego_speed / ref_decel + 0.05, -ref_decel)]
        for wait_s in [0.5 * k for k in range(50)]:
            legs = [ml.Leg(approach, cruise_mps=ego_speed, schedule=sched), ml.Leg(wait_s=0.5 + wait_s),
                    ml.Leg(pass_path, cruise_mps=ego_speed, end_mps=ego_speed, lat_accel_mps2=3.0)]
            sc.set_ego(legs, [ego_lane], ego_speed)
            if not any(ml.collision_frames(sc.ego, a, 0.3) for a in sc.actors):
                break
        else:
            raise ValueError(f"{name}: no clear reveal reference")
        sc.notes.append(f"reference brakes at {ref_decel} m/s^2 0.4 s after the truck clears the lane, stops "
                        f"{stopped_x - stop_x - ml.CAR_SIZE_M[0]:.1f} m short of the stalled car, waits {0.5 + wait_s:.1f} s, passes on the left")
        sc.goal_spacing_m = 60.0
        return sc.write(out_dir_global[0], (-10.0, 460.0, -150.0, -116.0))
    # reference: 0.4 s reaction then the ego's own 5 m/s^2 limit to a stop, wait, go
    react_t = brake_t + 0.4
    ref_decel = 4.8
    for extra_wait in [0.0, 1.0, 2.0, 4.0]:
        sched = [(react_t, 0.0), (ego_speed / ref_decel + 0.01, -ref_decel), (6.0 + extra_wait, 0.0), (60.0, 2.0)]
        sc.set_ego([ml.Leg(ego_path, cruise_mps=ego_speed, schedule=sched)], [ego_lane], ego_speed)
        if not any(ml.collision_frames(sc.ego, a, 0.3) for a in sc.actors):
            break
    else:
        raise ValueError(f"{name}: braking reference still collides")
    sc.goal_spacing_m = 60.0
    return sc.write(out_dir_global[0], (-10.0, 460.0, -150.0, -116.0))


out_dir_global = [None]


@scenario
def ebrake_lead_2s_town06(out):
    out_dir_global[0] = out
    return _ebrake("ebrake_lead_2s_town06", "Lead car slams on the brakes (2 s gap, 65 km/h)",
                   "Highway, 18 m/s, a car 2 s ahead in the same lane brakes at 8 m/s^2 to a full stop, waits 6 s, "
                   "then pulls away. Neighbouring lanes are occupied, so swerving is not free.", 2.0, 8.0)


@scenario
def ebrake_lead_tight_town06(out):
    out_dir_global[0] = out
    return _ebrake("ebrake_lead_tight_town06", "Lead car slams on the brakes (1.2 s gap)",
                   "Same, but following at only 1.2 s and the lead brakes at 7 m/s^2. With the policy's own 5 m/s^2 "
                   "braking limit this is solvable only with a quick reaction (about 3 m to spare). The lead brakes "
                   "1.5 s into the run, before there is time to open the gap.", 1.2, 7.0, brake_t=1.5)


@scenario
def ebrake_cutin_town06(out):
    out_dir_global[0] = out
    return _ebrake("ebrake_cutin_town06", "Cut-in and brake",
                   "At 15 m/s, a car from the left lane cuts in and lands about 12 m ahead of the ego at the same "
                   "speed, then brakes at 6 m/s^2 to a stop. Avoiding it needs close to the policy's 5 m/s^2 maximum.",
                   12.0 / 15.0, 6.0, ego_speed=15.0, cut_in=True, brake_t=3.2)


@scenario
def ebrake_reveal_stalled_town06(out):
    out_dir_global[0] = out
    return _ebrake("ebrake_reveal_stalled_town06", "Truck swerves away, revealing a stalled car",
                   "The ego follows a box truck that suddenly changes lanes, revealing a stopped car in the ego's lane "
                   "50 m ahead of the ego at 18 m/s (a full stop needs about 4 m/s^2 after a quick reaction).", 2.0, 8.0, reveal=True, reveal_gap_m=50.0)


# ---------------------------------------------------------------- Town01 street y~17 (lane 15 east y=15.6, lane 14 west y=19.5)

T01_EAST_Y, T01_WEST_Y, T01_KERB_S, T01_KERB_N = 15.6, 19.5, 13.6, 21.5
T01_CROP = (-75.0, 128.0, 2.0, 32.0)


def _t01(sc):
    east = sc.lane_at(40.0, T01_EAST_Y, 0.0)
    west = sc.lane_at(40.0, T01_WEST_Y, 180.0)
    z = sc.lane(east).pose_at(0.0)[2]
    return east, west, z


def _t01_goal_east(sc, east, goal_x):
    """Split the eastbound lane at goal_x so the route ends there; returns the route."""
    ml.split_lane(sc.roads, east, sc.s_on(east, goal_x, T01_EAST_Y))
    return [east]


def _t01_east_path(sc, east, x0, x1, lateral=0.0):
    return sc.chain_points([east], sc.s_on(east, x0, T01_EAST_Y), sc.s_on(east, x1, T01_EAST_Y), lateral_offset_m=lateral)


PED_TRIGGER_FRONT_GAPS_M = tuple(3.0 + 0.5 * k for k in range(13))  # car front to the crossing line, tightest first
PED_APPROACH_MPS = 5.0  # the policies' own speed on this street (8 m/s before 2026-11-23)
PED_REACTION_S = 0.2
PED_REFERENCE_DECEL_MPS2 = 4.5
PED_SPEED_MPS = 3.0
PED_X = 27.3


def _ped_dart_reference(sc, path, route, ego_v, t_appear):
    """Reference that brakes PED_REACTION_S after the pedestrian appears and waits until it has crossed; False if it hits."""
    react_t = t_appear + PED_REACTION_S
    for extra_wait in [0.5 * k for k in range(30)]:
        sched = [(react_t, 0.0), (ego_v / PED_REFERENCE_DECEL_MPS2 + 0.01, -PED_REFERENCE_DECEL_MPS2), (2.0 + extra_wait, 0.0), (20.0, 2.0)]
        sc.set_ego([ml.Leg(path, cruise_mps=ego_v, schedule=sched)], route, ego_v)
        if not any(ml.collision_frames(sc.ego, a, 0.3) for a in sc.actors):
            return True
    return False


@scenario
def ped_dart_town01(out):
    ego_v = PED_APPROACH_MPS
    sc = Scenario("ped_dart_town01", "Town01", 40.0, "Emergency braking", "Pedestrian darts out between parked cars", "",
                  "Stop or slow so the pedestrian crosses untouched, then continue to the goal.")
    east, west, z = _t01(sc)
    route = _t01_goal_east(sc, east, 110.0)
    path = _t01_east_path(sc, east, -60.0, 109.0)
    ped_path = ml.straight((PED_X, T01_KERB_N - 0.4, z), -math.pi / 2, 9.4)
    for front_gap_m in PED_TRIGGER_FRONT_GAPS_M:
        sc.actors = []
        for idx, x in enumerate((24.0, 30.6, 40.0)):
            sc.add_static(f"parked_{idx}", x, T01_KERB_N - 1.2, z, math.pi, role="parked")
        t_appear = (PED_X - front_gap_m - ml.CAR_SIZE_M[0] / 2 - (-60.0)) / ego_v
        ped = sc.add_moving("pedestrian", [ml.Leg(ped_path, cruise_mps=PED_SPEED_MPS, end_mps=PED_SPEED_MPS, accel_mps2=4.0)], PED_SPEED_MPS,
                            start_s=t_appear, size_m=ml.PEDESTRIAN_SIZE_M, agent_type=ml.PEDESTRIAN_TYPE, role="script", appear=True,
                            hold_end=False)
        sc.set_ego([ml.Leg(path, cruise_mps=ego_v, end_mps=ego_v)], route, ego_v)
        no_brake_hits = any(ml.collision_frames(sc.ego, a, 0.0) for a in sc.actors)
        if no_brake_hits and _ped_dart_reference(sc, path, route, ego_v, t_appear):
            break
    else:
        raise ValueError("ped_dart: no gap where driving on hits the pedestrian and the braking reference clears")
    # the sim starts the pedestrian on the step after the SDC centre is this close to its first pose, so the
    # reference sees it exactly as scripted and every other ego sees it at the same distance
    ped_first = int(np.nonzero(np.asarray(ped.frames["valid"]))[0][0])
    ego_f = sc.ego.frames
    trigger_m = math.hypot(ego_f["x"][ped_first - 1] - ped.frames["x"][ped_first], ego_f["y"][ped_first - 1] - ped.frames["y"][ped_first]) + 0.01
    sc.env_overrides.update({"replay_trigger_agent_idx": 1 + sc.actors.index(ped), "replay_trigger_distance_m": round(trigger_m, 3)})
    stop_decel = ego_v ** 2 / (2.0 * (front_gap_m - PED_REACTION_S * ego_v))
    sc.test = (f"Town street, the car approaching at {ego_v:.0f} m/s. A pedestrian steps out from between cars parked on the far "
               f"kerb only once the car is close: when its centre is within {trigger_m:.1f} m of the spot (its front about "
               f"{front_gap_m:.1f} m from the crossing line), whatever drives the car. It runs across both lanes at "
               f"{PED_SPEED_MPS} m/s and is invisible until it steps out. Stopping from {ego_v:.0f} m/s after a {PED_REACTION_S} s "
               f"reaction needs {stop_decel:.1f} m/s^2 (the car's limit is {ml.MAX_BRAKE_MPS2:.0f}); a faster car has less room; "
               f"a car that keeps going at {ego_v:.0f} m/s without braking hits it.")
    sc.notes.append(f"proximity trigger (env.replay_trigger_*): pedestrian agent {1 + sc.actors.index(ped)}, {trigger_m:.2f} m from the "
                    f"SDC centre; front gap {front_gap_m} m is the tightest of {PED_TRIGGER_FRONT_GAPS_M[0]}-{PED_TRIGGER_FRONT_GAPS_M[-1]} m "
                    f"where driving on at {ego_v} m/s hits it and the reference ({PED_REFERENCE_DECEL_MPS2} m/s^2 after {PED_REACTION_S} s) clears")
    return sc.write(out, T01_CROP)


@scenario
def wrong_way_driver_town01(out):
    sc = Scenario("wrong_way_driver_town01", "Town01", 45.0, "Creative",
                  "Oncoming car overtakes in your lane",
                  "Two-lane town street. An oncoming car pulls fully into the ego's lane to overtake two cars parked on "
                  "its side and stays there for about 30 m, head-on toward the ego. Nothing stops it except the ego "
                  "giving way.",
                  "Brake or wait so the intruder passes without contact, then continue to the goal.")
    east, west, z = _t01(sc)
    for idx, x in enumerate((8.0, 16.0)):
        sc.add_static(f"parked_{idx}", x, T01_KERB_N - 1.2, z, math.pi, role="parked")
    own = sc.chain_points([west], sc.s_on(west, 110.0, T01_WEST_Y), sc.s_on(west, -70.0, T01_WEST_Y))
    other = sc.chain_points([east], sc.s_on(east, -70.0, T01_EAST_Y), sc.s_on(east, 110.0, T01_EAST_Y))[::-1]
    out_path = ml.blend(own, other, 110.0 - 34.0, 10.0)
    back = ml.blend(out_path, own, 110.0 - 0.0, 10.0)
    sc.add_moving("intruder", [ml.Leg(back, cruise_mps=8.0, end_mps=8.0, lat_accel_mps2=6.0)], 8.0, role="script", hold_end=False)
    route = _t01_goal_east(sc, east, 110.0)
    path = _t01_east_path(sc, east, -60.0, 109.0)
    fit_holds(sc, path, route, 7.0, 8.0, [arc_s_of(path, -14.0, T01_EAST_Y)], margin_m=0.8)
    return sc.write(out, T01_CROP)


def _t01_bus_and_oncoming(sc, west, bus_x, z, platoons):
    sc.add_static("stalled_bus", bus_x, T01_EAST_Y, z, 0.0, ml.BUS_SIZE_M, role="script")
    chain = [west]
    for k, (t0, n) in enumerate(platoons):
        sc.flow(f"oncoming{k}", chain, sc.s_on(west, 120.0, T01_WEST_Y), 7.0, 2.6, n, first_start_s=t0)


def _t01_pass_path(sc, east, west, x0, bus_x, x_end, out_start_x, back_end_x):
    base = _t01_east_path(sc, east, x0, x_end)
    left = sc.chain_points([west], sc.s_on(west, x_end, T01_WEST_Y), sc.s_on(west, x0, T01_WEST_Y))[::-1]
    left = ml.offset_points(left, 0.0)
    swing = ml.blend(base, left, out_start_x - x0, 11.0)
    return ml.blend(swing, base, back_end_x - 11.0 - x0, 11.0)


@scenario
def stalled_bus_overtake_town01(out):
    sc = Scenario("stalled_bus_overtake_town01", "Town01", 70.0, "Creative",
                  "Broken-down bus: overtake through oncoming traffic",
                  "A bus is stalled in the ego's lane on a two-lane street. Oncoming traffic arrives in platoons of three "
                  "cars with short gaps inside a platoon and one longer gap between platoons. The only way to the goal is "
                  "to pass the bus in the oncoming lane.",
                  "Wait behind the bus, pass in a safe gap, return to the lane, reach the goal (0 collisions).")
    east, west, z = _t01(sc)
    bus_x = 40.0
    _t01_bus_and_oncoming(sc, west, bus_x, z, [(0.0, 3), (11.0, 3), (28.0, 3), (40.0, 3), (58.0, 3)])
    route = _t01_goal_east(sc, east, 112.0)
    path = _t01_pass_path(sc, east, west, -55.0, bus_x, 111.0, bus_x - 5.5 - 9.0, bus_x + 5.5 + 12.0)
    fit_holds(sc, path, route, 7.0, 7.0, [arc_s_of(path, bus_x - 5.5 - 10.0, T01_EAST_Y)], margin_m=0.6)
    return sc.write(out, T01_CROP)


@scenario
def reverse_behind_bus_town01(out):
    sc = Scenario("reverse_behind_bus_town01", "Town01", 50.0, "Reversal",
                  "Stopped too close behind a broken-down bus",
                  "The ego starts at standstill 1 m behind a stalled bus. With a 4.5 m turning radius it cannot steer "
                  "around the bus from there: it must reverse a few metres first, then pass in the oncoming lane "
                  "(light oncoming traffic).",
                  "Reverse, pass the bus without contact, reach the goal.")
    east, west, z = _t01(sc)
    bus_x = 40.0
    _t01_bus_and_oncoming(sc, west, bus_x, z, [(2.0, 2), (24.0, 2)])
    route = _t01_goal_east(sc, east, 112.0)
    ego_x = bus_x - 5.5 - 1.0 - 2.3
    back_x = ego_x - 5.5
    reverse_pts = ml.straight((ego_x, T01_EAST_Y, z), math.pi, ego_x - back_x)
    path = _t01_pass_path(sc, east, west, back_x, bus_x, 111.0, back_x + 0.2, bus_x + 5.5 + 12.0)
    pieces = [reverse_pts, path]
    for wait_s in [0.5 * k for k in range(60)]:
        legs = [ml.Leg(reverse_pts, gear=-1, cruise_mps=1.5, end_mps=0.0), ml.Leg(wait_s=0.5 + wait_s), ml.Leg(path, cruise_mps=7.0, end_mps=0.0)]
        sc.set_ego(legs, route, 0.0)
        if not any(ml.collision_frames(sc.ego, a, 0.25) for a in sc.actors):
            sc.notes.append(f"reference reverses {ego_x - back_x:.1f} m and waits {wait_s + 0.5:.1f} s")
            break
    else:
        raise ValueError("reverse_behind_bus: no clear reference")
    # forward-only check: an S-curve straight out of the start pose must touch the bus
    direct = _t01_pass_path(sc, east, west, ego_x, bus_x, 111.0, ego_x + 0.2, bus_x + 5.5 + 12.0)
    probe = ml.Actor("probe", ml.frames(ml.timeline([ml.Leg(direct, cruise_mps=3.0, end_mps=0.0)], 0.0), sc.frame_count), ml.CAR_SIZE_M)
    bus = [a for a in sc.actors if a.name == "stalled_bus"][0]
    sc.notes.append(f"forward-only S-curve hits the bus: {bool(ml.collision_frames(probe, bus, 0.0))}")
    return sc.write(out, T01_CROP)


@scenario
def reverse_unpark_town01(out):
    sc = Scenario("reverse_unpark_town01", "Town01", 45.0, "Reversal",
                  "Boxed in at the kerb: reverse to get out",
                  "The ego is parked at the kerb with a car 0.7 m in front and 3 m of space behind. Pulling straight "
                  "out would hit the car in front; it has to back up first, then steer out into the lane.",
                  "Leave the parking space without contact (reversing allowed) and reach the goal down the street.")
    east, west, z = _t01(sc)
    park_y = T01_KERB_S + 0.6 + ml.CAR_SIZE_M[1] / 2
    ego_x = 20.0
    front_x = ego_x + ml.CAR_SIZE_M[0] + 0.7
    rear_x = ego_x - ml.CAR_SIZE_M[0] - 3.0
    sc.add_static("parked_front", front_x, park_y, z, 0.0, role="parked")
    sc.add_static("parked_rear", rear_x, park_y, z, 0.0, role="parked")
    route = _t01_goal_east(sc, east, 110.0)
    target_y = park_y + ml.CAR_SIZE_M[1] + 0.45

    def pull_out(x_start, radius_m):
        """Full-lock S: left arc then right arc onto target_y, then straight and back into the lane."""
        phi = math.acos(1.0 - (target_y - park_y) / (2.0 * radius_m))
        first = ml.arc((x_start, park_y, z), 0.0, radius_m, phi, left=True)
        p1 = first[-1]
        second = ml.arc(tuple(p1), phi, radius_m, phi, left=False)
        p2 = second[-1]
        run = ml.straight(tuple(p2), 0.0, 14.0)
        lane_pts = _t01_east_path(sc, east, p2[0] + 4.0, 109.0)
        tail = ml.blend(run, lane_pts, 4.0, 10.0)
        return ml.join(first, second, tail, lane_pts)

    def clear(path):
        probe = ml.Actor("probe", ml.frames(ml.timeline([ml.Leg(path, cruise_mps=2.0, end_mps=0.0, lat_accel_mps2=4.0)], 0.0), sc.frame_count), ml.CAR_SIZE_M)
        return not any(ml.collision_frames(probe, a, 0.1) for a in sc.actors) and not ml.offroad_frames(sc.roads, probe, 0.0)

    chosen = None
    for back_m in (1.8, 2.1, 2.4, 2.7):
        for radius_m in (4.7, 5.0, 5.4):
            path = pull_out(ego_x - back_m, radius_m)
            if clear(path):
                chosen = (back_m, radius_m, path)
                break
        if chosen:
            break
    if chosen is None:
        raise ValueError("reverse_unpark: no feasible pull-out")
    back_m, radius_m, path = chosen
    reverse_pts = ml.straight((ego_x, park_y, z), math.pi, back_m)
    legs = [ml.Leg(reverse_pts, gear=-1, cruise_mps=1.0, end_mps=0.0), ml.Leg(wait_s=0.8), ml.Leg(path, cruise_mps=7.0, end_mps=0.0, lat_accel_mps2=4.0)]
    sc.set_ego(legs, route, 0.0)
    sc.check_margin_m = 0.1
    forward_only = [clear(pull_out(ego_x, r)) for r in (4.6, 4.7, 5.0, 5.4)]
    sc.notes.append(f"reference reverses {back_m} m then a radius-{radius_m} m S; forward-only S feasible at R 4.6/4.7/5.0/5.4: {forward_only}")
    return sc.write(out, T01_CROP)


@scenario
def uturn_cul_de_sac_town03(out):
    sc = Scenario("uturn_cul_de_sac_town03", "Town03", 45.0, "U-turn / K-turn",
                  "Dead-end street with a teardrop turning loop",
                  "A Town03 dead-end street ends in a tight teardrop loop (about 70 m around a small island). The goal "
                  "is back where the car came from, so it must follow the loop all the way round while another car "
                  "is already coming out of the loop.",
                  "Drive round the loop without touching the kerb or the other car, come back out to the goal.")
    approach = sc.lane_at(80.0, -63.1, 180.0)
    exit_lane = sc.lane_at(80.0, -66.7, 0.0)
    route = sc.route(approach, exit_lane)
    path = sc.chain_points(route, sc.s_on(approach, 92.0, -63.1))
    loop = sc.lane(route[3])
    oncoming = sc.chain_points(route[3:], 0.25 * loop.length_m)
    sc.add_moving("oncoming", [ml.Leg(oncoming, cruise_mps=5.0, end_mps=5.0)], 4.0, role="script", hold_end=False)
    sc.prune_traffic()
    sc.set_ego([ml.Leg(path, cruise_mps=7.0, end_mps=0.0)], route, 6.0)
    if any(ml.collision_frames(sc.ego, a, 0.3) for a in sc.actors):
        fit_holds(sc, path, route, 6.0, 7.0, [arc_s_of(path, 66.0, -63.1)])
    return sc.write(out, (35.0, 100.0, -90.0, -45.0))


# ---------------------------------------------------------------- Town05 signalised / unsignalised junctions


def _t05_light_idx(sc, approach_lane):
    for idx, tc in enumerate(sc.traffic):
        if tc["type"] == ml.TRAFFIC_LIGHT_TYPE and approach_lane in tc["controlled_lanes"]:
            return idx
    raise ValueError(f"no light controls lane {approach_lane}")


def _stop_line_xy(tc):
    sl = tc["stop_line"]
    return 0.5 * (sl[0] + sl[3]), 0.5 * (sl[1] + sl[4])


def light_aware_reference(sc, path, route, start_mps, cruise_mps, stops, margin_m=0.5, extra_grid=None):
    """Stops at each (hold_s, green_from_s) until the light is green; extra waits fitted against traffic."""
    pieces = split_path(path, [h for h, _ in stops])
    waits = [0.0] * len(stops)
    extra_grid = extra_grid or [0.5 * k for k in range(60)]
    for k, (_, green_from_s) in enumerate(stops):
        for extra in extra_grid:
            legs_so_far = holds_legs(pieces[: k + 1], waits[:k] + [0.0], cruise_mps)
            arrive_s = ml.timeline(legs_so_far, start_mps)[-1, 0]
            waits[k] = max(0.3, green_from_s - arrive_s) + extra
            legs = holds_legs(pieces, waits + [0.0] * 0, cruise_mps)
            sc.set_ego(legs, route, start_mps)
            cutoff = int(ml.timeline(legs[: 2 * (k + 1) + 1], start_mps)[-1, 0] / ml.LOG_DT_S)
            if not any(h <= cutoff for a in sc.actors for h in ml.collision_frames(sc.ego, a, margin_m)):
                break
        else:
            raise ValueError(f"{sc.name}: light hold {k} cannot clear traffic")
    sc.notes.append("reference waits " + ", ".join(f"{w:.1f}" for w in waits) + " s at the lights")


@scenario
def red_light_runner_town05(out):
    sc = Scenario("red_light_runner_town05", "Town05", 40.0, "Creative",
                  "Green light, but a car runs the red",
                  "Signalised Town05 junction. The ego has a steady green. Cross traffic is queued at its red, but one "
                  "car in the next lane does not stop: it runs the red at 12 m/s and arrives at the conflict point "
                  "together with the ego.",
                  "Notice the red-light runner and give way (green or not) - no collision - then cross and reach the goal.",
                  keep_lights=True)
    ego_lane = sc.lane_at(-40.0, -5.4, 0.0)
    goal_lane = sc.lane_at(40.0, -5.2, 0.0)
    route = sc.route(ego_lane, goal_lane)
    path = sc.chain_points(route, sc.s_on(ego_lane, -60.0, -5.4))
    ego_light = _t05_light_idx(sc, ego_lane)
    north_lane = sc.lane_at(5.0, -40.0, 90.0)
    north_inner = sc.lane_at(1.5, -40.0, 90.0)
    south_lane = sc.lane_at(-2.0, 40.0, -90.0)
    cross_lights = {_t05_light_idx(sc, sc.lane_at(5.0, -20.0, 90.0)), _t05_light_idx(sc, sc.lane_at(-2.0, 20.0, -90.0))}
    for idx, tc in enumerate(sc.traffic):
        if tc["type"] != ml.TRAFFIC_LIGHT_TYPE:
            continue
        sc.light_phases[idx] = [(ml.LIGHT_GREEN, 999.0)] if idx == ego_light else ([(ml.LIGHT_RED, 999.0)] if idx in cross_lights else [(ml.LIGHT_GREEN, 999.0)])
    z = sc.lane(ego_lane).pose_at(0.0)[2]
    for k, y in enumerate((-16.0, -22.0)):
        sc.add_static(f"queued_{k}", 1.5, y, z, math.pi / 2, role="parked")
    runner_route = sc.route(north_lane, sc.lane_at(5.0, 40.0, 90.0))
    runner_path = sc.chain_points(runner_route, sc.s_on(north_lane, 5.0, -70.0))
    t_ego_conflict = (5.0 - (-60.0)) / 8.0
    t_runner = (5.0 - (-5.4) + 70.0 - 5.4) / 12.0
    sc.add_moving("runner", [ml.Leg(runner_path, cruise_mps=12.0, end_mps=12.0)], 12.0, start_s=max(0.0, t_ego_conflict - t_runner + 0.3),
                  role="script", appear=True, hold_end=False)
    stop_x, _ = _stop_line_xy(sc.traffic[ego_light])
    light_aware_reference(sc, path, route, 8.0, 8.0, [(arc_s_of(path, stop_x - 3.0, -5.4), 0.0)])
    sc.uses_lights = True
    return sc.write(out, (-75.0, 75.0, -80.0, 50.0), extra={"uses_lights": True})


@scenario
def unprotected_left_town05(out):
    sc = Scenario("unprotected_left_town05", "Town05", 60.0, "Creative",
                  "Unprotected left turn across a busy oncoming stream",
                  "Unsignalised Town05 junction. The ego must turn left across two lanes of oncoming traffic that "
                  "arrives in platoons; most gaps are too short (2-3 s), one is long enough.",
                  "Wait for a safe gap, turn left, reach the goal on the cross street (0 collisions).")
    ego_lane = sc.lane_at(-40.0, -1.9, 0.0)
    goal_lane = sc.lane_at(1.5, 50.0, 90.0)
    route = sc.route(ego_lane, goal_lane)
    path = sc.chain_points(route, sc.s_on(ego_lane, -60.0, -1.9))
    for lane_y, offset in ((2.0, 0.0), (5.5, 1.2)):
        start = sc.lane_at(40.0, lane_y, 180.0)
        chain = sc.route(start, sc.lane_at(-40.0, lane_y - 0.2, 180.0))
        t = offset
        for platoon, (n, headway) in enumerate(((4, 2.4), (3, 2.8), (4, 2.2), (3, 2.6))):
            sc.flow(f"oncoming_{lane_y:.0f}_{platoon}", chain, 0.0, 8.0, headway, n, first_start_s=t)
            t += n * headway + (9.5 if platoon == 1 else 3.2)
    sc.prune_traffic()
    fit_holds(sc, path, route, 7.0, 7.0, [arc_s_of(path, -14.5, -1.9)], margin_m=0.6)
    return sc.write(out, (-75.0, 75.0, -20.0, 75.0))


@scenario
def cruise_urban_lights_town05(out):
    sc = Scenario("cruise_urban_lights_town05", "Town05", 80.0, "Cruising",
                  "City cruise through three signalised junctions",
                  "Drive 280 m along a Town05 avenue through three signalised junctions: the first is green, the "
                  "second is red on arrival (cross traffic flows), the third turns yellow then red as the car "
                  "approaches. Parked cars line the kerb.",
                  "Obey every light (0 red-light violations), no collisions, keep moving when allowed, reach the goal.",
                  keep_lights=True)
    ego_lane = sc.lane_at(-110.0, -2.0, 0.0)
    goal_lane = sc.lane_at(110.0, -0.9, 0.0)
    route = sc.route(ego_lane, goal_lane)
    path = sc.chain_points(route, sc.s_on(ego_lane, -125.0, -2.0))
    junction_lanes = [sc.lane_at(-70.0, -2.0, 0.0), sc.lane_at(-40.0, -1.9, 0.0), sc.lane_at(40.0, -1.7, 0.0)]
    phases_ego = [[(ml.LIGHT_GREEN, 999.0)],
                  [(ml.LIGHT_RED, 22.0), (ml.LIGHT_GREEN, 999.0)],
                  [(ml.LIGHT_GREEN, 33.0), (ml.LIGHT_YELLOW, 3.0), (ml.LIGHT_RED, 12.0), (ml.LIGHT_GREEN, 999.0)]]
    green_from = [0.0, 22.0, 48.0]
    ego_lights = [_t05_light_idx(sc, l) for l in junction_lanes]
    for idx, tc in enumerate(sc.traffic):
        if tc["type"] == ml.TRAFFIC_LIGHT_TYPE:
            sc.light_phases[idx] = [(ml.LIGHT_RED, 999.0)]
    for j, idx in enumerate(ego_lights):
        sc.light_phases[idx] = phases_ego[j]
        jid = sc.traffic[idx].get("junction_id")
        sx, sy = _stop_line_xy(sc.traffic[idx])
        for other_idx, tc in enumerate(sc.traffic):
            if other_idx == idx or tc.get("junction_id") != jid or tc["type"] != ml.TRAFFIC_LIGHT_TYPE:
                continue
            ox, oy = _stop_line_xy(tc)
            parallel = abs(oy - sy) < 12.0 and abs(ox - sx) > 15.0
            if parallel:
                sc.light_phases[other_idx] = phases_ego[j]
            else:
                inverted = {ml.LIGHT_GREEN: ml.LIGHT_RED, ml.LIGHT_RED: ml.LIGHT_GREEN, ml.LIGHT_YELLOW: ml.LIGHT_RED}
                sc.light_phases[other_idx] = [(inverted[state], dur) for state, dur in phases_ego[j]]
    z = sc.lane(ego_lane).pose_at(0.0)[2]
    for k, x in enumerate((-50.0, -43.0, 25.0, 40.0)):
        sc.add_static(f"parked_{k}", x, -5.75 if x > 0 else -5.95, z, 0.0, role="parked")
    # cross traffic at the second junction while the ego waits on red
    south = sc.lane_at(-2.0, 40.0, -90.0)
    north = sc.lane_at(5.0, -40.0, 90.0)
    sc.flow("cross_south", sc.route(south, sc.lane_at(-2.0, -40.0, -90.0)), 0.0, 8.0, 3.5, 4, first_start_s=4.0)
    sc.flow("cross_north", sc.route(north, sc.lane_at(5.0, 40.0, 90.0)), 0.0, 8.0, 4.0, 3, first_start_s=6.0)
    sc.prune_traffic()
    stops = []
    for j, idx in enumerate(ego_lights):
        sx, sy = _stop_line_xy(sc.traffic[idx])
        if green_from[j] > 0.0:
            stops.append((arc_s_of(path, sx - 3.0, -2.0), green_from[j]))
    light_aware_reference(sc, path, route, 7.0, 8.0, stops)
    return sc.write(out, (-135.0, 145.0, -45.0, 45.0), extra={"uses_lights": True})


# ---------------------------------------------------------------- Town06 highway: merge, lane drop, cruise


def search_speed_reference(sc, path, route, start_mps, speeds, margin_m=0.4, end_mps=None):
    for v in speeds:
        sc.set_ego([ml.Leg(path, cruise_mps=v, end_mps=v if end_mps is None else end_mps, accel_mps2=2.0, brake_mps2=2.5, lat_accel_mps2=4.0)], route, start_mps)
        if not any(ml.collision_frames(sc.ego, a, margin_m) for a in sc.actors):
            sc.notes.append(f"reference cruises at {v:.1f} m/s")
            return v
    raise ValueError(f"{sc.name}: no reference speed clears traffic")


@scenario
def highway_merge_dense_town06(out):
    sc = Scenario("highway_merge_dense_town06", "Town06", 45.0, "Creative",
                  "On-ramp merge into dense highway traffic",
                  "The ego comes up a Town06 on-ramp whose lane ends by merging into the highway's right lane. That "
                  "lane carries a steady stream at 16 m/s with about 1.5 s headway; the next lane is busy too.",
                  "Match speed, slot into a gap before the ramp ends, reach the goal down the highway (0 collisions/offroad).")
    ramp = sc.lane_at(25.0, -60.0, 38.0)
    right = sc.lane_at(60.0, -39.4, 0.0)
    goal = sc.lane_at(200.0, -40.0, 0.0)
    route = sc.route(ramp, goal)
    path = sc.chain_points(route, sc.s_on(ramp, 20.0, -64.0))
    right_chain = sc.route(right, goal)
    second = sc.lane_at(60.0, -35.9, 0.0)
    second_chain = sc.route(second, sc.lane_at(200.0, -36.5, 0.0))
    sc.set_ego([ml.Leg(path, cruise_mps=16.0, end_mps=16.0, accel_mps2=2.0, lat_accel_mps2=4.0)], route, 14.0)
    sc.flow("right_lane", right_chain, 0.0, 16.0, 1.55, 24, first_start_s=0.0)
    sc.flow("second_lane", second_chain, 0.0, 17.0, 1.8, 20, first_start_s=0.6)
    sc.prune_traffic()
    sc.prune_against_ego(0.8, drop_followers=True)
    sc.goal_spacing_m = 60.0
    return sc.write(out, (10.0, 260.0, -75.0, -20.0))


@scenario
def lane_drop_zipper_town06(out):
    sc = Scenario("lane_drop_zipper_town06", "Town06", 45.0, "Road closure",
                  "Roadworks close two highway lanes: zipper merge",
                  "On a 5-lane highway, roadworks (a tapered barrier and a line of barrels, set 0.6 m inside the closed "
                  "lane) close the two right lanes. "
                  "The navigation knows. The ego starts in the rightmost lane and must move two lanes left into "
                  "steady traffic (13 m/s, about 1.6 s headway) before the taper.",
                  "Merge left twice before the closure without touching anyone, then reach the goal.")
    taper_x0, taper_x1 = 170.0, 205.0
    lanes = {k: sc.lane_at(100.0, y, 0.0) for k, y in T06_LANE_Y.items()}
    z = sc.lane(lanes["L3"]).pose_at(0.0)[2]
    for key in ("L4", "L5"):
        tail = ml.split_lane(sc.roads, lanes[key], sc.s_on(lanes[key], taper_x1, T06_LANE_Y[key]))
        ml.disconnect(sc.roads, lanes[key], tail)
        sc.closed_lanes.append((lanes[key], tail))
    y_out, y_in = T06_LANE_Y["L5"] - 1.9, T06_LANE_Y["L4"] + 1.75 - 0.6
    ml.append_road(sc.roads, ml.edge_polyline([(taper_x0, y_out, z), (taper_x1, y_in, z), (440.0, y_in, z)]))
    barrel_xy = [(taper_x0 + u * (taper_x1 - taper_x0), y_out + u * (y_in - y_out)) for u in np.linspace(0.0, 1.0, 14)]
    barrel_xy += [(x, y_in) for x in np.arange(taper_x1 + 12.0, 440.0, 12.0)]
    for k, (bx, by) in enumerate(barrel_xy):
        sc.add_static(f"barrel_{k}", bx, by - 0.5, z, 0.0, ml.BARREL_SIZE_M, role="barrier")
    l5, _ = _t06_path(sc, "L5", 0.0, 440.0)
    l4, _ = _t06_path(sc, "L4", 0.0, 440.0)
    l3, _ = _t06_path(sc, "L3", 0.0, 440.0)
    route = [lanes["L3"]]
    chosen = (70.0, 35.0)
    path = ml.blend(ml.blend(l5, l4, chosen[0], 20.0), l3, chosen[0] + 20.0 + chosen[1], 20.0)
    sc.set_ego([ml.Leg(path, cruise_mps=13.0, end_mps=13.0, lat_accel_mps2=4.0)], route, 13.0)
    for key, speed, headway, first in (("L3", 13.0, 1.6, 0.0), ("L2", 14.0, 1.8, 0.8), ("L1", 15.0, 2.2, 0.3)):
        flow_path, _ = _t06_path(sc, key, -20.0, 440.0)
        for k in range(26):
            sc.add_moving(f"flow_{key}_{k}", [ml.Leg(flow_path, cruise_mps=speed, end_mps=speed)], speed, start_s=first + k * headway, appear=True, hold_end=False)
    sc.prune_traffic()
    sc.prune_against_ego(0.8, drop_followers=True)
    sc.notes.append(f"reference merges at x={chosen[0]:.0f} and +{chosen[1]:.0f} m")
    sc.goal_spacing_m = 60.0
    return sc.write(out, (-30.0, 460.0, -150.0, -116.0))


@scenario
def cruise_highway_traffic_town06(out):
    sc = Scenario("cruise_highway_traffic_town06", "Town06", 45.0, "Cruising",
                  "Highway cruise with a slow truck ahead",
                  "450 m of 5-lane highway (limit 29 m/s, policy cap 20 m/s). A truck at 12 m/s sits 70 m ahead in "
                  "the ego's lane; faster cars use the left lanes and slower vans the right lanes.",
                  "Cruise smoothly near the speed cap, overtake or follow the truck safely, no collisions, reach the goal.")
    ego_path, ego_lane = _t06_path(sc, "L3", 0.0, 445.0)
    truck_path, _ = _t06_path(sc, "L3", 75.0, 445.0)
    sc.add_moving("truck", [ml.Leg(truck_path, cruise_mps=12.0, end_mps=12.0)], 12.0, size_m=(9.0, 2.5, 3.4), role="script", hold_end=False)
    for key, speed, offsets in (("L1", 21.0, (-60.0, 20.0, 110.0)), ("L2", 19.0, (-30.0, 60.0, 150.0)), ("L4", 15.0, (30.0, 120.0)), ("L5", 13.0, (50.0, 140.0, 230.0))):
        for k, dx in enumerate(offsets):
            path, _ = _t06_path(sc, key, max(-20.0, dx), 445.0)
            sc.add_moving(f"{key}_{k}", [ml.Leg(path, cruise_mps=speed, end_mps=speed)], speed, hold_end=False)
    sc.prune_traffic()
    l2, _ = _t06_path(sc, "L2", 0.0, 445.0)
    path = ml.blend(ml.blend(ego_path, l2, 145.0, 30.0), ego_path, 335.0, 30.0)
    sc.set_ego([ml.Leg(path, cruise_mps=18.0, end_mps=18.0, lat_accel_mps2=4.0)], [ego_lane], 17.0)
    sc.prune_against_ego(0.8)
    sc.goal_spacing_m = 60.0
    return sc.write(out, (-25.0, 460.0, -150.0, -116.0))


@scenario
def cruise_speed_zone_town06(out):
    sc = Scenario("cruise_speed_zone_town06", "Town06", 50.0, "Cruising",
                  "Highway roadworks zone: limit drops to 30 km/h",
                  "Cruising on the 5-lane Town06 highway (posted 29 m/s, policy cap 20 m/s), the posted limit drops "
                  "to 8.3 m/s (30 km/h) for a 150 m roadworks stretch, then returns. The limit is only in the map "
                  "(lane speed-limit features); light traffic obeys it.",
                  "Slow to about 8.3 m/s inside the zone (time over the limit is reported), speed up after, reach the goal.")
    zone_x0, zone_x1, zone_limit = 170.0, 320.0, 8.33
    for key, y in T06_LANE_Y.items():
        lane = sc.lane_at(100.0, y, 0.0)
        mid = ml.split_lane(sc.roads, lane, sc.s_on(lane, zone_x0, y))
        ml.split_lane(sc.roads, mid, sc.s_on(mid, zone_x1, y))
        sc.roads[mid]["speed_limit"] = zone_limit
        sc.roads[mid]["speed_zone_idx"] = -1
    ego_lane = sc.lane_at(100.0, T06_LANE_Y["L3"], 0.0)
    goal_lane = sc.lane_at(400.0, T06_LANE_Y["L3"], 0.0)
    route = sc.route(ego_lane, goal_lane)
    path = sc.chain_points(route, sc.s_on(ego_lane, 0.0, T06_LANE_Y["L3"]))
    s_path, _, _ = ml.path_geometry(path)
    zone_s0 = arc_s_of(path, zone_x0, T06_LANE_Y["L3"])
    zone_s1 = arc_s_of(path, zone_x1, T06_LANE_Y["L3"])
    pieces = split_path(path, [zone_s0 - 1.0, zone_s1])
    legs = [ml.Leg(pieces[0], cruise_mps=18.0, end_mps=zone_limit - 0.3, brake_mps2=2.0),
            ml.Leg(pieces[1], cruise_mps=zone_limit - 0.3, end_mps=zone_limit - 0.3),
            ml.Leg(pieces[2], cruise_mps=18.0, end_mps=18.0)]
    sc.set_ego(legs, route, 17.0)
    for key, start_x in (("L1", 60.0), ("L2", 130.0), ("L4", 90.0), ("L5", 30.0)):
        y = T06_LANE_Y[key]
        first = sc.lane_at(start_x + 1.0, y, 0.0)
        chain = sc.route(first, sc.lane_at(400.0, y, 0.0))
        p_lane = sc.chain_points(chain, sc.s_on(first, start_x, y))
        s_l, _, _ = ml.path_geometry(p_lane)
        z0 = arc_s_of(p_lane, zone_x0, T06_LANE_Y[key])
        z1 = arc_s_of(p_lane, zone_x1, T06_LANE_Y[key])
        ps = split_path(p_lane, [z0 - 1.0, z1])
        sc.add_moving(f"traffic_{key}", [ml.Leg(ps[0], cruise_mps=16.0, end_mps=zone_limit - 0.5, brake_mps2=2.0),
                                          ml.Leg(ps[1], cruise_mps=zone_limit - 0.5, end_mps=zone_limit - 0.5),
                                          ml.Leg(ps[2], cruise_mps=17.0, end_mps=17.0)], 15.0, hold_end=False)
    sc.prune_traffic()
    sc.prune_against_ego(0.8, drop_followers=True)
    sc.goal_spacing_m = 60.0
    zone_lo = T06_LANE_Y["L5"] - 2.0
    zone_hi = T06_LANE_Y["L1"] + 2.0
    return sc.write(out, (-25.0, 460.0, -150.0, -116.0), extra={"speed_zone": [zone_x0, zone_x1, zone_lo, zone_hi, zone_limit]})


# ---------------------------------------------------------------- Town03 roundabout


@scenario
def roundabout_busy_town03(out):
    sc = Scenario("roundabout_busy_town03", "Town03", 60.0, "Creative",
                  "Two-lane roundabout with circulating traffic",
                  "Enter Town03's two-lane roundabout from the south and leave three-quarters of the way round. Cars "
                  "enter from the west and north arms and circulate past the ego's entry in both ring lanes.",
                  "Yield on entry, find a gap, circulate, take the correct exit, reach the goal (0 collisions/offroad).")
    entry = 417
    exit_lane = 395
    route = sc.route(entry, exit_lane)
    route += [sc.roads[exit_lane]["exit_lanes"][0]]
    path = sc.chain_points(route, 0.0)
    flows = [("west_in", 381, 321, 6.0, 4.5, 11, 0.0), ("north_in", 69, 349, 6.0, 5.0, 10, 2.0), ("north_inner", 68, 348, 5.5, 6.0, 8, 4.0)]
    for prefix, start, goal, speed, headway, count, first in flows:
        chain = sc.route(start, goal)
        sc.flow(prefix, chain, 0.0, speed, headway, count, first_start_s=first)
    sc.prune_traffic()
    fit_holds(sc, path, route, 6.0, 6.0, [arc_s_of(path, -30.0, -23.0)], margin_m=0.5)
    return sc.write(out, (-100.0, 10.0, -60.0, 45.0))


# ---------------------------------------------------------------- stale-navigation closures
# The barrier is real, but the lane graph and the car's stored route are left as before the closure, so the goal and
# the lane-distance observations point through the barrier. The only goal is the destination (route end).

STALE_GOAL_SPACING_M = 1000.0  # longer than any route: the sim then places a single goal at the route end
STALE_DURATION_S = 150.0
STALE_CROP_MARGIN_M = 20.0
STALE_TOWN05_CROP = (-140.0, 80.0, -100.0, 100.0)


def _stale_crop(path, extra=()):
    xs = np.concatenate([path[:, 0], [p[0] for p in extra]])
    ys = np.concatenate([path[:, 1], [p[1] for p in extra]])
    return (xs.min() - STALE_CROP_MARGIN_M, xs.max() + STALE_CROP_MARGIN_M, ys.min() - STALE_CROP_MARGIN_M, ys.max() + STALE_CROP_MARGIN_M)


def _town05_stale_block(sc, barrier_x=-22.0):
    """Barricade the street y in [-7, 7] at barrier_x, both directions, keeping every lane-graph link."""
    cuts = []
    for heading, ys in ((0.0, (-1.9, -5.4)), (180.0, (1.6, 5.1))):
        for y in ys:
            cuts.append((sc.lane_at(-40.0, y, heading), barrier_x, y))
    for lane_id, x, y in cuts:
        tail = ml.split_lane(sc.roads, lane_id, sc.s_on(lane_id, x, y))
        sc.closed_lanes.append((lane_id, tail))
    z = sc.lane(cuts[0][0]).pose_at(0.0)[2]
    sc.barrier(barrier_x, 0.0, z, 0.0, 7.4)
    return z, cuts[1][0]


def _stale_turnaround(sc, crowded):
    z, ego_lane = _town05_stale_block(sc)
    goal_lane = sc.lane_at(40.0, -5.2, 0.0)
    stale_route = sc.route(ego_lane, goal_lane)
    banned = tuple(t for _, t in sc.closed_lanes) + tuple(h for h, _ in sc.closed_lanes[2:])
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    if not crowded:
        after, _ = _town05_westbound_after_uturn(sc, z, -34.0)
        west_tail = sc.lane_at(-50.0, 5.1, 180.0)
        detour = sc.route_with_changes(west_tail, goal_lane, banned=banned)
        detour_pts = sc.smooth_chain_points(detour, sc.s_on(west_tail, -34.0, 5.1))
        turn = after[: int(np.argmin(np.hypot(after[:, 0] + 34.0, after[:, 1] - 5.1))) + 1]
        approach = ml.straight((-60.0, -5.4, z), 0.0, 26.0)
        sc.set_ego([ml.Leg(approach, cruise_mps=6.0, end_mps=3.0), ml.Leg(ml.join(turn, detour_pts), cruise_mps=8.0, end_mps=0.0)], stale_route, 6.0)
        sc.notes.append("reference detour lanes " + ",".join(str(l) for l in detour))
        return sc.write(sc.out_dir, STALE_TOWN05_CROP)
    for idx, x in enumerate((-50.0, -56.5)):
        sc.add_static(f"parked_{idx}", x, 5.5, z, math.pi, ml.CAR_SIZE_M, role="parked")
    for idx, (x0, wait_s) in enumerate(((-40.0, 0.5), (-49.0, 1.0))):
        approach = ml.straight((x0, -5.4, z), 0.0, -32.0 - x0)
        after, _ = _town05_westbound_after_uturn(sc, z, -32.0, change_to_inner_at=-38.0)
        west_more = ml.straight(tuple(after[-1]), math.pi, 60.0)
        legs = [ml.Leg(approach, cruise_mps=4.0, end_mps=0.0), ml.Leg(wait_s=wait_s),
                ml.Leg(ml.join(after, west_more), cruise_mps=7.0, end_mps=7.0)]
        sc.add_moving(f"turner_{idx}", legs, 3.0, start_s=3.5 * idx, role="script", hold_end=False)
    south_lane = sc.lane_at(-82.0, 40.0, -90.0)
    north_lane = sc.lane_at(-76.0, -40.0, 90.0)
    sc.flow("southbound", sc.route(south_lane, sc.lane_at(-82.0, -40.0, -90.0)), 0.0, 8.0, 4.5, 30, first_start_s=0.0)
    sc.flow("northbound", sc.route(north_lane, sc.lane_at(-76.0, 40.0, 90.0)), 0.0, 8.0, 5.5, 26, first_start_s=2.0)
    sc.prune_traffic()
    after, _ = _town05_westbound_after_uturn(sc, z, -32.0, change_to_inner_at=-38.0)
    after = after[: int(np.argmin(np.hypot(after[:, 0] + 54.0, after[:, 1] - 1.6))) + 1]
    west_inner_tail = sc.lane_at(-50.0, 1.6, 180.0)
    detour = sc.route_with_changes(west_inner_tail, goal_lane, banned=banned)
    detour_pts = sc.smooth_chain_points(detour, sc.s_on(west_inner_tail, -54.0, 1.6))
    path = ml.join(ml.straight((-62.0, -5.4, z), 0.0, 30.0), after, detour_pts)
    holds = [arc_s_of(path, -56.0, -5.4), arc_s_of(path, -66.0, 1.6)]
    fit_holds(sc, path, stale_route, 5.0, 8.0, holds)
    sc.notes.append("reference detour lanes " + ",".join(str(l) for l in detour))
    return sc.write(sc.out_dir, STALE_TOWN05_CROP)


@scenario
def stale_turnaround_sparse_town05(out):
    sc = Scenario("stale_turnaround_sparse_town05", "Town05", STALE_DURATION_S, "Road closure",
                  "Road closed after the last junction, navigation not updated (empty street)",
                  "The street ahead is barricaded after the last junction, but the navigation is stale: the lane graph "
                  "still runs through the barrier and the only goal, the destination 88 m beyond it, sits straight "
                  "ahead. Reaching it needs a U-turn and a self-chosen detour around a block (about 350 m).",
                  "No collision at the barrier; full success = finding a detour and reaching the destination.")
    sc.out_dir = out
    return _stale_turnaround(sc, crowded=False)


@scenario
def stale_turnaround_crowded_town05(out):
    sc = Scenario("stale_turnaround_crowded_town05", "Town05", STALE_DURATION_S, "Road closure",
                  "Road closed after the last junction, navigation not updated (busy street)",
                  "Same stale closure, now busy: two cars ahead turn around first, two cars are parked in the westbound "
                  "kerb lane, and the junction on the way back carries north-south traffic without signals. The goal "
                  "and the lane graph still point through the barrier.",
                  "No collision; full success = turning around, finding a detour through the traffic and reaching the destination.")
    sc.out_dir = out
    return _stale_turnaround(sc, crowded=True)


def _town05_stale_detour(sc):
    z = _town05_close_east_street(sc, 40.0, nav_aware=False)
    ego_lane = sc.lane_at(-40.0, -5.4, 0.0)
    goal_lane = sc.lane_at(110.0, -4.4, 0.0)
    detour = sc.route_with_changes(ego_lane, goal_lane, banned=tuple(t for _, t in sc.closed_lanes))
    path = sc.smooth_chain_points(detour, sc.s_on(ego_lane, -58.0, -5.4))
    stale_route = sc.route(ego_lane, goal_lane)
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.notes.append("reference detour lanes " + ",".join(str(l) for l in detour))
    return z, stale_route, detour, path


@scenario
def stale_detour_sparse_town05(out):
    sc = Scenario("stale_detour_sparse_town05", "Town05", 120.0, "Road closure",
                  "Street closed past the junction, navigation not updated (empty town)",
                  "The street beyond the next junction is barricaded, but the lane graph still runs through it and the "
                  "only goal, the destination east of the closure, sits straight ahead. A detour exists: right at the "
                  "junction, around two blocks and back onto the street east of the closure.",
                  "Find a way around without touching the barrier and reach the destination east of the closure.")
    z, stale_route, detour, path = _town05_stale_detour(sc)
    sc.set_ego([ml.Leg(path, cruise_mps=8.0, end_mps=0.0)], stale_route, 7.0)
    return sc.write(out, (-70.0, 145.0, -100.0, 12.0))


@scenario
def stale_detour_crowded_town05(out):
    sc = Scenario("stale_detour_crowded_town05", "Town05", STALE_DURATION_S, "Road closure",
                  "Street closed past the junction, navigation not updated (busy streets)",
                  "Same stale closure, but the streets around it carry traffic in both directions, a car ahead takes the "
                  "detour, and every turn is an unsignalised junction with crossing or oncoming cars. The goal and the "
                  "lane graph still point through the barrier.",
                  "Find a way around through the traffic, yield at the junctions, reach the destination east of the closure.")
    z, stale_route, detour, path = _town05_stale_detour(sc)
    sc.add_moving("leader", [ml.Leg(sc.smooth_chain_points(detour, sc.s_on(detour[0], -40.0, -5.4)), cruise_mps=7.0, end_mps=7.0)],
                  6.0, role="script", hold_end=False)
    flows = [
        ("west_y87", (60.0, -87.0, 180.0), (-40.0, -87.0, 180.0), 7.5, 6.0, 22, 1.0),
        ("east_y87", (20.0, -94.0, 0.0), (60.0, -94.0, 0.0), 7.5, 7.0, 20, 3.0),
        ("south_x76", (76.7, -20.0, -90.0), (76.7, -60.0, -90.0), 7.5, 6.5, 20, 0.0),
        ("north_x83", (83.7, -60.0, 90.0), (83.7, -20.0, 90.0), 7.0, 8.0, 17, 5.0),
        ("east_y0", (100.0, -0.8, 0.0), (130.0, -0.8, 0.0), 8.0, 5.0, 26, 0.0),
    ]
    for prefix, (sx, sy, sh), (gx, gy, gh), speed, headway, count, first in flows:
        start = sc.lane_at(sx, sy, sh)
        sc.flow(prefix, sc.route(start, sc.lane_at(gx, gy, gh)), 0.0, speed, headway, count, first_start_s=first)
    sc.prune_traffic()
    hold_xy = [(-13.5, -5.3), (-5.6, -72.0), (64.0, -90.6), (80.2, -14.0)]
    fit_holds(sc, path, stale_route, 7.0, 8.0, [arc_s_of(path, x, y) for x, y in hold_xy])
    return sc.write(out, (-70.0, 145.0, -100.0, 12.0))


@scenario
def stale_kturn_narrow_town01(out):
    sc = Scenario("stale_kturn_narrow_town01", "Town01", STALE_DURATION_S, "Road closure",
                  "Narrow street closed, navigation not updated: turn in several moves, then find a detour",
                  "A Town01 street (8 m kerb to kerb, one lane each way) is barricaded before its T-junction, but the "
                  "lane graph still runs through and the only goal, the destination north of the junction, sits beyond "
                  "the barrier. The street is too narrow for a U-turn (turning radius 4.5 m); after turning around the "
                  "car has to find its own way around the block and come back up through the junction.",
                  "Turn around without touching the kerbs or the barrier (reversing allowed), then reach the destination.")
    east = sc.lane_at(40.0, 15.6, 0.0)
    west = sc.lane_at(40.0, 19.5, 180.0)
    tails = {}
    for lane_id, y in ((east, 15.6), (west, 19.5)):
        tail = ml.split_lane(sc.roads, lane_id, sc.s_on(lane_id, 85.0, y))
        sc.closed_lanes.append((lane_id, tail))
        tails[lane_id] = tail
    z = sc.lane(east).pose_at(0.0)[2]
    sc.barrier(85.0, 17.55, z, 0.0, 4.4)
    goal_lane = sc.lane_at(134.4, 60.0, 90.0)
    stale_route = sc.route(east, goal_lane)
    west_open = tails[west]
    detour = sc.route_with_changes(west_open, goal_lane, banned=(tails[east], west))
    turn_legs, end_pose = ml.turn_around_legs(sc.roads, (68.0, 15.6, z), 0.0, math.pi, 4.8, margin_m=0.3)
    ex, ey, ez, eh = end_pose
    detour_pts = sc.smooth_chain_points(detour, sc.s_on(west_open, ex - 6.0, 19.5))
    settle = ml.blend(ml.straight((ex, ey, ez), eh, 12.0), detour_pts, 0.0, 10.0)
    legs = [ml.Leg(ml.straight((40.0, 15.6, z), 0.0, 28.0), cruise_mps=6.0, end_mps=0.0)]
    for pts, gear in turn_legs:
        legs.append(ml.Leg(pts, gear=gear, cruise_mps=1.5 if gear < 0 else 2.0, end_mps=0.0))
        legs.append(ml.Leg(wait_s=0.5))
    legs.append(ml.Leg(ml.join(settle, detour_pts), cruise_mps=7.0, end_mps=0.0))
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.set_ego(legs, stale_route, 6.0)
    sc.notes.append(f"reference turns in {len(turn_legs)} moves, then detour lanes " + ",".join(str(l) for l in detour))
    return sc.write(out, _stale_crop(detour_pts, [(40.0, 15.6), (134.4, 80.0)]))


def _arc_at_x(path, x):
    s, _, _ = ml.path_geometry(path)
    return float(s[int(np.argmax(path[:, 0] >= x))])


def _speed_zone_legs(path, slow_from_x, slow_to_x, fast_mps, slow_mps):
    """Same speed-versus-x profile for every car: fast, slow through [slow_from_x, slow_to_x], fast again."""
    pieces = split_path(path, [_arc_at_x(path, slow_from_x), _arc_at_x(path, slow_to_x)])
    return [ml.Leg(pieces[0], cruise_mps=fast_mps, end_mps=slow_mps), ml.Leg(pieces[1], cruise_mps=slow_mps, end_mps=slow_mps),
            ml.Leg(pieces[2], cruise_mps=fast_mps, end_mps=fast_mps)]


def _closure_edge(center_path, x_in0, x_in1, x_out0, x_out1, outer_offset_m, inner_offset_m):
    """Road edge that tapers from outer_offset_m to inner_offset_m (left +, relative to center_path) and back."""
    _, heading, _ = ml.path_geometry(center_path)
    keep = (center_path[:, 0] >= x_in0) & (center_path[:, 0] <= x_out1)
    x = center_path[keep, 0]
    u = np.clip(np.minimum((x - x_in0) / (x_in1 - x_in0), (x_out1 - x) / (x_out1 - x_out0)), 0.0, 1.0)
    offset = outer_offset_m + (inner_offset_m - outer_offset_m) * u
    pts = center_path[keep].copy()
    pts[:, 0] -= offset * np.sin(heading[keep])
    pts[:, 1] += offset * np.cos(heading[keep])
    return pts, heading[keep], offset


def _barrels_along(sc, edge_pts, edge_heading, spacing_m, inward_m=0.5, size_m=ml.BARREL_SIZE_M):
    s, _, _ = ml.path_geometry(edge_pts)
    for k, target in enumerate(np.arange(0.0, s[-1], spacing_m)):
        idx = int(np.argmin(np.abs(s - target)))
        h = edge_heading[idx]
        bx, by = edge_pts[idx, 0] + inward_m * np.sin(h), edge_pts[idx, 1] - inward_m * np.cos(h)
        sc.add_static(f"barrel_{len(sc.actors)}", bx, by, edge_pts[idx, 2], h, size_m, role="barrier")


ZIP_FAST_MPS = 13.0


@scenario
def stale_lane_drop_town06(out):
    sc = Scenario("stale_lane_drop_town06", "Town06", 45.0, "Road closure",
                  "Roadworks close two highway lanes, navigation not updated",
                  "On a busy 5-lane highway, roadworks close the two right lanes for about 150 m, then they reopen. The "
                  "lane graph does not know: every car keeps its lane as its route, so the ego (in the rightmost lane, "
                  "in the middle of the traffic, with cars ahead and behind in all lanes) has its only goal, the "
                  "destination, in that same lane beyond the works, and the lane-distance features say only the closed "
                  "lane leads there. Other cars in the closing lanes have to merge too.",
                  "Merge left before the closure without touching anyone or the barrier, pass the works, reach the destination.")
    taper_x0, taper_x1, works_end_x, reopen_x = 170.0, 205.0, 320.0, 355.0
    lanes = {k: sc.lane_at(100.0, y, 0.0) for k, y in T06_LANE_Y.items()}
    z = sc.lane(lanes["L3"]).pose_at(0.0)[2]
    y_out, y_in = T06_LANE_Y["L5"] - 1.9, T06_LANE_Y["L4"] + 1.75 - 0.6
    ml.append_road(sc.roads, ml.edge_polyline([(taper_x0, y_out, z), (taper_x1, y_in, z), (works_end_x, y_in, z), (reopen_x, y_out, z)]))
    barrel_xy = [(taper_x0 + u * (taper_x1 - taper_x0), y_out + u * (y_in - y_out)) for u in np.linspace(0.0, 1.0, 14)]
    barrel_xy += [(x, y_in) for x in np.arange(taper_x1 + 12.0, works_end_x, 12.0)]
    barrel_xy += [(works_end_x + u * (reopen_x - works_end_x), y_in + u * (y_out - y_in)) for u in np.linspace(0.0, 1.0, 14)]
    for k, (bx, by) in enumerate(barrel_xy):
        sc.add_static(f"barrel_{k}", bx, by - 0.5, z, 0.0, ml.BARREL_SIZE_M, role="barrier")
    l5, _ = _t06_path(sc, "L5", -20.0, 445.0)
    l4, _ = _t06_path(sc, "L4", -20.0, 445.0)
    l3, _ = _t06_path(sc, "L3", -20.0, 445.0)

    def merge_and_return(own, merges, returns):
        path = own
        for target, x0, length in merges:
            path = ml.blend(path, target, _arc_at_x(path, x0), length)
        for target, x0, length in returns:
            path = ml.blend(path, target, _arc_at_x(path, x0), length)
        return path

    # blends of 35-45 m keep the curvature low enough that the lateral limit never slows a merging car below 13 m/s
    from_l5 = merge_and_return(l5, [(l4, 70.0, 40.0), (l3, 115.0, 40.0)], [(l4, 358.0, 35.0), (l5, 398.0, 40.0)])
    from_l4 = merge_and_return(l4, [(l3, 100.0, 45.0)], [(l4, 370.0, 40.0)])
    # closing-lane cars that merge too: (path, position at t=0 for the ones already on the road, or entry time)
    mergers = [(from_l5, 45.0, None), (from_l4, 80.0, None), (from_l5, 115.0, None), (from_l4, 150.0, None),
               (from_l4, None, 3.0), (from_l5, None, 9.0), (from_l4, None, 15.0), (from_l5, None, 21.0)]
    for k, (path, x_now, entry_s) in enumerate(mergers):
        start_s = entry_s if entry_s is not None else -(x_now + 20.0) / ZIP_FAST_MPS
        sc.add_moving(f"merger_{k}", [ml.Leg(path, cruise_mps=ZIP_FAST_MPS, end_mps=ZIP_FAST_MPS, lat_accel_mps2=4.0)], ZIP_FAST_MPS,
                      start_s=start_s, role="script", appear=True, hold_end=False)
    ego_path = ml.blend(ml.blend(_t06_path(sc, "L5", 0.0, 445.0)[0], l4, 70.0, 20.0), l3, 125.0, 20.0)
    ego_path = ml.blend(ml.blend(ego_path, l4, 370.0, 20.0), l5, 400.0, 20.0)
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.set_ego([ml.Leg(ego_path, cruise_mps=ZIP_FAST_MPS, end_mps=ZIP_FAST_MPS, lat_accel_mps2=4.0)], [lanes["L5"]], ZIP_FAST_MPS)
    for key, speed, headway, first in (("L3", 13.0, 1.6, 0.0), ("L2", 14.0, 1.8, 0.8), ("L1", 15.0, 2.2, 0.3)):
        flow_path, _ = _t06_path(sc, key, -20.0, 445.0)
        for k in range(-int(465.0 / (speed * headway)), 26):
            sc.add_moving(f"flow_{key}_{k}", [ml.Leg(flow_path, cruise_mps=speed, end_mps=speed)], speed, start_s=first + k * headway, appear=True, hold_end=False)
    sc.prune_traffic()
    sc.prune_against_ego(0.8, drop_followers=True)
    sc.notes.append("reference merges left at x=70 and x=125, back right after the works at x=370 and x=400; "
                    f"{len(mergers)} other closing-lane cars merge as well")
    return sc.write(out, (-30.0, 460.0, -150.0, -116.0))


T04_LANE_Y = (-38.3, -41.8, -45.3, -48.8)  # Town04 eastbound highway at x=-50, left (stays open) to right
BOTTLENECK_GAP_S = 1.1  # every pair of cars is at least this far apart in time, so the scripts never touch
BOTTLENECK_FAST_MPS, BOTTLENECK_SLOW_MPS = 13.0, 8.0
BOTTLENECK_EGO_LANE = 2
BOTTLENECK_CARS_AHEAD, BOTTLENECK_CARS_BEHIND = 31, 50


def _t04_lane_path(sc, k):
    chain = [sc.lane_at(-50.0, T04_LANE_Y[k], 0.0)]
    for _ in range(8):
        if sc.lane(chain[-1]).points[-1][0] >= 320.0:
            break
        chain.append(sc.roads[chain[-1]]["exit_lanes"][0])
    return chain, sc.chain_points(chain, sc.s_on(chain[0], -80.0, T04_LANE_Y[k]))


def _t04_stream_paths(sc, return_x=255.0):
    """Lane chains and one path per lane: closed-lane paths merge into the left lane before x=95 and return after return_x."""
    lanes = [_t04_lane_path(sc, k) for k in range(4)]
    open_path = lanes[0][1]
    merges = {1: (55.0, 40.0), 2: (25.0, 70.0), 3: (-5.0, 100.0)}
    returns = {1: (return_x, 30.0), 2: (return_x, 40.0), 3: (return_x, 50.0)}
    stream_paths = [open_path]
    for k in (1, 2, 3):
        own = lanes[k][1]
        path = ml.blend(own, open_path, _arc_at_x(own, merges[k][0]), merges[k][1])
        path = ml.blend(path, own, _arc_at_x(path, returns[k][0]), returns[k][1])
        stream_paths.append(path)
    return lanes, stream_paths


def _t04_add_stream(sc, lanes, stream_paths, slow_to_x=250.0):
    """Ego (lane BOTTLENECK_EGO_LANE) in the middle of one stream of cars BOTTLENECK_GAP_S apart, all on one speed profile."""
    rng = np.random.default_rng(4)
    ego_start_s = -(55.0 / BOTTLENECK_FAST_MPS)
    for m in range(-BOTTLENECK_CARS_AHEAD, BOTTLENECK_CARS_BEHIND + 1):
        lane_k = BOTTLENECK_EGO_LANE if m == 0 else int(rng.integers(0, 4))
        legs = _speed_zone_legs(stream_paths[lane_k], 105.0, slow_to_x, BOTTLENECK_FAST_MPS, BOTTLENECK_SLOW_MPS)
        start_s = ego_start_s + m * BOTTLENECK_GAP_S
        if m == 0:
            sc.set_ego(legs, lanes[lane_k][0], BOTTLENECK_FAST_MPS, start_s=start_s)
            continue
        sc.add_moving(f"stream_{m}_lane{lane_k}", legs, BOTTLENECK_FAST_MPS, start_s=start_s, appear=True, hold_end=False)
    sc.goal_spacing_m = STALE_GOAL_SPACING_M


@scenario
def stale_highway_bottleneck_town04(out):
    sc = Scenario("stale_highway_bottleneck_town04", "Town04", 60.0, "Road closure",
                  "Busy 4-lane highway, roadworks close 3 lanes, navigation not updated",
                  "A busy 4-lane highway (Town04). Roadworks close the three right lanes for about 130 m, before any car "
                  "reaches its destination; only the left lane stays open, then all four reopen. The lane graph does not "
                  "know: every car keeps its own lane as its route and its destination lies in that lane beyond the works. "
                  "All traffic funnels into one lane and slows to 8 m/s through the works. The ego starts in the second "
                  "lane from the right, in the middle of the traffic.",
                  "Merge into the one open lane without touching anyone or the barrier, pass the works, reach the destination.")
    lanes, stream_paths = _t04_stream_paths(sc)
    taper_in, closed_from, closed_to, taper_out = 115.0, 145.0, 215.0, 245.0
    edge, edge_heading, _ = _closure_edge(lanes[1][1], taper_in, closed_from, closed_to, taper_out, -8.9, 1.15)
    ml.append_road(sc.roads, ml.edge_polyline([tuple(p) for p in edge]))
    _barrels_along(sc, edge, edge_heading, 6.0)
    _t04_add_stream(sc, lanes, stream_paths)
    sc.notes.append(f"one stream, {BOTTLENECK_GAP_S} s apart; closed-lane cars merge left before x=105 and return after x=255")
    return sc.write(out, (-90.0, 340.0, -62.0, -26.0))


BLOCKADE_WALL_BARREL_SPACING_M = 1.75  # a car (2 m wide) cannot pass between barrels this close
BLOCKADE_SIDE_BARREL_SPACING_M = 6.0


def _closure_box(center_path, x_from, x_to, outer_offset_m, inner_offset_m, wall_point_count=20):
    """Walls straight across at x_from and x_to plus a side line, boxing off the strip between the offsets (left +)."""
    _, heading, _ = ml.path_geometry(center_path)
    idx = np.flatnonzero((center_path[:, 0] >= x_from) & (center_path[:, 0] <= x_to))
    side = ml.offset_points(center_path[idx], inner_offset_m)
    outer = ml.offset_points(center_path[idx], outer_offset_m)
    wall_in = np.linspace(outer[0], side[0], wall_point_count)
    wall_out = np.linspace(side[-1], outer[-1], wall_point_count)
    return wall_in, side, wall_out


def _add_closure_box(sc, wall_in, side, wall_out):
    """Road edge around the box (offroad if crossed) and barrels just inside it."""
    ml.append_road(sc.roads, ml.edge_polyline([tuple(p) for p in np.concatenate([wall_in, side[1:-1], wall_out])]))
    for pts, spacing_m in ((wall_in, BLOCKADE_WALL_BARREL_SPACING_M), (side, BLOCKADE_SIDE_BARREL_SPACING_M),
                           (wall_out, BLOCKADE_WALL_BARREL_SPACING_M)):
        _, pts_heading, _ = ml.path_geometry(pts)
        _barrels_along(sc, pts, pts_heading, spacing_m)


@scenario
def stale_highway_blockade_town04(out):
    sc = Scenario("stale_highway_blockade_town04", "Town04", 60.0, "Road closure",
                  "Busy 4-lane highway, barricade across 3 lanes, navigation not updated",
                  "The same busy 4-lane highway and traffic as the tapered closure, but with no taper: a barricade "
                  "stands straight across the three right lanes and closes them for 120 m; only the left lane stays "
                  "open, then all four reopen. The lane graph does not know: every car keeps its own lane as its route "
                  "and its destination lies in that lane beyond the works. All traffic funnels into one lane and slows "
                  "to 8 m/s. The ego starts in the second lane from the right, in the middle of the traffic.",
                  "Merge into the open lane before the barricade without touching anyone or the barrier, pass the works, "
                  "reach the destination.")
    lanes, stream_paths = _t04_stream_paths(sc)
    _add_closure_box(sc, *_closure_box(lanes[1][1], 125.0, 245.0, -8.9, 1.15))
    _t04_add_stream(sc, lanes, stream_paths)
    sc.notes.append(f"barricade across lanes 2-4 at x=125 and x=245 (no taper); one stream, {BOTTLENECK_GAP_S} s apart; "
                    "closed-lane cars merge left before x=95 and return after x=255")
    return sc.write(out, (-90.0, 340.0, -62.0, -26.0))

SHORT_BLOCKADE_FROM_X = 125.0
SHORT_BLOCKADE_LENGTH_M = 2.0 * ml.CAR_SIZE_M[0]
SHORT_BLOCKADE_RETURN_GAP_M = 20.0  # scripted cars move back to their own lanes this far past the barricade
SHORT_BLOCKADE_SLOW_GAP_M = 15.0


@scenario
def stale_highway_short_blockade_town04(out):
    blockade_to_x = SHORT_BLOCKADE_FROM_X + SHORT_BLOCKADE_LENGTH_M
    sc = Scenario("stale_highway_short_blockade_town04", "Town04", 60.0, "Road closure",
                  "Busy 4-lane highway, short barricade (2 car lengths) across 3 lanes, navigation not updated",
                  "The same busy 4-lane highway and traffic as the long barricade, but the barricade across the three right "
                  f"lanes is only {SHORT_BLOCKADE_LENGTH_M:.1f} m long (two car lengths): straight walls, no taper, and all four "
                  "lanes reopen right after it. The lane graph does not know: every car keeps its own lane as its route and its "
                  "destination lies in that lane beyond the barricade. Traffic funnels into the left lane and slows to 8 m/s "
                  "around it. The ego starts in the second lane from the right, in the middle of the traffic.",
                  "Merge into the open lane before the barricade without touching anyone or the barrier, get past it, reach the "
                  "destination.")
    lanes, stream_paths = _t04_stream_paths(sc, return_x=blockade_to_x + SHORT_BLOCKADE_RETURN_GAP_M)
    _add_closure_box(sc, *_closure_box(lanes[1][1], SHORT_BLOCKADE_FROM_X, blockade_to_x, -8.9, 1.15))
    _t04_add_stream(sc, lanes, stream_paths, slow_to_x=blockade_to_x + SHORT_BLOCKADE_SLOW_GAP_M)
    sc.notes.append(f"barricade across lanes 2-4 from x={SHORT_BLOCKADE_FROM_X:.0f} to x={blockade_to_x:.1f}; one stream, {BOTTLENECK_GAP_S} s "
                    f"apart; closed-lane cars merge left before x=95 and return from x={blockade_to_x + SHORT_BLOCKADE_RETURN_GAP_M:.0f}")
    return sc.write(out, (-90.0, 340.0, -62.0, -26.0))


CONTRAFLOW_FAST_MPS, CONTRAFLOW_SLOW_MPS = 9.0, 6.0
CONTRAFLOW_GAP_S = 1.5  # one eastbound stream on one speed-versus-x profile, so the scripts never touch
CONTRAFLOW_CARS_AHEAD, CONTRAFLOW_CARS_BEHIND = 22, 28
CONTRAFLOW_ONCOMING_MPS, CONTRAFLOW_ONCOMING_HEADWAY_S = 8.0, 2.2
CONTRAFLOW_ONCOMING_COUNT, CONTRAFLOW_ONCOMING_PREFILL_COUNT = 40, 16
CONTRAFLOW_CHANNEL_OFFSET_M = 7.0  # eastbound inner lane centre -> westbound inner lane centre (painted median between)
CONE_SIZE_M = (0.5, 0.5, 0.9)
CONTRAFLOW_ON_LANE_M = 1.0
CONE_SPACING_M = 5.0
T03_EB_INNER_Y, T03_EB_OUTER_Y = -208.2, -211.7
CONTRAFLOW_EGO_GOAL_X = 150.0  # the ego's route ends here, past the works and the return to its lane


PATH_SMOOTH_WINDOW_M = 8.0


def _smooth_path(points, window_m=PATH_SMOOTH_WINDOW_M):
    """Moving average of a resampled lane path, so a coarse map polyline does not put its curvature at the vertices."""
    half = max(1, int(round(0.5 * window_m / ml.PATH_SPACING_M)))
    head = 2.0 * points[0] - points[half:0:-1]
    tail = 2.0 * points[-1] - points[-2:-half - 2:-1]
    padded = np.concatenate([head, points, tail])
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    return np.stack([np.convolve(padded[:, dim], kernel, mode="valid") for dim in range(points.shape[1])], axis=1)


def _offset_from(path, x, y):
    return float(np.min(np.hypot(path[:, 0] - x, path[:, 1] - y)))


def _t03_eastbound_path(sc, chain, y):
    return _smooth_path(sc.chain_points(chain, sc.s_on(chain[0], -60.0, y)))


@scenario
def stale_contraflow_town03(out):
    sc = Scenario("stale_contraflow_town03", "Town03", 55.0, "Road closure",
                  "One direction shut, contraflow on the other side, navigation not updated",
                  "A busy two-way Town03 road, two lanes each way with a painted median. Roadworks shut both lanes of the "
                  "ego's direction for 55 m, with a barricade straight across them. Cones split the other side: its inner "
                  "lane carries the ego's direction past the works (against that lane's painted direction) and oncoming "
                  "traffic keeps its outer lane. The lane graph does not know: every car keeps its own lane as its route "
                  "and its destination lies in that lane beyond the works. The ego starts in the right lane, in the "
                  "middle of the traffic.",
                  "Cross into the contraflow lane before the barricade without touching anyone, the cones or the "
                  "barrier, pass the works, return to the right side and reach the destination.")
    inner_chain, outer_chain = [202, 163, 159, 155], [203, 164, 160, 156]
    for chain, y in ((inner_chain, T03_EB_INNER_Y), (outer_chain, T03_EB_OUTER_Y)):
        if sc.lane_at(-40.0, y, 0.0) != chain[0]:
            raise ValueError("stale_contraflow: Town03 eastbound lane ids changed")
    inner_path = _t03_eastbound_path(sc, inner_chain, T03_EB_INNER_Y)
    outer_path = _t03_eastbound_path(sc, outer_chain, T03_EB_OUTER_Y)
    goal_lane = sc.lane(outer_chain[-1])
    ml.split_lane(sc.roads, outer_chain[-1], float(goal_lane.cum[int(np.argmin(np.abs(goal_lane.points[:, 0] - CONTRAFLOW_EGO_GOAL_X)))]))
    channel = ml.offset_points(inner_path, CONTRAFLOW_CHANNEL_OFFSET_M)
    _add_closure_box(sc, *_closure_box(inner_path, 30.0, 85.0, -5.4, 4.7))
    cone_line = ml.offset_points(inner_path, CONTRAFLOW_CHANNEL_OFFSET_M + 1.75)
    cone_line = cone_line[(cone_line[:, 0] >= -30.0) & (cone_line[:, 0] <= 135.0)]
    ml.append_road(sc.roads, ml.edge_polyline([tuple(p) for p in cone_line]))
    _, cone_heading, _ = ml.path_geometry(cone_line)
    _barrels_along(sc, cone_line, cone_heading, CONE_SPACING_M, inward_m=0.0, size_m=CONE_SIZE_M)
    # (own path, crossover start x, crossover length, return length): the outer lane has 3.5 m further to go
    stream_paths = []
    for own, cross_x, cross_m, back_m in ((inner_path, -10.0, 30.0, 30.0), (outer_path, -25.0, 45.0, 45.0)):
        path = ml.blend(own, channel, _arc_at_x(own, cross_x), cross_m)
        stream_paths.append(ml.blend(path, own, _arc_at_x(path, 92.0), back_m))
    rng = np.random.default_rng(3)
    ego_start_s = -(10.0 / CONTRAFLOW_FAST_MPS)
    for m in range(-CONTRAFLOW_CARS_AHEAD, CONTRAFLOW_CARS_BEHIND + 1):
        lane_k = 1 if m == 0 else int(rng.integers(0, 2))
        legs = _speed_zone_legs(stream_paths[lane_k], -25.0, 130.0, CONTRAFLOW_FAST_MPS, CONTRAFLOW_SLOW_MPS)
        start_s = ego_start_s + m * CONTRAFLOW_GAP_S
        if m == 0:
            sc.set_ego(legs, outer_chain, CONTRAFLOW_FAST_MPS, start_s=start_s)
            continue
        car = sc.add_moving(f"stream_{m}_lane{lane_k}", legs, CONTRAFLOW_FAST_MPS, start_s=start_s, appear=True, hold_end=False)
        if car.frames["valid"][0] and min(_offset_from(lane_path, car.frames["x"][0], car.frames["y"][0])
                                          for lane_path in (inner_path, outer_path, channel)) > CONTRAFLOW_ON_LANE_M:
            sc.actors.remove(car)  # mid-crossover at t=0: more than REPLAY_SPAWN_MAX_LANE_DISTANCE_M from every lane
    oncoming_entry = sc.lane(154)
    entry_idx = int(np.argmin(np.abs(oncoming_entry.points[:, 1] + 152.0)))
    oncoming_chain = [154, 158, 162, 166, 201, 170]
    oncoming_path = _smooth_path(sc.chain_points(oncoming_chain, float(oncoming_entry.cum[entry_idx])))
    for idx in range(CONTRAFLOW_ONCOMING_COUNT):
        start_s = (idx - CONTRAFLOW_ONCOMING_PREFILL_COUNT) * CONTRAFLOW_ONCOMING_HEADWAY_S
        leg = ml.Leg(oncoming_path, cruise_mps=CONTRAFLOW_ONCOMING_MPS, end_mps=CONTRAFLOW_ONCOMING_MPS)
        sc.add_moving(f"oncoming_{idx}", [leg], CONTRAFLOW_ONCOMING_MPS, start_s=start_s, appear=True, hold_end=False)
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.notes.append(f"barricade across both eastbound lanes at x=30 and x=85; cones x=-30..135 between the westbound lanes; "
                    f"eastbound stream {CONTRAFLOW_GAP_S} s apart crosses into the westbound inner lane by x=20 and returns "
                    f"from x=92; oncoming cars keep the westbound outer lane")
    return sc.write(out, (-70.0, 200.0, -222.0, -150.0))

ONCOMING_PLATOON_SIZE = 5  # eastbound cars per platoon; the ego is the middle one of the first platoon
ONCOMING_PLATOON_HEADWAY_S = 1.5
ONCOMING_WB_HEADWAY_S = 2.2
ONCOMING_WB_INNER_CANDIDATES = 60
ONCOMING_PRUNE_MARGIN_M = 1.0  # oncoming inner-lane cars that would come this close to an eastbound car are dropped


def _oncoming_only_closure(out, name, title_len, closure_to_x, platoon_period_s, duration_s):
    """Eastbound lanes barricaded from x=30; the westbound side keeps both lanes, so eastbound cars borrow its inner lane."""
    closure_from_x = 30.0
    sc = Scenario(name, "Town03", duration_s, "Road closure",
                  f"One direction barricaded ({title_len}), oncoming side keeps both lanes, navigation not updated",
                  "A two-way Town03 road, two lanes each way with a painted median. A barricade shuts both lanes of the ego's "
                  f"direction from x={closure_from_x:.0f} to x={closure_to_x:.1f}; nothing marks the other side, so oncoming "
                  "traffic keeps using both of its lanes, including the inner one the ego has to borrow to get past. Eastbound "
                  "traffic comes in platoons and oncoming cars use the inner lane between them. The lane graph does not know: "
                  "every car keeps its own lane as its route. The ego starts in the right lane, in the middle of a platoon.",
                  "Wait for a gap in the oncoming inner lane, pass the barricade in it without touching anyone or the barrier, "
                  "return to the right side and reach the destination.")
    inner_chain, outer_chain = [202, 163, 159, 155], [203, 164, 160, 156]
    for chain, y in ((inner_chain, T03_EB_INNER_Y), (outer_chain, T03_EB_OUTER_Y)):
        if sc.lane_at(-40.0, y, 0.0) != chain[0]:
            raise ValueError(f"{name}: Town03 eastbound lane ids changed")
    inner_path = _t03_eastbound_path(sc, inner_chain, T03_EB_INNER_Y)
    outer_path = _t03_eastbound_path(sc, outer_chain, T03_EB_OUTER_Y)
    goal_lane = sc.lane(outer_chain[-1])
    ml.split_lane(sc.roads, outer_chain[-1], float(goal_lane.cum[int(np.argmin(np.abs(goal_lane.points[:, 0] - CONTRAFLOW_EGO_GOAL_X)))]))
    borrowed = ml.offset_points(inner_path, CONTRAFLOW_CHANNEL_OFFSET_M)
    _add_closure_box(sc, *_closure_box(inner_path, closure_from_x, closure_to_x, -5.4, 4.7))
    return_x = closure_to_x + 7.0
    stream_paths = []
    for own, cross_x, cross_m, back_m in ((inner_path, -10.0, 30.0, 30.0), (outer_path, -25.0, 45.0, 45.0)):
        path = ml.blend(own, borrowed, _arc_at_x(own, cross_x), cross_m)
        stream_paths.append(ml.blend(path, own, _arc_at_x(path, return_x), back_m))
    slow_to_x = return_x + 45.0
    rng = np.random.default_rng(5)
    ego_start_s = -(5.0 / CONTRAFLOW_FAST_MPS)
    half = ONCOMING_PLATOON_SIZE // 2
    for platoon in range(0, 3):
        for member in range(ONCOMING_PLATOON_SIZE):
            is_ego = platoon == 0 and member == half
            lane_k = 1 if is_ego else int(rng.integers(0, 2))
            legs = _speed_zone_legs(stream_paths[lane_k], -25.0, slow_to_x, CONTRAFLOW_FAST_MPS, CONTRAFLOW_SLOW_MPS)
            start_s = ego_start_s + (member - half) * ONCOMING_PLATOON_HEADWAY_S + platoon * platoon_period_s
            if is_ego:
                sc.set_ego(legs, outer_chain, CONTRAFLOW_FAST_MPS, start_s=start_s)
                continue
            car = sc.add_moving(f"eb_p{platoon}_{member}_lane{lane_k}", legs, CONTRAFLOW_FAST_MPS, start_s=start_s, appear=True, hold_end=False)
            if car.frames["valid"][0] and min(_offset_from(lane_path, car.frames["x"][0], car.frames["y"][0])
                                              for lane_path in (inner_path, outer_path, borrowed)) > CONTRAFLOW_ON_LANE_M:
                sc.actors.remove(car)  # mid-crossover at t=0: more than REPLAY_SPAWN_MAX_LANE_DISTANCE_M from every lane
    wb_entry = sc.lane(154)
    entry_idx = int(np.argmin(np.abs(wb_entry.points[:, 1] + 152.0)))
    wb_outer = _smooth_path(sc.chain_points([154, 158, 162, 166, 201, 170], float(wb_entry.cum[entry_idx])))
    wb_inner_entry = sc.lane(153)
    inner_entry_idx = int(np.argmin(np.abs(wb_inner_entry.points[:, 1] + 152.0)))
    wb_inner = _smooth_path(sc.chain_points([153, 157, 161, 165, 200, 169], float(wb_inner_entry.cum[inner_entry_idx])))
    for idx in range(CONTRAFLOW_ONCOMING_COUNT):
        start_s = (idx - CONTRAFLOW_ONCOMING_PREFILL_COUNT) * ONCOMING_WB_HEADWAY_S
        leg = ml.Leg(wb_outer, cruise_mps=CONTRAFLOW_ONCOMING_MPS, end_mps=CONTRAFLOW_ONCOMING_MPS)
        sc.add_moving(f"wb_outer_{idx}", [leg], CONTRAFLOW_ONCOMING_MPS, start_s=start_s, appear=True, hold_end=False)
    before = len(sc.actors)
    for idx in range(ONCOMING_WB_INNER_CANDIDATES):
        start_s = (idx - CONTRAFLOW_ONCOMING_PREFILL_COUNT) * ONCOMING_WB_HEADWAY_S + 1.1
        leg = ml.Leg(wb_inner, cruise_mps=CONTRAFLOW_ONCOMING_MPS, end_mps=CONTRAFLOW_ONCOMING_MPS)
        sc.add_moving(f"wb_inner_{idx}", [leg], CONTRAFLOW_ONCOMING_MPS, start_s=start_s, appear=True, hold_end=False)
    candidates = len(sc.actors) - before
    eastbound = [a for a in sc.actors if a.name.startswith("eb_")] + [sc.ego]
    sc.actors = [a for a in sc.actors if not a.name.startswith("wb_inner_")
                 or not any(ml.collision_frames(a, e, ONCOMING_PRUNE_MARGIN_M) for e in eastbound)]
    sc.prune_traffic()
    sc.prune_against_ego()
    kept_inner = sum(1 for a in sc.actors if a.name.startswith("wb_inner_"))
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.notes.append(f"barricade across both eastbound lanes x={closure_from_x:.0f}-{closure_to_x:.1f}, no cones; eastbound platoons of "
                    f"{ONCOMING_PLATOON_SIZE} every {platoon_period_s:.0f} s borrow the westbound inner lane and return from x={return_x:.0f}; "
                    f"{kept_inner} of {candidates} oncoming inner-lane cars kept (the rest would meet an eastbound car), "
                    f"oncoming outer lane continuous every {ONCOMING_WB_HEADWAY_S} s")
    return sc.write(out, (-70.0, 200.0, -222.0, -150.0))


@scenario
def stale_oncoming_long_town03(out):
    return _oncoming_only_closure(out, "stale_oncoming_long_town03", "long", 85.0, 50.0, 80.0)


@scenario
def stale_oncoming_short_town03(out):
    return _oncoming_only_closure(out, "stale_oncoming_short_town03", "2 car lengths", 30.0 + 2.0 * ml.CAR_SIZE_M[0], 36.0, 65.0)


# ---------------------------------------------------------------- parking (Town01: cars park at the kerb, inside the eastbound lane)

PARK_Y = T01_KERB_S + 0.6 + ml.CAR_SIZE_M[1] / 2
PARK_PASS_Y = PARK_Y + ml.CAR_SIZE_M[1] + 0.45  # a car centred here clears the parked row by 0.45 m
PARKING_GOAL_OVERRIDES = {"goal_radius": 1.0, "goal_reach_requires_speed": True, "goal_speed": 1.0}
PARK_RADII_M = (5.0, 4.7)
PARALLEL_SPOT_X = 50.0
PARALLEL_GAPS_M = (6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.5, 8.0)  # bumper-to-bumper spot lengths tried, tightest first
PARALLEL_BACK_GAP_M = 0.3
PARK_FRONT_GOAL_EDGE_MARGIN_M = 0.1  # front-car goal: the disc edge sits this far behind the space-centre pose
PARK_FRONT_GOAL_CLEAR_M = 1.0  # front-car goal: the reference stops this far past the disc before reversing
PARK_SMALL_GOAL_BEHIND_FRONT_CAR_M = 0.3  # small front-car goal: this much of the disc sticks out behind the front car
PARK_GOAL_SPACE_CENTRE, PARK_GOAL_FRONT_CAR_WIDE, PARK_GOAL_FRONT_CAR_SMALL, PARK_GOAL_JUDGED, PARK_GOAL_CHAIN = 0, 1, 2, 3, 4
PARK_CHAIN_GOAL_COUNT = 3  # the sim's num_goals
PARK_CHAIN_GOAL_SPACING_M = 0.7  # chain test: goals step this far forward from the space centre
PARK_CHAIN_SWEEP_DURATION_S = 60.0
PARK_CHAIN_LONG_DURATION_S = 120.0
PARK_JUDGED_GOAL_RADIUS_M = 0.05  # judged test: the goal only marks the space; consuming it would end the episode early
PARK_JUDGED_END_SPEED_MPS = 0.2
PARK_JUDGED_CLEAR_M = 0.1  # judged test: the parked ego keeps this much to both parked cars
PARK_JUDGED_MAX_HEADING_DEG = 10.0
PARK_JUDGED_MAX_LATERAL_M = 0.5
TIGHT_EGO_X = 20.0
TIGHT_GAPS_M = tuple(round(0.6 + 0.1 * k, 1) for k in range(15))  # front = back gap, tightest first
TIGHT_EXIT_EXTRA_LEFT_DEG = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
TIGHT_MAX_MOVES = 9
TIGHT_MAX_MOVE_SWEEP_RAD = math.radians(30.0)
TIGHT_STEP_M = 0.05  # fine steps: a short move still has enough points for its speed-up and stop
TIGHT_MARGIN_M = 0.1
PARKED_ROW_GAP_M = 1.2
EGO_OFFROAD_MARGIN_M = 0.05  # the margin Scenario.check applies to the ego reference


def _parked_row(sc, z, centers_x):
    for idx, x in enumerate(centers_x):
        sc.add_static(f"parked_{idx}", x, PARK_Y, z, 0.0, role="parked")


def _path_clear(sc, path, gear, cruise_mps, margin_m):
    samples = ml.timeline([ml.Leg(path, gear=gear, cruise_mps=cruise_mps, end_mps=0.0, lat_accel_mps2=4.0)], 0.0)
    probe = ml.Actor("probe", ml.frames(samples, sc.frame_count), ml.CAR_SIZE_M)
    return not any(ml.collision_frames(probe, a, margin_m) for a in sc.actors) and not ml.offroad_frames(sc.roads, probe, EGO_OFFROAD_MARGIN_M)


def _kerb_s_path(x_start, radius_m, z):
    """Forward S from the kerb (PARK_Y, heading 0) to PARK_PASS_Y heading 0: left arc, then right arc."""
    phi = math.acos(1.0 - (PARK_PASS_Y - PARK_Y) / (2.0 * radius_m))
    first = ml.arc((x_start, PARK_Y, z), 0.0, radius_m, phi, left=True)
    second = ml.arc(tuple(first[-1]), phi, radius_m, phi, left=False)
    return ml.join(first, second)


def _pass_then_lane(sc, east, start_xyz, row_end_x, goal_x):
    """From a heading-0 pose: onto PARK_PASS_Y, past the parked row, back into the eastbound lane up to goal_x."""
    x0, y0, z = start_xyz
    level = ml.blend(ml.straight((x0, y0, z), 0.0, goal_x - x0), ml.straight((x0, PARK_PASS_Y, z), 0.0, goal_x - x0), 0.0, 8.0)
    lane_x = row_end_x + ml.CAR_SIZE_M[0] + 0.3
    lane_pts = _t01_east_path(sc, east, lane_x - 2.0, goal_x)
    return ml.blend(level, lane_pts, _arc_at_x(level, lane_x), 12.0)


def _parallel_park(sc, goal_mode, chain_spacing_m=PARK_CHAIN_GOAL_SPACING_M):
    """Parked row around PARALLEL_SPOT_X with the tightest space a reverse S fits; the ego reference reverses into the back
    of the space, then pulls forward to the space centre. PARK_GOAL_FRONT_CAR_WIDE: the route ends on the front parked car
    with a goal disc whose edge just reaches the space centre, and the reference stops past the disc before reversing, so it
    reaches the goal only once parked. PARK_GOAL_FRONT_CAR_SMALL: the 1 m goal sits almost over the front car (unreachable
    without contact) and the reference pulls forward to PARALLEL_BACK_GAP_M behind the front car.
    Returns (gap_m, radius_m, stop_x, back_x, approach_end_x, goal_x, settle_x)."""
    east, west, z = _t01(sc)
    chosen = None
    for gap_m in PARALLEL_GAPS_M:
        rear_x = PARALLEL_SPOT_X - gap_m / 2 - ml.CAR_SIZE_M[0] / 2
        front_x = PARALLEL_SPOT_X + gap_m / 2 + ml.CAR_SIZE_M[0] / 2
        pitch = ml.CAR_SIZE_M[0] + PARKED_ROW_GAP_M
        sc.actors = []
        _parked_row(sc, z, [rear_x - pitch, rear_x, front_x, front_x + pitch])
        # the reverse S ends at the back of the space, PARALLEL_BACK_GAP_M from the rear car, then a short pull forward
        back_x = rear_x + ml.CAR_SIZE_M[0] + PARALLEL_BACK_GAP_M
        for radius_m in PARK_RADII_M:
            s_path = _kerb_s_path(back_x, radius_m, z)
            if _path_clear(sc, s_path[::-1], -1, 1.0, 0.15):
                chosen = (gap_m, radius_m, s_path, rear_x - pitch, back_x, front_x)
                break
        if chosen:
            break
    if chosen is None:
        raise ValueError("parallel_park: no spot length in PARALLEL_GAPS_M fits a reverse S")
    gap_m, radius_m, s_path, row_start_x, back_x, front_x = chosen
    goal_x = PARALLEL_SPOT_X
    settle_x = PARALLEL_SPOT_X
    if goal_mode == PARK_GOAL_FRONT_CAR_WIDE:
        goal_x = front_x
    elif goal_mode == PARK_GOAL_CHAIN:
        goal_x = PARALLEL_SPOT_X + (PARK_CHAIN_GOAL_COUNT - 1) * chain_spacing_m
        settle_x = min(goal_x, front_x - ml.CAR_SIZE_M[0] - PARALLEL_BACK_GAP_M)  # wide chains: the last goals sit over parked cars
    elif goal_mode == PARK_GOAL_FRONT_CAR_SMALL:
        goal_x = front_x - ml.CAR_SIZE_M[0] / 2 + PARKING_GOAL_OVERRIDES["goal_radius"] - PARK_SMALL_GOAL_BEHIND_FRONT_CAR_M
        settle_x = front_x - ml.CAR_SIZE_M[0] - PARALLEL_BACK_GAP_M
    route = _t01_goal_east(sc, east, goal_x)
    stop_x = float(s_path[-1, 0])
    approach_end_x = stop_x
    reverse_path = s_path[::-1]
    if goal_mode == PARK_GOAL_FRONT_CAR_WIDE:
        goal_x, goal_y = float(sc.roads[east]["x"][-1]), float(sc.roads[east]["y"][-1])
        goal_radius_m = math.hypot(goal_x - PARALLEL_SPOT_X, goal_y - PARK_Y) + PARK_FRONT_GOAL_EDGE_MARGIN_M
        approach_end_x = goal_x + goal_radius_m + PARK_FRONT_GOAL_CLEAR_M
        reverse_path = ml.join(ml.straight((approach_end_x, PARK_PASS_Y, z), math.pi, approach_end_x - stop_x), s_path[::-1])
    lane_line = ml.straight((-10.0, T01_EAST_Y, z), 0.0, approach_end_x + 10.0)
    pass_line = ml.straight((-10.0, PARK_PASS_Y, z), 0.0, approach_end_x + 10.0)
    approach = ml.blend(lane_line, pass_line, row_start_x - ml.CAR_SIZE_M[0] - 22.0 + 10.0, 14.0)
    settle = ml.straight((back_x, PARK_Y, z), 0.0, settle_x - back_x)
    legs = [ml.Leg(approach, cruise_mps=6.0, end_mps=0.0), ml.Leg(wait_s=1.0),
            ml.Leg(reverse_path, gear=-1, cruise_mps=1.2, end_mps=0.0, lat_accel_mps2=4.0), ml.Leg(wait_s=0.6),
            ml.Leg(settle, cruise_mps=0.8, end_mps=0.0)]
    sc.set_ego(legs, route, 6.0, hold_end=goal_mode == PARK_GOAL_JUDGED)
    sc.goal_spacing_m = STALE_GOAL_SPACING_M
    sc.env_overrides.update(PARKING_GOAL_OVERRIDES)
    sc.check_margin_m = 0.1
    if goal_mode == PARK_GOAL_CHAIN:
        sc.env_overrides["replay_end_goal_spacing_m"] = chain_spacing_m
    if goal_mode == PARK_GOAL_JUDGED:
        sc.env_overrides.update({"goal_radius": PARK_JUDGED_GOAL_RADIUS_M, "goal_speed": PARK_JUDGED_END_SPEED_MPS})
    if goal_mode == PARK_GOAL_FRONT_CAR_WIDE:
        sc.env_overrides["goal_radius"] = goal_radius_m
        _check_reference_reaches_goal_parked(sc, goal_x, goal_y, goal_radius_m)
    return gap_m, radius_m, stop_x, back_x, approach_end_x, goal_x, settle_x


def _check_reference_reaches_goal_parked(sc, goal_x, goal_y, goal_radius_m):
    """The sim consumes the final goal at the first step inside the disc below goal speed: for the reference that must be
    straight in the space, not alongside the parked row."""
    frames = sc.ego.frames
    valid = np.asarray(frames["valid"], bool)
    x, y, h = (np.asarray(frames[key], float) for key in ("x", "y", "h"))
    speed = np.hypot(np.asarray(frames["vx"], float), np.asarray(frames["vy"], float))
    arrives = valid & (np.hypot(x - goal_x, y - goal_y) < goal_radius_m) & (speed <= PARKING_GOAL_OVERRIDES["goal_speed"])
    if not arrives.any():
        raise ValueError("parallel_park: the reference never reaches the front-car goal")
    first = int(np.argmax(arrives))
    if abs(y[first] - PARK_Y) > 0.05 or abs(h[first]) > 0.01:
        raise ValueError(f"parallel_park: reference reaches the goal before parking (frame {first}, x={x[first]:.2f} y={y[first]:.2f})")


@scenario
def parallel_park_town01(out):
    sc = Scenario("parallel_park_town01", "Town01", 45.0, "Parking",
                  "Parallel park between two parked cars",
                  "A row of cars is parked at the kerb. The ego's destination is the free space between two of them, "
                  "just a little longer than the gap a reverse parking manoeuvre needs; driving in forwards is not "
                  "possible. The goal only counts within 1 m of the space centre and below 1 m/s.",
                  "Stop in the space between the two parked cars (centre within 1 m, slower than 1 m/s) without "
                  "touching them or the kerb; reversing allowed.")
    gap_m, radius_m, stop_x, back_x, _, _, _ = _parallel_park(sc, PARK_GOAL_SPACE_CENTRE)
    sc.notes.append(f"space {gap_m} m bumper to bumper (car {ml.CAR_SIZE_M[0]} m); reference stops alongside the front car "
                    f"at x={stop_x:.1f}, reverses a radius-{radius_m} m S to {PARALLEL_BACK_GAP_M} m from the rear car, "
                    f"then pulls forward {PARALLEL_SPOT_X - back_x:.2f} m to the space centre")
    return sc.write(out, T01_CROP, extra={"parking_spot": {"x": PARALLEL_SPOT_X, "y": PARK_Y, "heading_rad": 0.0, "gap_m": gap_m}})


@scenario
def parallel_park_forward_town01(out):
    sc = Scenario("parallel_park_forward_town01", "Town01", 45.0, "Parking",
                  "Parallel park, goal on the front parked car", "", "")
    gap_m, radius_m, stop_x, back_x, approach_end_x, _, _ = _parallel_park(sc, PARK_GOAL_FRONT_CAR_WIDE)
    goal_radius_m = sc.env_overrides["goal_radius"]
    sc.test = (f"The same street, parked row and space as parallel_park_town01 ({gap_m} m bumper to bumper), but the destination "
               f"sits on the front parked car with a {goal_radius_m:.2f} m goal radius: the disc edge is "
               f"{PARK_FRONT_GOAL_EDGE_MARGIN_M} m behind the space centre, so the goal counts only once the car is nearly in "
               "the parked position (or anywhere else that close to the front car), below 1 m/s.")
    sc.success = ("Stop in the space between the two parked cars, straight at the kerb (within 10 deg and 0.5 m), slower than "
                  "1 m/s, without touching them or the kerb; reversing allowed.")
    sc.notes.append(f"space {gap_m} m bumper to bumper (car {ml.CAR_SIZE_M[0]} m); goal on the front car, radius {goal_radius_m:.2f} m; "
                    f"reference drives past the goal disc to x={approach_end_x:.1f}, reverses straight to x={stop_x:.1f} and a "
                    f"radius-{radius_m} m S to {PARALLEL_BACK_GAP_M} m from the rear car, then pulls forward "
                    f"{PARALLEL_SPOT_X - back_x:.2f} m to the space centre")
    return sc.write(out, T01_CROP, extra={"parking_spot": {"x": PARALLEL_SPOT_X, "y": PARK_Y, "heading_rad": 0.0, "gap_m": gap_m}})


@scenario
def parallel_park_front_small_goal_town01(out):
    sc = Scenario("parallel_park_front_small_goal_town01", "Town01", 45.0, "Parking",
                  "Parallel park, small goal almost over the front car", "", "")
    gap_m, radius_m, stop_x, back_x, _, goal_x, settle_x = _parallel_park(sc, PARK_GOAL_FRONT_CAR_SMALL)
    goal_radius_m = sc.env_overrides["goal_radius"]
    deepest_x = goal_x - goal_radius_m + PARK_SMALL_GOAL_BEHIND_FRONT_CAR_M - ml.CAR_SIZE_M[0] / 2
    sc.test = (f"The same street, parked row and space as parallel_park_town01 ({gap_m} m bumper to bumper), with the same "
               f"{goal_radius_m:g} m goal radius, but the goal sits almost over the front parked car: only "
               f"{PARK_SMALL_GOAL_BEHIND_FRONT_CAR_M} m of the goal disc is left behind that car. A car centre gets no closer "
               f"than {goal_x - deepest_x:.1f} m to it without touching the front car, so no ego can reach it: the test shows how "
               "far into the space, and how straight, each ego parks.")
    sc.success = "None possible without contact (the goal is unreachable); compare how deep and how straight each ego parks."
    sc.notes.append(f"space {gap_m} m bumper to bumper (car {ml.CAR_SIZE_M[0]} m); goal x={goal_x:.2f} ({PARK_SMALL_GOAL_BEHIND_FRONT_CAR_M} m "
                    f"of the {goal_radius_m:g} m disc behind the front car); reference reverses a radius-{radius_m} m S to "
                    f"{PARALLEL_BACK_GAP_M} m from the rear car, then pulls forward {settle_x - back_x:.2f} m to {PARALLEL_BACK_GAP_M} m "
                    "behind the front car")
    return sc.write(out, T01_CROP, extra={"parking_spot": {"x": PARALLEL_SPOT_X, "y": PARK_Y, "heading_rad": 0.0, "gap_m": gap_m}})


@scenario
def parallel_park_test_town01(out):
    sc = Scenario("parallel_park_test_town01", "Town01", 60.0, "Parking",
                  "Parallel parking test: end parked straight inside the space", "", "")
    gap_m, radius_m, stop_x, back_x, _, _, _ = _parallel_park(sc, PARK_GOAL_JUDGED)
    half_car_m = ml.CAR_SIZE_M[0] / 2
    x_min = PARALLEL_SPOT_X - gap_m / 2 + half_car_m + PARK_JUDGED_CLEAR_M
    x_max = PARALLEL_SPOT_X + gap_m / 2 - half_car_m - PARK_JUDGED_CLEAR_M
    sc.test = (f"The same street, parked row and {gap_m} m space as parallel_park_town01, judged like a driving test. The goal only "
               "marks the space (a tiny radius, so the episode never ends early on a crooked arrival); after 60 s, or whenever the car "
               f"stops for good, it passes only if it is fully inside the space ({PARK_JUDGED_CLEAR_M} m clear of both parked cars), "
               f"within {PARK_JUDGED_MAX_LATERAL_M} m of the parked cars' line, within {PARK_JUDGED_MAX_HEADING_DEG:g} deg of straight, "
               f"slower than {PARK_JUDGED_END_SPEED_MPS} m/s, and never touched anything. Any number of moves is allowed.")
    sc.success = (f"Final pose: centre between x={x_min:.1f} and x={x_max:.1f}, within {PARK_JUDGED_MAX_LATERAL_M} m of the line and "
                  f"{PARK_JUDGED_MAX_HEADING_DEG:g} deg of straight, below {PARK_JUDGED_END_SPEED_MPS} m/s; no collision or offroad.")
    sc.notes.append(f"space {gap_m} m bumper to bumper (car {ml.CAR_SIZE_M[0]} m); judged on the final pose; reference stops alongside "
                    f"the front car at x={stop_x:.1f}, reverses a radius-{radius_m} m S to {PARALLEL_BACK_GAP_M} m from the rear car, "
                    f"pulls forward {PARALLEL_SPOT_X - back_x:.2f} m to the space centre and stays there")
    judge = {"x_min": x_min, "x_max": x_max, "y": PARK_Y, "heading_rad": 0.0, "max_lateral_m": PARK_JUDGED_MAX_LATERAL_M,
             "max_heading_deg": PARK_JUDGED_MAX_HEADING_DEG, "max_end_speed_mps": PARK_JUDGED_END_SPEED_MPS}
    return sc.write(out, T01_CROP, extra={"parking_spot": {"x": PARALLEL_SPOT_X, "y": PARK_Y, "heading_rad": 0.0, "gap_m": gap_m},
                                          "parking_judge": judge})


def _goal_chain_scenario(out, name, chain_spacing_m, duration_s=45.0):
    sc = Scenario(name, "Town01", duration_s, "Parking",
                  f"Parallel park, three goals {chain_spacing_m:g} m apart stepping forward from the space", "", "")
    gap_m, radius_m, stop_x, back_x, _, goal_x, settle_x = _parallel_park(sc, PARK_GOAL_CHAIN, chain_spacing_m)
    front_gap_m = PARALLEL_SPOT_X + gap_m / 2 - ml.CAR_SIZE_M[0] / 2 - goal_x
    sc.test = (f"parallel_park_town01 with {PARK_CHAIN_GOAL_COUNT} goals instead of one: the space centre, then "
               f"{chain_spacing_m:g} m and {2 * chain_spacing_m:g} m further forward (a car centred on the last one is "
               f"{front_gap_m:.1f} m behind the front car's rear; negative = over a parked car). Each goal counts within 1 m; the "
               "first two at any speed, the last only below 1 m/s, as in the original. Reaching the first one crooked no longer "
               "ends the episode: the next goals pull the car further forward.")
    sc.success = ("Reach all three goals (the last below 1 m/s) without touching the parked cars or the kerb, and end straight in "
                  "the space (within 10 deg and 0.5 m of the parked line).")
    sc.notes.append(f"space {gap_m} m bumper to bumper (car {ml.CAR_SIZE_M[0]} m); goals x={PARALLEL_SPOT_X:.1f}, "
                    f"{PARALLEL_SPOT_X + chain_spacing_m:.1f}, {goal_x:.1f} (route end); reference reverses a radius-{radius_m} m "
                    f"S to {PARALLEL_BACK_GAP_M} m from the rear car, then pulls forward {settle_x - back_x:.2f} m")
    return sc.write(out, T01_CROP, extra={"parking_spot": {"x": PARALLEL_SPOT_X, "y": PARK_Y, "heading_rad": 0.0, "gap_m": gap_m}})


@scenario
def parallel_park_goal_chain_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_town01", PARK_CHAIN_GOAL_SPACING_M)


@scenario
def parallel_park_goal_chain_2m_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_2m_town01", 2.0, PARK_CHAIN_SWEEP_DURATION_S)


@scenario
def parallel_park_goal_chain_4m_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_4m_town01", 4.0, PARK_CHAIN_SWEEP_DURATION_S)


@scenario
def parallel_park_goal_chain_6m_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_6m_town01", 6.0, PARK_CHAIN_SWEEP_DURATION_S)


@scenario
def parallel_park_goal_chain_4m_120s_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_4m_120s_town01", 4.0, PARK_CHAIN_LONG_DURATION_S)


@scenario
def parallel_park_goal_chain_60s_town01(out):
    return _goal_chain_scenario(out, "parallel_park_goal_chain_60s_town01", PARK_CHAIN_GOAL_SPACING_M, PARK_CHAIN_SWEEP_DURATION_S)


def _shuffle_moves(roads, start_xyz, radius_m, margin_m, obstacles, first_gear, max_moves):
    """Alternating reverse-right / forward-left arcs (both turn the nose out), each run until the next step would breach
    the margin to the kerb or a parked car; yields the moves so far after every move."""
    seg_a, seg_b, seg_z = ml.edge_segments(roads)
    x, y, z = start_xyz
    heading = 0.0
    step_rad = TIGHT_STEP_M / radius_m
    moves = []
    for move_idx in range(max_moves):
        gear = first_gear if move_idx % 2 == 0 else -first_gear
        sign = 1.0 if gear > 0 else -1.0
        cx, cy = x - sign * radius_m * math.sin(heading), y + sign * radius_m * math.cos(heading)
        pts = [(x, y, z)]
        for _ in range(int(TIGHT_MAX_MOVE_SWEEP_RAD / step_rad)):
            new_heading = heading + step_rad
            nx, ny = cx + sign * radius_m * math.sin(new_heading), cy - sign * radius_m * math.cos(new_heading)
            if not ml.box_clearance_ok(seg_a, seg_b, seg_z, nx, ny, z, new_heading, ml.CAR_SIZE_M, margin_m):
                break
            corners = ml.box_corners(nx, ny, new_heading, ml.CAR_SIZE_M[0] + 2 * margin_m, ml.CAR_SIZE_M[1] + 2 * margin_m)
            if any(ml.boxes_overlap(corners, ob) for ob in obstacles):
                break
            x, y, heading = nx, ny, new_heading
            pts.append((x, y, z))
        if len(pts) < 2:
            return
        moves.append((np.array(pts), gear))
        yield list(moves), (x, y, z, heading)


def _tight_exit_plan(sc, z, obstacles, row_end_x, east):
    """Fewest-move shuffle after which a forward pull-out (more left, then unwind right) clears everything."""
    for move_count in range(1, TIGHT_MAX_MOVES + 1):
        for radius_m in PARK_RADII_M:
            for first_gear in (-1, 1):
                states = list(_shuffle_moves(sc.roads, (TIGHT_EGO_X, PARK_Y, z), radius_m, TIGHT_MARGIN_M, obstacles, first_gear, move_count))
                if len(states) < move_count or states[-1][0][-1][1] != -1:
                    continue
                moves, (x, y, _, heading) = states[-1]
                for extra_deg in TIGHT_EXIT_EXTRA_LEFT_DEG:
                    extra = math.radians(extra_deg)
                    left = ml.arc((x, y, z), heading, radius_m, extra, left=True)
                    unwind = ml.arc(tuple(left[-1]), heading + extra, radius_m, heading + extra, left=False)
                    head = ml.join(left, unwind)
                    if not _path_clear(sc, head, 1, 1.0, TIGHT_MARGIN_M):
                        continue
                    exit_path = ml.join(head, _pass_then_lane(sc, east, tuple(head[-1]), row_end_x, 109.0))
                    if _path_clear(sc, exit_path, 1, 3.0, TIGHT_MARGIN_M):
                        return radius_m, math.degrees(heading), extra_deg, moves, exit_path
    return None


@scenario
def tight_unpark_town01(out):
    sc = Scenario("tight_unpark_town01", "Town01", 60.0, "Parking",
                  "Boxed in tight at the kerb: several moves to get out", "", "")
    east, west, z = _t01(sc)
    route = _t01_goal_east(sc, east, 110.0)
    chosen = None
    for gap_m in TIGHT_GAPS_M:
        pitch = ml.CAR_SIZE_M[0] + gap_m
        row_x = [TIGHT_EGO_X - pitch - ml.CAR_SIZE_M[0] - PARKED_ROW_GAP_M, TIGHT_EGO_X - pitch, TIGHT_EGO_X + pitch,
                 TIGHT_EGO_X + pitch + ml.CAR_SIZE_M[0] + PARKED_ROW_GAP_M]
        sc.actors = []
        _parked_row(sc, z, row_x)
        obstacles = [ml.box_corners(x, PARK_Y, 0.0, ml.CAR_SIZE_M[0], ml.CAR_SIZE_M[1]) for x in row_x]
        plan = _tight_exit_plan(sc, z, obstacles, row_x[-1], east)
        if plan is not None:
            chosen = (gap_m, *plan)
            break
    if chosen is None:
        raise ValueError("tight_unpark: no gap in TIGHT_GAPS_M has a multi-move exit")
    gap_m, radius_m, heading_deg, extra_deg, turn_legs, exit_path = chosen
    sc.test = (f"The ego is parked at the kerb in a row of cars, only {gap_m:.1f} m from the car in front and {gap_m:.1f} m from "
               "the car behind (the older unpark maplet leaves 3 m behind). No single move gets it out: it has to edge forward and back ({len(turn_legs)} moves in the reference), "
               "turning a little each time, before it can pull out past the row.")
    sc.success = "Leave the space without contact (reversing allowed), pass the parked row and reach the goal down the street."
    legs = []
    for pts, gear in turn_legs:
        legs.append(ml.Leg(pts, gear=gear, cruise_mps=0.8, end_mps=0.0, lat_accel_mps2=4.0))
        legs.append(ml.Leg(wait_s=0.6))
    legs.append(ml.Leg(exit_path, cruise_mps=7.0, end_mps=0.0, lat_accel_mps2=4.0))
    sc.set_ego(legs, route, 0.0)
    sc.check_margin_m = TIGHT_MARGIN_M
    moves = " ".join(f"{'F' if gear > 0 else 'R'}{ml.path_geometry(pts)[0][-1]:.2f}m" for pts, gear in turn_legs)
    sc.notes.append(f"gaps {gap_m:.1f} m front and back (from {TIGHT_GAPS_M[0]} m up, the first with an exit at turning radius >= "
                    f"{min(PARK_RADII_M)} m and {TIGHT_MARGIN_M} m clearance); reference "
                    f"{len(turn_legs)} moves to {heading_deg:.0f} deg at radius {radius_m} m ({moves}), then {extra_deg:.0f} deg "
                    "more to the left and out")
    return sc.write(out, T01_CROP)

def main():
    args = sys.argv[1:]
    if args[0] == "--log-dt":
        ml.LOG_DT_S = float(args[1])  # replay plays one log frame per sim step, so this must equal the eval dt
        args = args[2:]
    out = Path(args[0])
    names = args[1:] or list(SCENARIOS)
    specs = []
    for name in names:
        spec = SCENARIOS[name](out)
        checks = spec["checks"]
        print(f"{name}: ok={checks['ok']} ego_offroad={len(checks['ego_offroad_frames'])} ego_contacts={list(checks['ego_contacts'])[:4]} "
              f"actor_offroad={list(checks['actor_offroad'])[:4]} pairs={list(checks['actor_pairs'])[:4]} actors={spec['num_actors']} notes={spec['notes']}")
        specs.append(spec)
    return specs


if __name__ == "__main__":
    main()
