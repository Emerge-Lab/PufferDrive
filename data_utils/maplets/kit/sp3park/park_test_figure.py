"""Top-down figure: the current parallel-park test (1 m goal disc, no heading check) vs the judged test (final-pose zone).
Usage: park_test_figure.py <judged_bin> <judged_spec_json> <out_png>"""
import json
import math
import sys

sys.path.insert(0, "data_utils")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
from mirror_map_bin import read_bin  # noqa: E402

SURFACE, INK, INK2, ROAD, PARKED, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe8", "#c9c8c2", "#a3a29c"
REFERENCE, POLICY, ZONE = "#2a78d6", "#eb6834", "#1baf7a"
ROAD_LANE, ROAD_LINE, ROAD_EDGE = 2, 14, 21
CAR_LENGTH_M, CAR_WIDTH_M = 4.6, 2.0
VIEW = (34.0, 67.0, 12.4, 22.6)
POLICY_POSE = (49.7, 16.476, 37.7)  # policy 1000 in parallel_park_town01 when the sim counted the goal (29.1 s)
OLD_GOAL, OLD_GOAL_RADIUS_M = (50.0, 15.5465), 1.0


def car(ax, x, y, heading_deg, edge, fill, alpha, style="-", lw=1.6, z=3):
    h = math.radians(heading_deg)
    c, s = math.cos(h), math.sin(h)
    corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
               ((CAR_LENGTH_M / 2, CAR_WIDTH_M / 2), (-CAR_LENGTH_M / 2, CAR_WIDTH_M / 2), (-CAR_LENGTH_M / 2, -CAR_WIDTH_M / 2),
                (CAR_LENGTH_M / 2, -CAR_WIDTH_M / 2))]
    ax.add_patch(Polygon(corners, closed=True, facecolor=fill, edgecolor=edge, alpha=alpha, lw=0, zorder=z))
    ax.add_patch(Polygon(corners, closed=True, facecolor="none", edgecolor=edge, lw=lw, ls=style, zorder=z + 0.1))
    nose = (x + c * CAR_LENGTH_M * 0.38, y + s * CAR_LENGTH_M * 0.38)
    ax.plot(*nose, marker="o", ms=3.5, color=edge, zorder=z + 0.2)


def street(ax, bin_data, parked):
    for road in bin_data["roads"]:
        x, y = np.asarray(road["x"]), np.asarray(road["y"])
        if road["type"] == ROAD_EDGE:
            ax.plot(x, y, color=INK2, lw=1.8, zorder=1)
        elif road["type"] == ROAD_LINE:
            ax.plot(x, y, color=LINE, lw=1.0, ls=(0, (6, 5)), zorder=1)
    ax.add_patch(Rectangle((VIEW[0], 13.25), VIEW[1] - VIEW[0], 21.85 - 13.25, facecolor=ROAD, edgecolor="none", zorder=0))
    for x, y in parked:
        car(ax, x, y, 0.0, INK2, PARKED, 1.0, lw=1.0, z=2)
    ax.annotate("", xy=(40.5, 20.6), xytext=(35.5, 20.6), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
    ax.text(41.0, 20.6, "approach direction", va="center", fontsize=9, color=INK2)
    ax.set_xlim(VIEW[0], VIEW[1])
    ax.set_ylim(VIEW[2], VIEW[3])
    ax.set_aspect("equal")
    ax.axis("off")


def note(ax, xy, text_xy, text, ha="left"):
    ax.annotate(text, xy=xy, xytext=text_xy, fontsize=9.5, color=INK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9, shrinkA=2, shrinkB=2), zorder=6)


def main():
    bin_data = read_bin(sys.argv[1])
    spec = json.loads(open(sys.argv[2]).read())
    judge = spec["parking_judge"]
    agents = bin_data["agents"]
    parked = [(float(a["cols"]["x"][0]), float(a["cols"]["y"][0])) for a in agents[1:]]
    ego = agents[0]["cols"]
    valid = np.asarray(ego["valid"]) == 1
    ref_x, ref_y = np.asarray(ego["x"])[valid], np.asarray(ego["y"])[valid]
    ref_end = (float(ref_x[-1]), float(ref_y[-1]), math.degrees(float(np.asarray(ego["h"])[valid][-1])))
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.03, hspace=0.34)
    fig.suptitle("Parallel parking: what counts as parked", fontsize=15, fontweight="bold", color=INK, x=0.02, y=0.985, ha="left")

    ax = axes[0]
    street(ax, bin_data, parked)
    ax.set_title("Current test (parallel_park_town01): the goal counts when the car centre is within 1 m of the space centre "
                 "below 1 m/s.\nNo heading check, and the episode ends the moment the goal counts.",
                 fontsize=10.5, color=INK, loc="left")
    ax.add_patch(Circle(OLD_GOAL, OLD_GOAL_RADIUS_M, facecolor=ZONE, alpha=0.28, edgecolor=ZONE, lw=1.6, zorder=2.5))
    car(ax, *ref_end, REFERENCE, REFERENCE, 0.12, style="--", lw=1.2, z=3)
    car(ax, *POLICY_POSE, POLICY, POLICY, 0.25, z=4)
    note(ax, (OLD_GOAL[0] + 0.7, OLD_GOAL[1] - 0.75), (57.5, 12.9), "goal circle, 1 m radius")
    note(ax, (POLICY_POSE[0] - 1.2, POLICY_POSE[1] + 0.9), (36.0, 18.7),
         "Policy 1000 at 29.1 s: 0.97 m from the goal at 38 deg\n-> the sim counts the goal and the episode ends")
    note(ax, (ref_end[0] + 1.6, ref_end[1] - 0.3), (57.5, 18.9), "where a properly parked car sits\n(the scripted reference)")

    ax = axes[1]
    street(ax, bin_data, parked)
    ax.set_title("New test (parallel_park_test_town01): judged on the final pose after 60 s, any number of moves.\n"
                 f"Pass = car centre in the green zone, within {judge['max_heading_deg']:g} deg of straight, slower than "
                 f"{judge['max_end_speed_mps']} m/s, never touched anything.", fontsize=10.5, color=INK, loc="left")
    zone_w, zone_h = judge["x_max"] - judge["x_min"], 2 * judge["max_lateral_m"]
    ax.add_patch(Rectangle((judge["x_min"], judge["y"] - judge["max_lateral_m"]), zone_w, zone_h, facecolor=ZONE, alpha=0.3,
                           edgecolor=ZONE, lw=1.6, zorder=2.5))
    for x_edge in (judge["x_min"], judge["x_max"]):
        car(ax, x_edge, judge["y"], 0.0, ZONE, ZONE, 0.0, style=":", lw=1.3, z=2.6)
    ax.plot(ref_x, ref_y, color=REFERENCE, lw=1.6, ls=(0, (4, 3)), zorder=3)
    car(ax, *ref_end, REFERENCE, REFERENCE, 0.2, z=4)
    car(ax, *POLICY_POSE, POLICY, POLICY, 0.25, z=4)
    goal_x, goal_y = spec["goal_xy"]
    ax.plot(goal_x, goal_y, marker="x", ms=7, mew=1.8, color=INK, zorder=5)
    note(ax, (judge["x_min"] + 0.2, judge["y"] - judge["max_lateral_m"] - 0.05), (36.0, 12.85),
         f"zone for the car centre: x {judge['x_min']:.1f}-{judge['x_max']:.1f} m (the whole car inside, 0.1 m clear of both "
         f"parked cars), within {judge['max_lateral_m']} m of their line")
    note(ax, (goal_x + 0.15, goal_y + 0.15), (57.5, 19.25), "goal: only marks the space (0.05 m radius,\nso it never ends the episode early)")
    note(ax, (ref_x[len(ref_x) // 3], ref_y[len(ref_x) // 3] + 0.1), (57.5, 21.0),
         "scripted reference: pass, stop,\nreverse S, pull forward -> PASS")
    note(ax, (POLICY_POSE[0] - 1.2, POLICY_POSE[1] + 0.9), (36.0, 18.7),
         "the old 38 deg pose -> FAIL here\n(1.28 m off the line, 38 deg); the car keeps\nits remaining time to straighten up")
    handles = [Rectangle((0, 0), 1, 1, facecolor=REFERENCE, alpha=0.35, edgecolor=REFERENCE, label="Scripted reference"),
               Rectangle((0, 0), 1, 1, facecolor=POLICY, alpha=0.35, edgecolor=POLICY, label="Policy 1000 (pose from the current test)"),
               Rectangle((0, 0), 1, 1, facecolor=ZONE, alpha=0.35, edgecolor=ZONE, label="What counts (goal circle / pass zone)"),
               Rectangle((0, 0), 1, 1, facecolor=PARKED, edgecolor=INK2, label="Parked car")]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.015, 0.955))
    fig.savefig(sys.argv[3], dpi=170, facecolor=SURFACE)
    print("wrote", sys.argv[3], "reference end", [round(v, 2) for v in ref_end])


if __name__ == "__main__":
    main()
