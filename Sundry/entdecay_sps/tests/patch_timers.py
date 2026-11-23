"""Add clock_gettime phase timers to a scratch tree's drive.h / lattice.h; every anchor must occur exactly once."""
import sys

TREE, DESIGN = sys.argv[1], sys.argv[2]
DRIVE = f"{TREE}/pufferlib/ocean/drive/drive.h"
LATTICE = f"{TREE}/pufferlib/ocean/drive/lattice.h"

SLOTS = ["c_step", "move_loop", "metrics_rewards", "lattice_chain", "lattice_context", "lattice_masks",
         "lt_lane_menu", "compute_observations", "write_rail_obs", "write_lattice_tail_obs", "write_road_obs",
         "write_partner_obs", "lt_menu_gap_features", "c_reset_in_step", "update_lattice_total", "move_lattice_agent"]
TIMER_BLOCK = """#include <time.h>
static double sps_phase_s[16];
static long sps_phase_calls[16];
static int sps_atexit_registered;
static const char *sps_phase_names[16] = {%s};
static inline double sps_now(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double) now.tv_sec + 1e-9 * (double) now.tv_nsec;
}
static inline void sps_add(int slot, double seconds) {
    sps_phase_s[slot] += seconds;
    sps_phase_calls[slot] += 1;
}
static void sps_dump(void) {
    fprintf(stderr, "SPS_PHASES {");
    for (int slot = 0; slot < 16; slot++) {
        fprintf(stderr, "%%s\\"%%s\\": [%%.6f, %%ld]", slot ? ", " : "", sps_phase_names[slot], sps_phase_s[slot], sps_phase_calls[slot]);
    }
    fprintf(stderr, "}\\n");
}
""" % ", ".join(f'"{name}"' for name in SLOTS)


def timed(statement, slot, var):
    return f"double {var} = sps_now(); {statement} sps_add({slot}, sps_now() - {var});"


def replace_once(text, old, new, path):
    count = text.count(old)
    if count != 1:
        sys.exit(f"anchor found {count} times in {path}: {old!r}")
    return text.replace(old, new)


drive = open(DRIVE).read()
drive = replace_once(drive, "#include <unistd.h>\n", "#include <unistd.h>\n" + TIMER_BLOCK, DRIVE)
drive = replace_once(drive, "void c_step(Drive *env) {\n",
                     "static void c_step_inner(Drive *env);\n"
                     "void c_step(Drive *env) {\n"
                     "    if (!sps_atexit_registered) {\n"
                     "        sps_atexit_registered = 1;\n"
                     "        atexit(sps_dump);\n"
                     "    }\n"
                     "    double sps_t_step = sps_now();\n"
                     "    c_step_inner(env);\n"
                     "    sps_add(0, sps_now() - sps_t_step);\n"
                     "}\n"
                     "static void c_step_inner(Drive *env) {\n", DRIVE)
drive = replace_once(drive,
                     "            begin_baseline_trajectory(env, agent);\n"
                     "            move_dynamics(env, i, agent_idx);\n"
                     "            fit_baseline_trajectory(env, agent);\n",
                     "            double sps_t_move = sps_now();\n"
                     "            begin_baseline_trajectory(env, agent);\n"
                     "            move_dynamics(env, i, agent_idx);\n"
                     "            fit_baseline_trajectory(env, agent);\n"
                     "            sps_add(1, sps_now() - sps_t_move);\n", DRIVE)
drive = replace_once(drive,
                     "        compute_metrics(env, agent_idx, i);\n        compute_rewards(env, i);\n",
                     "        double sps_t_metrics = sps_now();\n"
                     "        compute_metrics(env, agent_idx, i);\n        compute_rewards(env, i);\n"
                     "        sps_add(2, sps_now() - sps_t_metrics);\n", DRIVE)
drive = replace_once(drive, "        update_lattice_before_observations(env);\n    }\n    compute_observations(env);\n",
                     "        " + timed("update_lattice_before_observations(env);", 14, "sps_t_update") + "\n    }\n    "
                     + timed("compute_observations(env);", 7, "sps_t_obs") + "\n", DRIVE)
drive = replace_once(drive, "        c_reset(env);\n        return;\n    }\n\n",
                     "        " + timed("c_reset(env);", 13, "sps_t_reset") + "\n        return;\n    }\n\n", DRIVE)
drive = replace_once(drive, "LatticeCommand lattice_command = move_lattice_agent(env, action_idx, agent);",
                     "double sps_t_ml = sps_now(); LatticeCommand lattice_command = move_lattice_agent(env, action_idx, agent); "
                     "sps_add(15, sps_now() - sps_t_ml);", DRIVE)
for slot, call in ((8, "obs_idx = write_rail_obs(env, i, &objects, obs, obs_idx);"),
                   (10, "obs_idx = write_road_obs(env, ego, obs, obs_idx, &lane_count, &boundary_count, road_world_rows);"),
                   (11, "obs_idx = write_partner_obs(env, ego, i, obs, obs_idx, &partner_count, partner_agent_idx);")):
    drive = replace_once(drive, call, timed(call, slot, f"sps_t_{slot}"), DRIVE)
if DESIGN == "lane_target":
    for slot, call in ((9, "obs_idx = write_lattice_tail_obs(env, i, obs, obs_idx);"),
                       (12, "fill_lattice_menu_gap_features(env, i, partner_agent_idx, partner_count);")):
        drive = replace_once(drive, call, timed(call, slot, f"sps_t_{slot}"), DRIVE)
open(DRIVE, "w").write(drive)

lattice = open(LATTICE).read()
lattice = replace_once(lattice,
                       "        update_lattice_chain(env, active_idx);\n        if (context_step) {\n"
                       "            run_lattice_context(env, active_idx);\n        }\n",
                       "        " + timed("update_lattice_chain(env, active_idx);", 3, "sps_t_chain") + "\n        if (context_step) {\n"
                       "            " + timed("run_lattice_context(env, active_idx);", 4, "sps_t_ctx") + "\n        }\n", LATTICE)
if DESIGN == "lane_target":
    lattice = replace_once(lattice, "        compute_lattice_masks_lt(env, active_idx, now_step);\n",
                           "        " + timed("compute_lattice_masks_lt(env, active_idx, now_step);", 5, "sps_t_masks") + "\n", LATTICE)
    lattice = replace_once(lattice, "        compute_lattice_lane_menu(env, lattice_agent, agent);\n    }\n    if (five_design) {\n",
                           "        " + timed("compute_lattice_lane_menu(env, lattice_agent, agent);", 6, "sps_t_menu")
                           + "\n    }\n    if (five_design) {\n", LATTICE)
else:
    lattice = replace_once(lattice, "    compute_lattice_masks(env, active_idx, now_step);\n    struct LatticeTurnState",
                           "    " + timed("compute_lattice_masks(env, active_idx, now_step);", 5, "sps_t_masks") + "\n    struct LatticeTurnState",
                           LATTICE)
open(LATTICE, "w").write(lattice)
print("patched", TREE, DESIGN)
