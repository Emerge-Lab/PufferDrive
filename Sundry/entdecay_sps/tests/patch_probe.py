"""Analysis-only rdtsc probes on top of patch_timers.py + patch_timers2.py (hybrid): rail-obs foot breakdown and
lon/lat cell internals. Every anchor must occur exactly once. usage: patch_probe.py <tree>"""
import sys

TREE = sys.argv[1]
DRIVE = f"{TREE}/pufferlib/ocean/drive/drive.h"
LATTICE = f"{TREE}/pufferlib/ocean/drive/lattice.h"
NAMES = ["foot_total", "foot_coarse", "coarse_elems", "foot_fine", "exit_window", "exit_curv", "foot_unique",
         "exit_unique", "foot_z", "exit_z", "foot_ok", "foot_tail", "urgency_steps", "urgency_iters",
         "check_ok_from_urgency", "check_ok_from_lon_other", "check_ok_total", "prescreen_fail", "full_samples",
         "cover_steps", "lat_check_ok", "plan_obs", "obs_memset", "turnaround_offered", "lon_keep_ok", "frame_build",
         "rail_frenet", "lon_block_cells", "lon_speed_cell", "lon_stop_cell", "lon_backup_cell", "lat_build",
         "prescreen_total", "check_state_full", "check_state_step0", "road_obs", "partner_obs", "tc_obs", "ego_obs",
         "mask_obs", "spare40", "spare41", "spare42", "spare43", "spare44", "spare45", "spare46", "spare47"]
SLOT = {name: idx for idx, name in enumerate(NAMES)}
PROBE_BLOCK = """#include <x86intrin.h>
static unsigned long long probe_cycles[48];
static long probe_calls[48];
static unsigned long long probe_tsc0;
static double probe_wall0;
static const char *probe_names[48] = {%s};
#define PROBE_T0(var) unsigned long long var = __rdtsc()
#define PROBE_ADD(slot, var) (probe_cycles[slot] += __rdtsc() - (var), probe_calls[slot] += 1)
#define PROBE_COUNT(slot, n) (probe_calls[slot] += (n))
static void probe_dump(void) {
    double ghz = (double) (__rdtsc() - probe_tsc0) / (sps_now() - probe_wall0) * 1e-9;
    fprintf(stderr, "PROBE_GHZ %%.4f\\nPROBES {", ghz);
    for (int slot = 0; slot < 48; slot++) {
        fprintf(stderr, "%%s\\"%%s\\": [%%.6f, %%ld]", slot ? ", " : "", probe_names[slot], probe_cycles[slot] / (ghz * 1e9), probe_calls[slot]);
    }
    fprintf(stderr, "}\\n");
}
""" % ", ".join(f'"{name}"' for name in NAMES)


def replace_once(text, old, new, path):
    count = text.count(old)
    if count != 1:
        sys.exit(f"anchor found {count} times in {path}: {old!r}")
    return text.replace(old, new)


def wrap_definition(text, header, call, slot, path, ret="int"):
    """header: the full definition line(s) through ') {\\n'; call: the inner call expression with its arguments."""
    inner_header = header.replace(call.split("(")[0] + "(", call.split("(")[0] + "_inner(", 1)
    prototype = inner_header[: -len(" {\n")] + ";\n"
    inner_call = call.replace(call.split("(")[0] + "(", call.split("(")[0] + "_inner(", 1)
    wrapper = header + f"    PROBE_T0(probe_t);\n    {ret} result = {inner_call};\n    PROBE_ADD({slot}, probe_t);\n    return result;\n}}\n"
    return replace_once(text, header, prototype + wrapper + inner_header, path)


def time_statement(text, statement, slot, var, path):
    return replace_once(text, statement, f"PROBE_T0({var}); {statement.strip()} PROBE_ADD({slot}, {var});\n"
                        if statement.endswith("\n") else f"PROBE_T0({var}); {statement} PROBE_ADD({slot}, {var});", path)


drive = open(DRIVE).read()
drive = replace_once(drive, "static void sps_dump(void) {", PROBE_BLOCK + "static void sps_dump(void) {", DRIVE)
drive = replace_once(drive, "        atexit(sps_dump);\n",
                     "        atexit(sps_dump);\n        atexit(probe_dump);\n        probe_tsc0 = __rdtsc();\n        probe_wall0 = sps_now();\n", DRIVE)
for statement, slot in (("obs_idx = write_lattice_plan_obs(env, i, obs, obs_idx);", "plan_obs"),
                        ("memset(env->observations, 0, obs_per_agent * env->active_agent_count * sizeof(float));", "obs_memset"),
                        ("LatticeFrenet car = lattice_frenet_state(rail, ego, lattice_agent->projection_hint);", "rail_frenet"),
                        ("build_lattice_rail_obs_frame(rail, ego->sim_z, s_min_m, s_max_m, &frame);", "frame_build"),
                        ("obs_idx = write_traffic_control_obs(env, ego, obs, obs_idx, &traffic_control_count, traffic_control_idx);", "tc_obs"),
                        ("obs_idx = write_ego_obs(env, ego, obs, obs_idx);", "ego_obs"),
                        ("obs_idx = write_lattice_mask_obs(env, i, obs, obs_idx);", "mask_obs")):
    if statement.startswith("LatticeFrenet car"):
        drive = replace_once(drive, statement, f"PROBE_T0(probe_t_rf); {statement} PROBE_ADD({SLOT[slot]}, probe_t_rf);", DRIVE)
    else:
        drive = replace_once(drive, statement, f"PROBE_T0(probe_t_{slot}); {statement} PROBE_ADD({SLOT[slot]}, probe_t_{slot});", DRIVE)
open(DRIVE, "w").write(drive)

lat = open(LATTICE).read()
# rail-obs foot internals
lat = wrap_definition(lat, "static int lattice_rail_obs_foot(\n    const Drive *env,\n    const LatticeRailObsFrame *frame,\n    float x,\n    float y,\n    float z,\n    LatticeRailFoot *foot) {\n",
                      "lattice_rail_obs_foot(env, frame, x, y, z, foot)", SLOT["foot_total"], LATTICE)
lat = replace_once(lat, "    int nearest_coarse_idx = 0;\n    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {\n",
                   "    PROBE_T0(probe_t_coarse);\n    int nearest_coarse_idx = 0;\n    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {\n", LATTICE)
lat = replace_once(lat, "    int coarse_sample_idx = nearest_coarse_idx * RAIL_OBS_COARSE_STRIDE;\n",
                   f"    PROBE_ADD({SLOT['foot_coarse']}, probe_t_coarse);\n    PROBE_COUNT({SLOT['coarse_elems']}, frame->coarse_count);\n    PROBE_T0(probe_t_fine);\n"
                   "    int coarse_sample_idx = nearest_coarse_idx * RAIL_OBS_COARSE_STRIDE;\n", LATTICE)
lat = replace_once(lat, "    float foot_d = (seg_x * rel_y - seg_y * rel_x) / seg_len;\n    if (foot_s < frame->s_low_m || foot_s > frame->s_high_m) {\n        return 0;\n",
                   f"    float foot_d = (seg_x * rel_y - seg_y * rel_x) / seg_len;\n    PROBE_ADD({SLOT['foot_fine']}, probe_t_fine);\n    PROBE_T0(probe_t_tail);\n"
                   f"    if (foot_s < frame->s_low_m || foot_s > frame->s_high_m) {{\n        PROBE_COUNT({SLOT['exit_window']}, 1);\n        return 0;\n", LATTICE)
lat = replace_once(lat, "    if (foot_d * point.curvature >= RAIL_OBS_MAX_D_CURVATURE) {\n        return 0;\n",
                   f"    if (foot_d * point.curvature >= RAIL_OBS_MAX_D_CURVATURE) {{\n        PROBE_COUNT({SLOT['exit_curv']}, 1);\n        return 0;\n", LATTICE)
lat = replace_once(lat, "    float abs_d = fabsf(foot_d);\n    float clear_sq",
                   "    PROBE_T0(probe_t_unique);\n    float abs_d = fabsf(foot_d);\n    float clear_sq", LATTICE)
lat = replace_once(lat, "        if (coarse_dist_sq[coarse_idx] < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {\n            return 0;\n",
                   f"        if (coarse_dist_sq[coarse_idx] < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {{\n"
                   f"            PROBE_ADD({SLOT['foot_unique']}, probe_t_unique);\n            PROBE_COUNT({SLOT['exit_unique']}, 1);\n            return 0;\n", LATTICE)
lat = replace_once(lat, "    float rail_z = frame->car_z;\n    if (rail->lane_count > 0 && !rail->is_straight_fallback) {\n",
                   f"    PROBE_ADD({SLOT['foot_unique']}, probe_t_unique);\n    PROBE_T0(probe_t_z);\n"
                   "    float rail_z = frame->car_z;\n    if (rail->lane_count > 0 && !rail->is_straight_fallback) {\n", LATTICE)
lat = replace_once(lat, "    if (fabsf(z - rail_z) > Z_BUFFER) {\n        return 0;\n    }\n    foot->s_m = foot_s;\n",
                   f"    PROBE_ADD({SLOT['foot_z']}, probe_t_z);\n    if (fabsf(z - rail_z) > Z_BUFFER) {{\n        PROBE_COUNT({SLOT['exit_z']}, 1);\n        return 0;\n    }}\n"
                   f"    PROBE_COUNT({SLOT['foot_ok']}, 1);\n    foot->s_m = foot_s;\n", LATTICE)
lat = replace_once(lat, "    foot->sin_heading = sinf(point.heading);\n    return 1;\n",
                   f"    foot->sin_heading = sinf(point.heading);\n    PROBE_ADD({SLOT['foot_tail']}, probe_t_tail);\n    return 1;\n", LATTICE)
# check internals
lat = wrap_definition(lat, "static int lattice_check_ok(const Drive *env, const Agent *agent, const LatticeCheck *check) {\n",
                      "lattice_check_ok(env, agent, check)", SLOT["check_ok_total"], LATTICE)
lat = replace_once(lat, "    if (!lattice_check_longitudinal_ok(env, agent, check, samples)) {\n        return 0;\n",
                   f"    PROBE_T0(probe_t_pre);\n    int probe_pre_ok = lattice_check_longitudinal_ok(env, agent, check, samples);\n    PROBE_ADD({SLOT['prescreen_total']}, probe_t_pre);\n"
                   f"    if (!probe_pre_ok) {{\n        PROBE_COUNT({SLOT['prescreen_fail']}, 1);\n        return 0;\n", LATTICE)
lat = replace_once(lat, "        LatticeCheckState state = lattice_check_state(env, agent, check, step, s_m, lon);\n",
                   f"        PROBE_T0(probe_t_cs);\n        LatticeCheckState state = lattice_check_state(env, agent, check, step, s_m, lon);\n        PROBE_ADD({SLOT['check_state_full']}, probe_t_cs);\n", LATTICE)
lat = replace_once(lat, "        previous = lattice_check_state(env, agent, check, 0, check->start_s_m, samples[0]);\n",
                   f"        PROBE_T0(probe_t_cs0);\n        previous = lattice_check_state(env, agent, check, 0, check->start_s_m, samples[0]);\n        PROBE_ADD({SLOT['check_state_step0']}, probe_t_cs0);\n", LATTICE)
lat = wrap_definition(lat, "static int lattice_cached_steps_to_cover(const Drive *env, const LatticeCheck *check, float distance_m, LatticeCoverCache *cache) {\n",
                      "lattice_cached_steps_to_cover(env, check, distance_m, cache)", SLOT["cover_steps"], LATTICE)
lat = replace_once(lat, "    return lattice_check_ok(env, agent, &check);\n}\n\n// shortest duration",
                   f"    PROBE_T0(probe_t_lck);\n    int probe_ok = lattice_check_ok(env, agent, &check);\n    PROBE_ADD({SLOT['lat_check_ok']}, probe_t_lck);\n    return probe_ok;\n}}\n\n// shortest duration", LATTICE)
lat = wrap_definition(lat, "static int lattice_urgency_speed_steps(\n    const Drive *env,\n    const Agent *agent,\n    const LatticeContext *ctx,\n    float speed_mps,\n    float frac,\n    int first_steps) {\n",
                      "lattice_urgency_speed_steps(env, agent, ctx, speed_mps, frac, first_steps)", SLOT["urgency_steps"], LATTICE)
lat = replace_once(lat, "        float horizon_s = steps * env->dt;\n        double coefs[6];\n        lattice_quartic_speed_coefs(ctx->lon_sigma0",
                   f"        PROBE_COUNT({SLOT['urgency_iters']}, 1);\n        float horizon_s = steps * env->dt;\n        double coefs[6];\n        lattice_quartic_speed_coefs(ctx->lon_sigma0", LATTICE)
lat = replace_once(lat, "        check->horizon_steps = steps;\n        if (lattice_check_ok(env, agent, check)) {\n",
                   f"        check->horizon_steps = steps;\n        PROBE_T0(probe_t_uck);\n        int probe_uok = lattice_check_ok(env, agent, check);\n        PROBE_ADD({SLOT['check_ok_from_urgency']}, probe_t_uck);\n        if (probe_uok) {{\n", LATTICE)
lat = wrap_definition(lat, "static int lattice_turnaround_offered(\n    Drive *env,\n    struct LatticeAgent *lattice_agent,\n    const Agent *agent,\n    const LatticeContext *ctx) {\n",
                      "lattice_turnaround_offered(env, lattice_agent, agent, ctx)", SLOT["turnaround_offered"], LATTICE)
lat = wrap_definition(lat, "static int lattice_lon_keep_ok(Drive *env, const struct LatticeAgent *lattice_agent, const Agent *agent, const LatticeContext *ctx) {\n",
                      "lattice_lon_keep_ok(env, lattice_agent, agent, ctx)", SLOT["lon_keep_ok"], LATTICE)
lat = replace_once(lat, "        int ok = lattice_build_lon_cell(env, lattice_agent, agent, &ctx, cell, NULL, &candidate, &lon_start);\n",
                   "        PROBE_T0(probe_t_lon);\n        int ok = lattice_build_lon_cell(env, lattice_agent, agent, &ctx, cell, NULL, &candidate, &lon_start);\n"
                   f"        {{\n            int probe_slot = cell < cfg->lon_speed_cell_count ? {SLOT['lon_speed_cell']} : (cell >= cfg->lon_backup_cell_base ? {SLOT['lon_backup_cell']} : {SLOT['lon_stop_cell']});\n"
                   "            PROBE_ADD(probe_slot, probe_t_lon);\n        }\n", LATTICE)
open(LATTICE, "w").write(lat)
print("probes patched", TREE)
