"""Analysis-only, on top of patch_probe.py: duplicate (speed, steps) urgency checks / coefficient evaluations within one
mask call, and the lon/lat block cost of exactly-stopped cars. usage: patch_probe2.py <tree>"""
import sys

TREE = sys.argv[1]
LATTICE = f"{TREE}/pufferlib/ocean/drive/lattice.h"
DRIVE = f"{TREE}/pufferlib/ocean/drive/drive.h"


def replace_once(text, old, new, path):
    count = text.count(old)
    if count != 1:
        sys.exit(f"anchor found {count} times in {path}: {old!r}")
    return text.replace(old, new)


drive = open(DRIVE).read()
drive = replace_once(drive, '"spare40", "spare41", "spare42", "spare43", "spare44", "spare45", "spare46", "spare47"',
                     '"dup_urgency_check", "dup_urgency_coef", "stopped_mask_calls", "stopped_lon_block", "moving_lon_block", "stopped_lat_block", "moving_lat_block", "urgency_check_fail"', DRIVE)
open(DRIVE, "w").write(drive)

lat = open(LATTICE).read()
assert lat.count("static int lattice_urgency_speed_steps_inner(") == 2
lat = lat.replace("static int lattice_urgency_speed_steps_inner(",
                  "static unsigned probe_seen_check[64][64];\nstatic unsigned probe_seen_coef[64][64];\nstatic unsigned probe_mask_epoch = 1;\n"
                  "static int lattice_urgency_speed_steps_inner(", 1)
lat = replace_once(lat, "        PROBE_COUNT(13, 1);\n        float horizon_s = steps * env->dt;\n",
                   "        PROBE_COUNT(13, 1);\n        if (probe_seen_coef[(int) speed_mps][steps] == probe_mask_epoch) {\n            PROBE_COUNT(41, 1);\n        }\n"
                   "        probe_seen_coef[(int) speed_mps][steps] = probe_mask_epoch;\n        float horizon_s = steps * env->dt;\n", LATTICE)
lat = replace_once(lat, "        PROBE_T0(probe_t_uck);\n        int probe_uok = lattice_check_ok(env, agent, check);\n        PROBE_ADD(14, probe_t_uck);\n",
                   "        PROBE_T0(probe_t_uck);\n        int probe_uok = lattice_check_ok(env, agent, check);\n        PROBE_ADD(14, probe_t_uck);\n"
                   "        if (probe_seen_check[(int) speed_mps][steps] == probe_mask_epoch) {\n            probe_cycles[40] += __rdtsc() - probe_t_uck;\n            PROBE_COUNT(40, 1);\n        }\n"
                   "        probe_seen_check[(int) speed_mps][steps] = probe_mask_epoch;\n        PROBE_COUNT(47, !probe_uok);\n", LATTICE)
lat = replace_once(lat, "    LatticeContext ctx = lattice_make_context(env, lattice_agent, agent, now_step);\n    int lat_gate",
                   "    probe_mask_epoch++;\n    LatticeContext ctx = lattice_make_context(env, lattice_agent, agent, now_step);\n    PROBE_COUNT(42, ctx.stopped_exactly);\n    int lat_gate", LATTICE)
lat = replace_once(lat, "    double sps_t_entlat = sps_now();\n", "    double sps_t_entlat = sps_now();\n    PROBE_T0(probe_t_latblock);\n", LATTICE)
lat = replace_once(lat, "    sps_add(22, sps_now() - sps_t_entlat);\n",
                   "    sps_add(22, sps_now() - sps_t_entlat);\n    if (ctx.stopped_exactly) {\n        PROBE_ADD(45, probe_t_latblock);\n    } else {\n        PROBE_ADD(46, probe_t_latblock);\n    }\n", LATTICE)
lat = replace_once(lat, "    double sps_t_entlon = sps_now();\n", "    double sps_t_entlon = sps_now();\n    PROBE_T0(probe_t_lonblock);\n", LATTICE)
lat = replace_once(lat, "    sps_add(23, sps_now() - sps_t_entlon);\n",
                   "    sps_add(23, sps_now() - sps_t_entlon);\n    if (ctx.stopped_exactly) {\n        PROBE_ADD(43, probe_t_lonblock);\n    } else {\n        PROBE_ADD(44, probe_t_lonblock);\n    }\n", LATTICE)
open(LATTICE, "w").write(lat)
print("probe2 patched", TREE)
