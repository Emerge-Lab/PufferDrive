"""Analysis-only: dump every DUMP_EVERY-th car's rail-obs frame and its foot queries to $RAIL_DUMP_PATH.
Record: int32 sample_count, float s_start_m, x[n], y[n], heading[n], curvature[n], s_low, s_high, car_z, car_x, car_y,
int32 query_count, query_count x (x, y, z). usage: patch_dump.py <tree>"""
import sys

TREE = sys.argv[1]
LATTICE = f"{TREE}/pufferlib/ocean/drive/lattice.h"
DRIVE = f"{TREE}/pufferlib/ocean/drive/drive.h"
DUMP_BLOCK = """
#define RAIL_DUMP_EVERY 37
#define RAIL_DUMP_MAX_CARS 6000
static FILE *rail_dump_file;
static int rail_dump_active;
static long rail_dump_car_counter;
static long rail_dump_cars;
static int rail_dump_query_count;
static float rail_dump_queries[3 * 256];
"""


def replace_once(text, old, new, path):
    count = text.count(old)
    if count != 1:
        sys.exit(f"anchor found {count} times in {path}: {old!r}")
    return text.replace(old, new)


lat = open(LATTICE).read()
lat = replace_once(lat, "typedef struct {\n    float s_m;\n    float d_m;\n    float cos_heading;\n    float sin_heading;\n} LatticeRailFoot;\n",
                   DUMP_BLOCK + "typedef struct {\n    float s_m;\n    float d_m;\n    float cos_heading;\n    float sin_heading;\n} LatticeRailFoot;\n", LATTICE)
lat = replace_once(lat, "    LatticeRailFoot *foot) {\n    const struct LatticeRail *rail = frame->rail;\n",
                   "    LatticeRailFoot *foot) {\n    const struct LatticeRail *rail = frame->rail;\n"
                   "    if (rail_dump_active && rail_dump_query_count < 256) {\n"
                   "        rail_dump_queries[3 * rail_dump_query_count] = x;\n"
                   "        rail_dump_queries[3 * rail_dump_query_count + 1] = y;\n"
                   "        rail_dump_queries[3 * rail_dump_query_count + 2] = z;\n"
                   "        rail_dump_query_count++;\n    }\n", LATTICE)
open(LATTICE, "w").write(lat)

drive = open(DRIVE).read()
drive = replace_once(drive, "    build_lattice_rail_obs_frame(rail, ego->sim_z, s_min_m, s_max_m, &frame);\n",
                     "    build_lattice_rail_obs_frame(rail, ego->sim_z, s_min_m, s_max_m, &frame);\n"
                     "    if (rail_dump_file == NULL && getenv(\"RAIL_DUMP_PATH\") != NULL) {\n"
                     "        rail_dump_file = fopen(getenv(\"RAIL_DUMP_PATH\"), \"wb\");\n    }\n"
                     "    rail_dump_active = rail_dump_file != NULL && rail_dump_cars < RAIL_DUMP_MAX_CARS && rail_dump_car_counter++ % RAIL_DUMP_EVERY == 0;\n"
                     "    rail_dump_query_count = 0;\n", DRIVE)
drive = replace_once(drive, "    assert(obs_idx == end_idx);\n    return obs_idx;\n}\n\nstatic void compute_observations",
                     "    if (rail_dump_active) {\n"
                     "        int n = rail->sample_count;\n"
                     "        fwrite(&n, sizeof n, 1, rail_dump_file);\n"
                     "        fwrite(&rail->s_start_m, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(rail->x, sizeof(float), n, rail_dump_file);\n"
                     "        fwrite(rail->y, sizeof(float), n, rail_dump_file);\n"
                     "        fwrite(rail->heading, sizeof(float), n, rail_dump_file);\n"
                     "        fwrite(rail->curvature, sizeof(float), n, rail_dump_file);\n"
                     "        fwrite(&frame.s_low_m, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(&frame.s_high_m, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(&frame.car_z, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(&ego->sim_x, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(&ego->sim_y, sizeof(float), 1, rail_dump_file);\n"
                     "        fwrite(&rail_dump_query_count, sizeof(int), 1, rail_dump_file);\n"
                     "        fwrite(rail_dump_queries, sizeof(float), 3 * rail_dump_query_count, rail_dump_file);\n"
                     "        fflush(rail_dump_file);\n"
                     "        rail_dump_cars++;\n"
                     "        rail_dump_active = 0;\n    }\n"
                     "    assert(obs_idx == end_idx);\n    return obs_idx;\n}\n\nstatic void compute_observations", DRIVE)
open(DRIVE, "w").write(drive)
print("dump patched", TREE)
