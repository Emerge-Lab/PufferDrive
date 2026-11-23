"""Round 2 on top of patch_timers.py: time the blocks inside each mask function and count candidate builder/checker calls."""
import sys

TREE, DESIGN = sys.argv[1], sys.argv[2]
DRIVE = f"{TREE}/pufferlib/ocean/drive/drive.h"
LATTICE = f"{TREE}/pufferlib/ocean/drive/lattice.h"
EXTRA_SLOTS = ["lt_stop_checks", "lt_lon_cells", "lt_lat_rows", "lt_keep_column", "lt_row_keep_caps", "lt_row_targets",
               "ent_lat_block", "ent_lon_block", "ent_keep_turn", "n_build_lattice_lt_lon", "n_lattice_lt_lon_ok",
               "n_lattice_lt_lat_cell", "n_lattice_build_lat_cell", "n_lattice_lat_cell_ok", "n_lattice_build_lon_cell",
               "n_lattice_lt_row_target"]


def replace_once(text, old, new, path):
    count = text.count(old)
    if count != 1:
        sys.exit(f"anchor found {count} times in {path}: {old!r}")
    return text.replace(old, new)


def count_on_entry(text, signature_start, slot, path):
    if text.count(signature_start) != 1:
        sys.exit(f"signature found {text.count(signature_start)} times in {path}: {signature_start!r}")
    begin = text.index(signature_start)
    body = text.index(") {\n", begin) + len(") {\n")
    return text[:body] + f"    sps_add({slot}, 0.0);\n" + text[body:]


def time_span(text, start_anchor, end_anchor, slot, var, path):
    text = replace_once(text, start_anchor, f"    double {var} = sps_now();\n" + start_anchor, path)
    return replace_once(text, end_anchor, end_anchor + f"    sps_add({slot}, sps_now() - {var});\n", path)


drive = open(DRIVE).read()
for old, new in (("static double sps_phase_s[16];", "static double sps_phase_s[32];"),
                 ("static long sps_phase_calls[16];", "static long sps_phase_calls[32];"),
                 ("static const char *sps_phase_names[16] = {", "static const char *sps_phase_names[32] = {"),
                 ('"move_lattice_agent"};', '"move_lattice_agent", ' + ", ".join(f'"{name}"' for name in EXTRA_SLOTS) + "};"),
                 ("for (int slot = 0; slot < 16; slot++) {", "for (int slot = 0; slot < 32; slot++) {")):
    drive = replace_once(drive, old, new, DRIVE)
open(DRIVE, "w").write(drive)

lattice = open(LATTICE).read()
if DESIGN == "lane_target":
    lattice = time_span(lattice, "    int stop_valid[LATTICE_LT_URGENCIES];\n",
                        "    lattice_lt_stop_exemption(env, lattice_agent, agent, &ctx, motion_gear, &lon_start, stop_valid);\n",
                        16, "sps_t_stop", LATTICE)
    lattice = time_span(lattice, "    lattice_lt_mask_lon_cells(\n",
                        "        keep_bits,\n        rail_bits);\n", 17, "sps_t_loncells", LATTICE)
    lattice = time_span(lattice, "    for (int row = 0; row < LATTICE_LT_ROWS; row++) {\n        lattice_lt_lat_row(",
                        "        lattice_lt_lat_row(env, lattice_agent, agent, &ctx, row, motion_gear, keep_bits, rail_bits);\n    }\n",
                        18, "sps_t_latrows", LATTICE)
    lattice = time_span(lattice, "    lattice_lt_lon_keep_column(env, lattice_agent, agent, &ctx, motion_gear, row_keep, &lon_start);\n",
                        "    lattice_lt_lon_keep_column(env, lattice_agent, agent, &ctx, motion_gear, row_keep, &lon_start);\n",
                        19, "sps_t_keepcol", LATTICE)
    lattice = time_span(lattice, "    LatticeLtStoredSets stored_sets;\n    lattice_lt_keep_caps(\n",
                        "        keep_bits,\n        &stored_sets);\n", 20, "sps_t_keepcaps", LATTICE)
    lattice = time_span(lattice, "    int slot_facing_count = menu->valid ? menu->slot_count * LATTICE_LT_FACINGS : 0;\n",
                        "            keep_min,\n            &stored_sets);\n    }\n", 21, "sps_t_rowtargets", LATTICE)
    for signature, slot in (("static int build_lattice_lt_lon(\n", 25), ("static int lattice_lt_lon_ok(\n", 26),
                            ("static void lattice_lt_row_target(\n", 31)):
        lattice = count_on_entry(lattice, signature, slot, LATTICE)
    lt_lat_cell = [line for line in lattice.splitlines(keepends=True) if line.startswith("static ") and " lattice_lt_lat_cell(" in line]
    if len(lt_lat_cell) != 1:
        sys.exit(f"lattice_lt_lat_cell definitions found: {lt_lat_cell}")
    lattice = count_on_entry(lattice, lt_lat_cell[0][:-1], 27, LATTICE)
else:
    lattice = time_span(lattice, "    int must_return = 0;\n    if (lattice_agent->has_reference) {\n",
                        "    mask[lat_gate + LATTICE_GATE_KEEP] = (unsigned char) !(must_return && any_lat);\n",
                        22, "sps_t_entlat", LATTICE)
    lattice = time_span(lattice, "    struct LatticeCheckStart lon_start = {0};\n",
                        "        lattice_agent->lon_cell_steps[cell] = (short) (candidate.end_step - candidate.start_step);\n        any_lon |= ok;\n    }\n",
                        23, "sps_t_entlon", LATTICE)
    lattice = time_span(lattice, "    if (cfg->turnaround && lattice_turnaround_offered(env, lattice_agent, agent, &ctx)) {\n        mask[lon_cells + cfg->lon_turn_cell] = 1;\n",
                        "    mask[lon_gate + LATTICE_GATE_KEEP] = (unsigned char) lattice_lon_keep_ok(env, lattice_agent, agent, &ctx);\n",
                        24, "sps_t_entkeep", LATTICE)
for signature, slot in (("static int lattice_build_lat_cell(Drive *env,", 28), ("static int lattice_lat_cell_ok(Drive *env,", 29),
                        ("static int lattice_build_lon_cell(\n", 30)):
    lattice = count_on_entry(lattice, signature, slot, LATTICE)
open(LATTICE, "w").write(lattice)
print("round 2 patched", TREE, DESIGN)
