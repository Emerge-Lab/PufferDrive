#!/bin/bash
# Dry-launch the entdecay SPS run with the MPS launch (job script only, nothing submitted); then check it against entdecay's job script.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/params.sh"
mkdir -p "$KIT"
EXISTING=$(ls -d /scratch/ag11023/experiments/${PREFIX}_* 2>/dev/null || true)
[ -z "$EXISTING" ] || { echo "refusing: $EXISTING exists (delete a stale dry run that holds only sbatch_*.sh)"; exit 1; }
# shellcheck disable=SC2086
"$MAIN_TREE/scripts/launch_fairshare.py" --dry --name "$RUN_NAME" --prefix "$PREFIX" --nice "$NICE" \
    --main "puffer train $MAIN_CONFIG" --constraint "$CONSTRAINT" --accounts $ACCOUNTS \
    --program-config "$MAIN_TREE/scripts/cluster_configs/$PROGRAM_CONFIG" \
    --compute-config "$MAIN_TREE/scripts/cluster_configs/$COMPUTE_CONFIG" \
    --total-timesteps "$STEPS" -- $RCP_OVERRIDES $ENT_OVERRIDES | tee "$KIT/dry_run.txt"
SCRIPT=$(ls /scratch/ag11023/experiments/${PREFIX}_*/sbatch_${PREFIX}_*.sh)
BUILD_LINE="python setup.py build_ext --inplace --force"
for LINE in "$BUILD_LINE" "$ENT_TRAP_LINE" "$ENT_HEARTBEAT_LINE"; do
    [ "$(grep -c -x -F "$LINE" "$SCRIPT")" = 1 ] || { echo "refusing: expected exactly one line '$LINE' in $SCRIPT"; exit 1; }
done
python3 - "$SCRIPT" "$BUILD_LINE" "$ENT_TRAP_LINE" "$ENT_HEARTBEAT_LINE" "$MPS_LINES_FILE" "$MPS_TRAP_LINE" <<'PY'
import sys
path, build, trap, heartbeat, mps_file, mps_trap = sys.argv[1:7]
lines = open(path).read().split("\n")
lines.remove(build)
idx = lines.index(trap)
lines[idx + 1:idx + 1] = ["", build]
lines[lines.index(trap)] = mps_trap
idx = lines.index(heartbeat)
lines[idx:idx + 1] = open(mps_file).read().rstrip("\n").split("\n")
open(path, "w").write("\n".join(lines).replace("\n\n\n", "\n\n"))
PY
echo "run|$RUN_NAME|$PREFIX|$NICE|$SCRIPT" > "$KIT/dry_scripts_run.txt"
cp "$SCRIPT" "$KIT/sbatch_dry_run.sh"
echo "script $SCRIPT"
python3 "$HERE/same_as_ent_mps.py" "$ENT_SCRIPT" "$SCRIPT" "$ENT_RUN_NAME" "$ENT_PREFIX" "$RUN_NAME" "$PREFIX" "$ENT_CONSTRAINT" "$CONSTRAINT" "$MPS_LINES_FILE" "$ENT_HEARTBEAT_LINE" "$ENT_TRAP_LINE" "$MPS_TRAP_LINE" "$ENT_NICE" "$NICE" | tee "$KIT/same_as_ent.txt"
