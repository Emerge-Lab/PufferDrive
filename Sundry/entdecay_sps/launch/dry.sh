#!/bin/bash
# Dry-launch the entdecay SPS run (job script only, nothing submitted), then check it against entdecay's job script.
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
TRAP_LINE="trap 'kill \$HEARTBEAT_PID 2>/dev/null || true' EXIT"
[ "$(grep -c -x -F "$BUILD_LINE" "$SCRIPT")" = 1 ] && [ "$(grep -c -x -F "$TRAP_LINE" "$SCRIPT")" = 1 ] || { echo "refusing: expected one build line and one trap line in $SCRIPT"; exit 1; }
# entdecay's launched script builds after the heartbeat starts; launch_cluster.sh now writes the build line before it
python3 - "$SCRIPT" "$BUILD_LINE" "$TRAP_LINE" <<'PY'
import sys
path, build, trap = sys.argv[1:4]
lines = open(path).read().split("\n")
lines.remove(build)
idx = lines.index(trap)
lines[idx + 1:idx + 1] = ["", build]
open(path, "w").write("\n".join(lines).replace("\n\n\n", "\n\n"))
PY
echo "run|$RUN_NAME|$PREFIX|$NICE|$SCRIPT" > "$KIT/dry_scripts_run.txt"
cp "$SCRIPT" "$KIT/sbatch_dry_run.sh"
echo "script $SCRIPT"
python3 "$HERE/same_as_ent.py" "$ENT_SCRIPT" "$SCRIPT" "$ENT_RUN_NAME" "$ENT_PREFIX" "$RUN_NAME" "$PREFIX" | tee "$KIT/same_as_ent.txt"
