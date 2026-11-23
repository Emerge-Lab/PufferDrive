#!/bin/bash
# Isolated launch of the entdecay SPS run: the run's code dir is a git archive of the tested full sha, then a main job
# plus N continuations, each afterany on the previous one. CHECK_ONLY=1 runs every guard on a throwaway archive, submits nothing.
# usage: launch_isolated_ent_sps.sh <worktree> <full sha> <script> <account> <nice> <time min> <continuations> "<required>" "<forbidden>"
set -euo pipefail
WORKTREE=$1; COMMIT=$2; SCRIPT=$3; ACCOUNT=$4; NICE=$5; TIME=$6; CONTINUATIONS=$7; REQUIRED=$8; FORBIDDEN=$9
ENT_COMMIT=6d807a6ca6e30218d44bc9090240b72a9a01acee
ARCHIVE_PATHS="pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts"
ALLOWED_CHANGES='^(pufferlib/ocean/drive/lattice\.h|pufferlib/ocean/drive/constants\.h|pufferlib/pufferl\.py|pufferlib/ocean/torch\.py|tests/drive/test_drive_spline_werling\.c|tests/unit_tests/test_[a-z_]+\.py|Sundry/entdecay_sps/.*)$'
SAVE_DIR=$(dirname "$SCRIPT")
CODE="$SAVE_DIR/code"
FULL_COMMIT=$(git -C "$WORKTREE" rev-parse --verify "$COMMIT^{commit}")
[ "$FULL_COMMIT" = "$COMMIT" ] || { echo "refusing: pass the full SHA ($FULL_COMMIT)"; exit 1; }
git -C "$WORKTREE" merge-base --is-ancestor "$ENT_COMMIT" "$FULL_COMMIT" || { echo "refusing: $FULL_COMMIT does not descend from entdecay $ENT_COMMIT"; exit 1; }
OUTSIDE=$(git -C "$WORKTREE" diff --name-only "$ENT_COMMIT" "$FULL_COMMIT" | grep -v -E "$ALLOWED_CHANGES" || true)
[ -z "$OUTSIDE" ] || { echo "refusing: $FULL_COMMIT changes files outside the SPS changes: $OUTSIDE"; exit 1; }
git -C "$WORKTREE" diff --quiet "$ENT_COMMIT" "$FULL_COMMIT" -- pufferlib/config scripts || { echo "refusing: configs or scripts differ from entdecay"; exit 1; }
[ ! -e "$CODE" ] || { echo "refusing: $CODE already exists"; exit 1; }
[ ! -e "$SAVE_DIR/trainer_state.pt" ] || { echo "refusing: $SAVE_DIR already has a trainer_state.pt"; exit 1; }
[ ! -e "$SAVE_DIR/jobs.txt" ] || { echo "refusing: $SAVE_DIR already has a jobs.txt"; exit 1; }
grep -q "^cd $CODE\$" "$SCRIPT" || { echo "refusing: $SCRIPT does not cd into $CODE"; exit 1; }
grep -q "^#SBATCH --account=$ACCOUNT\$" "$SCRIPT" || { echo "refusing: account in $SCRIPT is not $ACCOUNT"; exit 1; }
grep -q "^#SBATCH --nice=$NICE\$" "$SCRIPT" || { echo "refusing: nice in $SCRIPT is not $NICE"; exit 1; }
grep -q "^#SBATCH --time=$TIME\$" "$SCRIPT" || { echo "refusing: time in $SCRIPT is not $TIME"; exit 1; }
TRAP_LINE=$(grep -n -F "trap 'kill \$HEARTBEAT_PID" "$SCRIPT" | cut -d: -f1)
BUILD_LINE=$(grep -n -x -F "python setup.py build_ext --inplace --force" "$SCRIPT" | cut -d: -f1)
[ -n "$TRAP_LINE" ] && [ -n "$BUILD_LINE" ] && [ "$BUILD_LINE" -gt "$TRAP_LINE" ] || { echo "refusing: the build line must follow the heartbeat trap (as in entdecay's script)"; exit 1; }
[ "$(grep -c "^puffer train " "$SCRIPT")" = 1 ] || { echo "refusing: expected exactly one training command"; exit 1; }
for TOKEN in $REQUIRED; do
    grep -q -E -- " ${TOKEN}( |\$)" "$SCRIPT" || { echo "refusing: training command lacks $TOKEN"; exit 1; }
done
for TOKEN in $FORBIDDEN; do
    ! grep -q -F -- "$TOKEN" "$SCRIPT" || { echo "refusing: training command contains $TOKEN"; exit 1; }
done

check_code_dir() {
    local code_dir=$1
    local expected actual
    expected=$(git -C "$WORKTREE" ls-tree -r --name-only "$FULL_COMMIT" $ARCHIVE_PATHS | wc -l)
    actual=$(cd "$code_dir" && find . -type f | wc -l)
    [ "$expected" = "$actual" ] || { echo "refusing: archive has $actual files, commit has $expected"; return 1; }
    [ ! -L "$code_dir/pufferlib" ] && [ ! -L "$code_dir/setup.py" ] && [ ! -L "$code_dir/scripts" ] || { echo "refusing: symlink in code dir"; return 1; }
    local yaml="$code_dir/pufferlib/config/puffer_drive.yaml"
    for pattern in "  reward_velocity_scale: 1.0" "  obs_rail_frame: false" "  ent_coef_anneal_end_step: 0" "  ent_coef_final: 0.0"; do
        grep -q -x -F "$pattern" "$yaml" || { echo "refusing: archive puffer_drive.yaml lacks '$pattern'"; return 1; }
    done
    for config in pufferlib/config/puffer_drive.yaml pufferlib/config/puffer_drive_spline_werling.yaml pufferlib/config/puffer_drive_spline_werling_hybrid.yaml scripts/gpu_heartbeat.py; do
        git -C "$WORKTREE" show "$ENT_COMMIT:$config" | cmp -s - "$code_dir/$config" || { echo "refusing: archive $config differs from entdecay's"; return 1; }
    done
    grep -q "self.ent_coef_now \* entropy_loss" "$code_dir/pufferlib/pufferl.py" || { echo "refusing: archive loss does not use the scheduled ent_coef"; return 1; }
    grep -q "^} LatticeSpeedPlanMemo;" "$code_dir/pufferlib/ocean/drive/lattice.h" || { echo "refusing: archive lattice.h lacks the speed plan memo"; return 1; }
    grep -q "^def register_shared_observations" "$code_dir/pufferlib/pufferl.py" || { echo "refusing: archive pufferl.py lacks the shared observation registration"; return 1; }
    grep -q "^class AutocastLayerNorm" "$code_dir/pufferlib/ocean/torch.py" || { echo "refusing: archive torch.py lacks AutocastLayerNorm"; return 1; }
    echo "archive $FULL_COMMIT: $actual files, configs and heartbeat identical to entdecay's, SPS changes present"
}

if [ "${CHECK_ONLY:-0}" = 1 ]; then
    CHECK_DIR=$(mktemp -d "${TMPDIR:-/scratch/ag11023/tmp}/ent_sps_check.XXXXXX")
    git -C "$WORKTREE" archive "$FULL_COMMIT" $ARCHIVE_PATHS | tar -x -C "$CHECK_DIR"
    if check_code_dir "$CHECK_DIR"; then STATUS=0; else STATUS=1; fi
    rm -rf "$CHECK_DIR"
    [ "$STATUS" = 0 ] || exit 1
    echo "guards pass for $SCRIPT at $FULL_COMMIT (CHECK_ONLY: nothing archived into the run dir, nothing submitted)"
    exit 0
fi
mkdir -p "$CODE"
git -C "$WORKTREE" archive "$FULL_COMMIT" $ARCHIVE_PATHS | tar -x -C "$CODE"
echo "$FULL_COMMIT" > "$SAVE_DIR/COMMIT"
git -C "$WORKTREE" log -1 --stat "$FULL_COMMIT" > "$SAVE_DIR/COMMIT_INFO"
check_code_dir "$CODE"
PREV=$(sbatch --parsable --time="$TIME" "$SCRIPT" | cut -d';' -f1)
echo "main $PREV" | tee "$SAVE_DIR/jobs.txt"
for i in $(seq "$CONTINUATIONS"); do
    PREV=$(sbatch --parsable --time="$TIME" --account="$ACCOUNT" --nice="$NICE" --dependency=afterany:"$PREV" "$SCRIPT" | cut -d';' -f1)
    echo "continuation $i $PREV" | tee -a "$SAVE_DIR/jobs.txt"
done
echo "commit $FULL_COMMIT dir $SAVE_DIR"
