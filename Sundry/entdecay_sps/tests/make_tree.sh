#!/bin/bash
# make_tree.sh <name> <commit|worktree> [timed]: scratch tree from a commit (git archive) or the worktree's current tracked files
set -euo pipefail
K=/scratch/ag11023/tmp/claude/entdecay_sps
WT=/scratch/ag11023/EMERGE/PufferDrive_entdecay_sps
NAME=$1; SOURCE=$2; TIMED=${3:-}
PATHS="pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts tests"
rm -rf "$K/trees/$NAME"; mkdir -p "$K/trees/$NAME"
if [ "$SOURCE" = worktree ]; then
    git -C "$WT" ls-files $PATHS | tar -C "$WT" -cf - -T - | tar -C "$K/trees/$NAME" -xf -
    git -C "$WT" diff HEAD > "$K/trees/$NAME/WORKTREE_DIFF.patch"
    git -C "$WT" rev-parse HEAD > "$K/trees/$NAME/BASE_COMMIT"
else
    git -C "$WT" archive "$SOURCE" $PATHS | tar -x -C "$K/trees/$NAME"
    git -C "$WT" rev-parse "$SOURCE" > "$K/trees/$NAME/COMMIT"
fi
if [ "$TIMED" = timed ]; then
    python3 "$K/scripts/patch_timers.py" "$K/trees/$NAME" hybrid
    python3 "$K/scripts/patch_timers2.py" "$K/trees/$NAME" hybrid
fi
echo "tree $NAME from $SOURCE $TIMED"
