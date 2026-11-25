#!/bin/bash
# Run on the Torch login node: copy code c272264c + this kit to a vast box and install the W&B credential there (never printed).
# usage: push_to_box.sh <user@host> <ssh port>
set -euo pipefail
TARGET=$1
PORT=$2
CODE_COMMIT=c272264c44401c07dfb6ba344e7cf7e4ac888f76
CODE_PATHS=(pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts)
KIT_ABS=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$KIT_ABS" rev-parse --show-toplevel)
KIT=${KIT_ABS#"$REPO"/}
git -C "$REPO" diff --quiet "$CODE_COMMIT" HEAD -- "${CODE_PATHS[@]}" || { echo "refusing: HEAD code differs from $CODE_COMMIT"; exit 1; }
# git archive ships committed files only, so an uncommitted or untracked kit file would silently be missing on the box
[ -z "$(git -C "$REPO" status --porcelain -- "$KIT")" ] || { echo "refusing: commit the kit first ($KIT has uncommitted or untracked files)"; exit 1; }
grep -q "^machine api.wandb.ai" ~/.netrc || { echo "refusing: no api.wandb.ai entry in ~/.netrc"; exit 1; }
DEST=/workspace/pd_$(git -C "$REPO" rev-parse --short=8 HEAD)
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "$TARGET")

git -C "$REPO" archive --format=tar.gz HEAD "${CODE_PATHS[@]}" "$KIT" | "${SSH[@]}" "mkdir -p $DEST && tar -xzf - -C $DEST && echo $CODE_COMMIT > $DEST/CODE_COMMIT"
awk '/^machine /{keep = ($2 == "api.wandb.ai")} keep' ~/.netrc | "${SSH[@]}" "bash $DEST/$KIT/install_netrc.sh"
echo "code + kit in $TARGET:$DEST, W&B credential installed in the box's ~/.netrc"
echo "next: ssh -p $PORT $TARGET, then run $DEST/$KIT/step1_wiring.sh, step2_strong.sh, step3_weak.sh in order"
