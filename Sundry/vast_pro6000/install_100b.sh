#!/bin/bash
# On the vast box: write the long run's settings and make /root/onstart.sh relaunch it on every box start (no training is started here).
# usage: install_100b.sh <run name> <total steps> <checkpoint interval> <checkpoint keep interval> <wandb group> <tag> <max launches per hour>
set -euo pipefail
STATE_DIR=${STATE_DIR:-/workspace/vast100b}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
ONSTART=${ONSTART:-/root/onstart.sh}
[ "$#" -eq 7 ] || { echo "usage: install_100b.sh <run name> <total steps> <ckpt interval> <ckpt keep> <wandb group> <tag> <max launches per hour>"; exit 1; }
for number in "$2" "$3" "$4" "$7"; do
    [[ "$number" =~ ^[1-9][0-9]*$ ]] || { echo "refusing: '$number' is not a positive integer"; exit 1; }
done
[ $(($4 % $3)) -eq 0 ] || { echo "refusing: checkpoint keep interval must be a multiple of the checkpoint interval"; exit 1; }
if pgrep -f -- "$TRAIN_PROCESS_REGEX" > /dev/null; then
    echo "refusing: training is running; stop it before changing the run settings"
    exit 1
fi
mkdir -p "$STATE_DIR"
cat > "$STATE_DIR/run.env.new" << EOF
RUN_NAME=$1
TOTAL_STEPS=$2
CKPT_INTERVAL=$3
CKPT_KEEP=$4
WANDB_GROUP=$5
TAG=$6
MAX_LAUNCHES_PER_HOUR=$7
CODE_DIR=$CODE_DIR
EOF
mv "$STATE_DIR/run.env.new" "$STATE_DIR/run.env"
ln -sfn "$KIT_DIR/launch_100b.sh" "$STATE_DIR/launch_100b.sh"
ln -sfn "$KIT_DIR/status_100b.sh" "$STATE_DIR/status_100b.sh"
rm -f "$STATE_DIR/HALT"
cat > "$ONSTART.new" << EOF
mkdir -p /workspace && echo "onstart \$(date +%s)" >> /workspace/onstart_marker.log
bash $STATE_DIR/launch_100b.sh >> $STATE_DIR/onstart_launch.log 2>&1
EOF
cat "$ONSTART.new" > "$ONSTART"
rm "$ONSTART.new"
echo "settings ($STATE_DIR/run.env):"
sed 's/^/  /' "$STATE_DIR/run.env"
echo "$ONSTART now:"
sed 's/^/  /' "$ONSTART"
