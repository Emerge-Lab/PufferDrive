#!/bin/bash
# On the vast box: key=value state of the long run for watch_100b.sh (training process, finished, halted, launches, checkpoint, disk).
STATE_DIR=${STATE_DIR:-/workspace/vast100b}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
source "$STATE_DIR/run.env"
RUN_DIR=$WORK_DIR/runs_100b/$RUN_NAME
LAUNCHES=$STATE_DIR/launches.tsv

echo "run_name=$RUN_NAME"
echo "training_running=$(pgrep -f -- "$TRAIN_PROCESS_REGEX" > /dev/null && echo 1 || echo 0)"
echo "finished=$([ -e "$RUN_DIR/final_model.pt" ] && echo 1 || echo 0)"
echo "halted=$([ -e "$STATE_DIR/HALT" ] && echo 1 || echo 0)"
echo "launches=$([ -f "$LAUNCHES" ] && wc -l < "$LAUNCHES" || echo 0)"
echo "checkpoint_unix=$(stat -c %Y "$RUN_DIR/trainer_state.pt" 2> /dev/null || echo 0)"
echo "checkpoint_bytes=$(stat -c %s "$RUN_DIR/trainer_state.pt" 2> /dev/null || echo 0)"
echo "disk_free_gb=$(df -BG --output=avail "$RUN_DIR" 2> /dev/null | tail -1 | tr -dc 0-9)"
echo "box_unix=$(date +%s)"
