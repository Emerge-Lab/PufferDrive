#!/bin/bash
# On the vast box: start or resume the option-B long run unless it is finished, running, halted, or relaunching too often.
# Called by /root/onstart.sh on every box start, by watch_100b.sh from Torch, or by hand; settings come from $STATE_DIR/run.env.
STATE_DIR=${STATE_DIR:-/workspace/vast100b}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
source "$STATE_DIR/run.env"
RUN_DIR=$WORK_DIR/runs_100b/$RUN_NAME
LOG=$STATE_DIR/launcher.log
LAUNCHES=$STATE_DIR/launches.tsv
NETWORK_WAIT_SECONDS=120
ALIVE_CHECK_SECONDS=${ALIVE_CHECK_SECONDS:-30}

log() {
    echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"
}

mkdir -p "$STATE_DIR" "$RUN_DIR"
exec 9> "$STATE_DIR/launch.lock"
if ! flock -n 9; then
    log "another launcher holds the lock; nothing to do"
    exit 0
fi
if [ -e "$STATE_DIR/HALT" ]; then
    log "HALT present ($(cat "$STATE_DIR/HALT")); not launching"
    exit 0
fi
if [ -e "$RUN_DIR/final_model.pt" ]; then
    log "run $RUN_NAME is finished (final_model.pt exists); not launching"
    exit 0
fi
if pgrep -f -- "$TRAIN_PROCESS_REGEX" > /dev/null; then
    log "training already running (pid $(pgrep -o -f -- "$TRAIN_PROCESS_REGEX")); nothing to do"
    exit 0
fi

now=$(date +%s)
recent_launches=0
launch_index=1
if [ -f "$LAUNCHES" ]; then
    recent_launches=$(awk -v since=$((now - 3600)) '$1 >= since' "$LAUNCHES" | wc -l)
    launch_index=$(($(wc -l < "$LAUNCHES") + 1))
fi
if [ "$recent_launches" -ge "$MAX_LAUNCHES_PER_HOUR" ]; then
    echo "$recent_launches launches in the hour before $(date -u +%FT%TZ)" > "$STATE_DIR/HALT"
    log "HALT: $recent_launches launches in the last hour (limit $MAX_LAUNCHES_PER_HOUR); remove $STATE_DIR/HALT to allow launches"
    exit 1
fi

waited=0
until getent hosts api.wandb.ai > /dev/null; do
    if [ "$waited" -ge "$NETWORK_WAIT_SECONDS" ]; then
        log "api.wandb.ai does not resolve after ${NETWORK_WAIT_SECONDS}s; not launching"
        exit 1
    fi
    sleep 5
    waited=$((waited + 5))
done
setup_box >> "$LOG" 2>&1
build_extension >> "$LOG" 2>&1

cmd=(
    "$VENV/bin/torchrun" --standalone --nproc_per_node "$NUM_GPUS" -m pufferlib.pufferl train puffer_drive_spline_werling_hybrid
    "${RECIPE[@]}" vec.num_envs=20 env.num_agents=256 train.minibatch_size=16384 train.max_minibatch_size=16384
    train.total_timesteps="$TOTAL_STEPS" train.checkpoint_interval="$CKPT_INTERVAL" train.checkpoint_keep_interval="$CKPT_KEEP"
    wandb=true wandb_project=pufferdrive wandb_group="$WANDB_GROUP" run_name="$RUN_NAME" tag="$TAG" train.data_dir="$RUN_DIR"
)
export PYTHONPATH=$CODE_DIR WANDB_DIR=$RUN_DIR
launch_log=$RUN_DIR/launch_${launch_index}.log
# fd 9 (the lock) is closed for training so the lock ends with this script
(cd "$CODE_DIR" && exec setsid nohup "${cmd[@]}" > "$launch_log" 2>&1 < /dev/null 9>&-) &
pid=$!
printf '%s\t%s\t%s\n' "$(date +%s)" "$launch_index" "$pid" >> "$LAUNCHES"
log "launch $launch_index of $RUN_NAME: pid $pid, log $launch_log"
sleep "$ALIVE_CHECK_SECONDS"
if ! kill -0 "$pid" 2> /dev/null; then
    log "launch $launch_index exited within ${ALIVE_CHECK_SECONDS}s; last lines:"
    tail -20 "$launch_log" | tee -a "$LOG"
    exit 1
fi
log "launch $launch_index alive after ${ALIVE_CHECK_SECONDS}s"
