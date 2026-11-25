#!/bin/bash
# Sourced by the step scripts: box setup, preflight, and smoke runs of the 20B entdecay recipe on NUM_GPUS GPUs (RTX PRO 6000 box).
set -euo pipefail

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=$(cd "$KIT_DIR/../.." && pwd)
WORK_DIR=${WORK_DIR:-/workspace}
VENV=${VENV:-$WORK_DIR/venv_pd}
# a training launch's command line starts "<interpreter> <venv>/bin/torchrun --standalone"; shells that only mention it do not
TRAIN_PROCESS_REGEX="^[^ ]+ $VENV/bin/torchrun --standalone "
NUM_GPUS=${NUM_GPUS:-4}
SKIP_SETUP=${SKIP_SETUP:-0}
ALLOW_FEW_CORES=${ALLOW_FEW_CORES:-0}
MAX_WAIT_SECONDS=${MAX_WAIT_SECONDS:-900}
MAX_RUN_SECONDS=${MAX_RUN_SECONDS:-600}
NCCL_CHECK_SECONDS=${NCCL_CHECK_SECONDS:-120}
BPTT_HORIZON=128
CORES_PER_RANK=21
TORCH_INDEX=https://download.pytorch.org/whl/cu128
export WANDB_ENTITY=${WANDB_ENTITY:-emerge_}
export WANDB_GROUP=${WANDB_GROUP:-vast_pro6000_scaling}
export WORK_DIR

RECIPE=(
    env.goal_source=map env.lattice_light_in_view=true env.obs_light_facing_only=true
    env.lattice_oncoming_overtake=true env.lattice_turnaround=true
    env.reward_trajectory_consistency=2e-3 env.reward_wait_penalty_frac=7e-4 env.reward_oncoming_penalty_frac=2.5e-4
    env.reward_wait_full_speed_mps=5.0 train.adv_filter_threshold_scale=5e-3 train.update_epochs=2
    train.learning_rate=4e-4 env.lattice_exit_mode=policy env.obs_rail_frame=true
    env.lattice_trail_keep_m=60 train.ent_coef_final=0.002 train.ent_coef_anneal_end_step=60000000000
    train.bptt_horizon=$BPTT_HORIZON
)

setup_box() {
    if [ "$SKIP_SETUP" = 1 ]; then
        echo "setup skipped (SKIP_SETUP=1), using $VENV"
        return
    fi
    local stamp
    stamp="$VENV/.ready_$(sha256sum "$KIT_DIR/requirements.lock" | cut -c1-12)"
    if [ -f "$stamp" ]; then
        echo "venv ready: $VENV"
        return
    fi
    if ! python3.10 -c "import ensurepip, sysconfig, os; assert os.path.exists(sysconfig.get_paths()['include'] + '/Python.h')" 2>/dev/null; then
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.10 python3.10-venv python3.10-dev build-essential > /dev/null
    fi
    python3.10 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch==2.10.0 torchvision==0.25.0 --index-url "$TORCH_INDEX"
    "$VENV/bin/pip" install -q --no-deps -r "$KIT_DIR/requirements.lock"
    touch "$stamp"
    echo "venv built: $VENV"
}

build_extension() {
    local arch stamp
    arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
    stamp="$CODE_DIR/.built_sm_${arch/./}"
    if [ -f "$stamp" ]; then
        echo "extension already built for sm_${arch/./}"
        return
    fi
    echo "building the extension for sm_${arch/./} (log: $WORK_DIR/build.log)"
    if ! (cd "$CODE_DIR" && CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST="$arch" \
        "$VENV/bin/python" setup.py build_ext --inplace --force > "$WORK_DIR/build.log" 2>&1); then
        tail -30 "$WORK_DIR/build.log"
        exit 1
    fi
    touch "$stamp"
}

preflight() {
    "$VENV/bin/python" "$KIT_DIR/preflight.py" --gpus "$NUM_GPUS" --cores-per-rank "$CORES_PER_RANK" --allow-few-cores "$ALLOW_FEW_CORES"
    if timeout "$NCCL_CHECK_SECONDS" "$VENV/bin/torchrun" --standalone --nproc_per_node "$NUM_GPUS" "$KIT_DIR/nccl_check.py"; then
        return
    fi
    echo "NCCL all-reduce failed or hung; retrying with GPU peer-to-peer off (NCCL_P2P_DISABLE=1)"
    export NCCL_P2P_DISABLE=1
    if ! timeout "$NCCL_CHECK_SECONDS" "$VENV/bin/torchrun" --standalone --nproc_per_node "$NUM_GPUS" "$KIT_DIR/nccl_check.py"; then
        echo "NCCL all-reduce fails even with NCCL_P2P_DISABLE=1"
        exit 1
    fi
    echo "the runs will use NCCL_P2P_DISABLE=1"
}

kill_group() {
    kill -TERM -- "-$1" 2> /dev/null || true
    for _ in $(seq 30); do
        kill -0 -- "-$1" 2> /dev/null || return 0
        sleep 1
    done
    kill -KILL -- "-$1" 2> /dev/null || true
}

# usage: run_smoke <option> <workers> <cars per worker> <minibatch> <epochs> <checkpoint every> <kill_resume 0|1>
run_smoke() {
    local option=$1 num_envs=$2 num_agents=$3 minibatch=$4 smoke_epochs=$5 ckpt_every=$6 kill_resume=$7
    local epoch_steps=$((NUM_GPUS * num_envs * num_agents * BPTT_HORIZON))
    local total_steps=$((smoke_epochs * epoch_steps))
    local run_name run_dir pid monitor_pid log_name=run.log waited=0 status=0
    run_name="vast_smoke_${option}${NUM_GPUS}g_$(date +%m%d_%H%M%S)"
    run_dir="$WORK_DIR/runs/$run_name"
    mkdir -p "$run_dir"
    local cmd=(
        "$VENV/bin/torchrun" --standalone --nproc_per_node "$NUM_GPUS" -m pufferlib.pufferl train puffer_drive_spline_werling_hybrid
        "${RECIPE[@]}" vec.num_envs="$num_envs" env.num_agents="$num_agents"
        train.minibatch_size="$minibatch" train.max_minibatch_size="$minibatch"
        train.total_timesteps="$total_steps" train.checkpoint_interval="$ckpt_every" train.checkpoint_keep_interval="$ckpt_every"
        wandb=true wandb_project=pufferdrive wandb_group="$WANDB_GROUP" run_name="$run_name" tag="vastsmoke${option}${NUM_GPUS}g"
        train.data_dir="$run_dir"
    )
    export PYTHONPATH=$CODE_DIR WANDB_DIR=$run_dir
    echo "option $option: $NUM_GPUS GPUs x $num_envs workers x $num_agents cars, minibatch $minibatch per GPU"
    echo "  $smoke_epochs epochs x $epoch_steps steps = $total_steps steps, kill + resume: $kill_resume, cap ${MAX_RUN_SECONDS}s"
    echo "  W&B: https://wandb.ai/$WANDB_ENTITY/pufferdrive/runs/$run_name"

    "$VENV/bin/python" "$KIT_DIR/monitor.py" "$run_dir/monitor.csv" &
    monitor_pid=$!
    echo "start $(date +%s)" > "$run_dir/timing.txt"
    if [ "$kill_resume" = 1 ]; then
        (cd "$CODE_DIR" && exec setsid "${cmd[@]}" > "$run_dir/phase1.log" 2>&1) &
        pid=$!
        until [ -f "$run_dir/trainer_state.pt" ]; do
            if ! kill -0 "$pid" 2> /dev/null; then
                echo "phase 1 exited before its first checkpoint:"
                tail -40 "$run_dir/phase1.log"
                kill "$monitor_pid"
                exit 1
            fi
            if [ "$waited" -ge "$MAX_WAIT_SECONDS" ]; then
                echo "no checkpoint after ${MAX_WAIT_SECONDS}s"
                kill_group "$pid"
                kill "$monitor_pid"
                exit 1
            fi
            sleep 10
            waited=$((waited + 10))
        done
        echo "first checkpoint written; training 60 s more, then killing phase 1 (simulated preemption)"
        sleep 60
        kill_group "$pid"
        echo "phase1_killed $(date +%s)" >> "$run_dir/timing.txt"
        echo "phase 2: same command, must resume from trainer_state.pt and finish"
        log_name=phase2.log
    fi

    (cd "$CODE_DIR" && exec setsid "${cmd[@]}" > "$run_dir/$log_name" 2>&1) &
    pid=$!
    waited=0
    while kill -0 "$pid" 2> /dev/null; do
        if [ "$waited" -ge "$MAX_RUN_SECONDS" ]; then
            echo "run passed the ${MAX_RUN_SECONDS}s cap; stopping it (the report still reads what it logged)"
            echo "capped 1" >> "$run_dir/timing.txt"
            kill_group "$pid"
            break
        fi
        sleep 5
        waited=$((waited + 5))
    done
    wait "$pid" || status=$?
    echo "end $(date +%s)" >> "$run_dir/timing.txt"
    kill "$monitor_pid"
    if [ "$status" != 0 ] && [ "$waited" -lt "$MAX_RUN_SECONDS" ]; then
        echo "run failed:"
        tail -40 "$run_dir/$log_name"
        exit 1
    fi
    "$VENV/bin/python" "$KIT_DIR/smoke_report.py" --run-name "$run_name" --run-dir "$run_dir" --total-steps "$total_steps" \
        --gpus "$NUM_GPUS" --option "$option" --kill-resume "$kill_resume" --log "$log_name" --rows-per-epoch "$epoch_steps"
}
