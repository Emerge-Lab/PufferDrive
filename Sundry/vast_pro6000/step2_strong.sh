#!/bin/bash
# Step 2 (~15 min, on the vast box): 11-epoch timed runs of the 20B batch on 1 GPU (baseline) and split over 4 GPUs (option B, strong scaling).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_box
preflight
build_extension
NUM_GPUS=1 run_smoke A 20 1024 65536 11 11 0
run_smoke B 20 256 16384 11 11 0
"$VENV/bin/python" "$KIT_DIR/scaling_table.py" "$WORK_DIR/runs"
