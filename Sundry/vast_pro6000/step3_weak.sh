#!/bin/bash
# Step 3 (~15 min, on the vast box): 11-epoch timed run with the full 20B batch on each of 4 GPUs (option A, weak scaling), then the table.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_box
preflight
build_extension
run_smoke A 20 1024 65536 11 11 0
"$VENV/bin/python" "$KIT_DIR/scaling_table.py" "$WORK_DIR/runs"
