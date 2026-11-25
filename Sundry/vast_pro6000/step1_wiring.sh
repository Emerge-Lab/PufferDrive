#!/bin/bash
# Step 1 (~20 min, on the vast box): install, preflight with a W&B write test, build, then a 4-GPU option B run killed after its first checkpoint and resumed.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_box
preflight
build_extension
run_smoke B 20 256 16384 "${SMOKE_EPOCHS:-8}" "${CKPT_EVERY:-2}" 1
