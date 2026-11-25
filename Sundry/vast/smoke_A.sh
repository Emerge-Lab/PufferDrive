#!/bin/bash
# Option A (weak scaling): every GPU runs the whole 20B entdecay batch, 20 workers x 1024 cars, minibatch 65,536. Run on the vast box.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_box
preflight
build_extension
run_smoke A 20 1024 65536 "${SMOKE_EPOCHS:-30}" "${CKPT_EVERY:-5}"
