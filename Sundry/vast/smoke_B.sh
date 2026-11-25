#!/bin/bash
# Option B (strong scaling): the 20B entdecay batch split over the GPUs, 20 workers x 256 cars, minibatch 16,384 each. Run on the vast box.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_box
preflight
build_extension
run_smoke B 20 256 16384 "${SMOKE_EPOCHS:-120}" "${CKPT_EVERY:-20}"
