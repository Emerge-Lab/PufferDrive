#!/bin/bash
#SBATCH --job-name=vast_smoke_test
#SBATCH --account=torch_pr_355_general
#SBATCH --gres=gpu:2
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=48
#SBATCH --mem=240gb
#SBATCH --time=100
#SBATCH --output=/scratch/ag11023/tmp/claude/vast_kit/test/slurm-%j.out
# Runs smoke_B.sh then smoke_A.sh on 2 Torch GPUs with the cluster venv (no apt/pip): checks the kit logic before renting a box.
set -euo pipefail
TEST_DIR=/scratch/ag11023/tmp/claude/vast_kit/test
BUNDLE=$TEST_DIR/pd_$(git -C /scratch/ag11023/EMERGE/PufferDrive_vast rev-parse --short=8 HEAD)
rm -rf "$BUNDLE" && mkdir -p "$BUNDLE" "$TEST_DIR/work"
git -C /scratch/ag11023/EMERGE/PufferDrive_vast archive HEAD pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts Sundry/vast | tar -x -C "$BUNDLE"
export NUM_GPUS=2 SKIP_SETUP=1 ALLOW_FEW_CORES=1 VENV=/scratch/ag11023/EMERGE/PufferDrive/.venv WORK_DIR=$TEST_DIR/work
export WANDB_INSECURE_DISABLE_SSL=true
# L40S has 46 GB: option A's per-GPU batch fit only with expandable segments in the single-GPU L40S bench (peak 45.5 GB)
export PYTORCH_ALLOC_CONF=expandable_segments:True
singularity exec --nv /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
    SMOKE_EPOCHS=24 CKPT_EVERY=6 bash $BUNDLE/Sundry/vast/smoke_B.sh &&
    SMOKE_EPOCHS=8 CKPT_EVERY=3 bash $BUNDLE/Sundry/vast/smoke_A.sh"
