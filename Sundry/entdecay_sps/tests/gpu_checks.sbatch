#!/bin/bash
#SBATCH --job-name=edsps_gpu_checks
#SBATCH --account=torch_pr_355_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --time=40
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/gpu_ab/%x-%j.out
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
CKPT=$(ls -d /scratch/ag11023/experiments/s20brcpent_*)/models/model_puffer_drive_spline_werling_hybrid_007630.pt
ENT="$(tr '\n' ' ' < $K/scripts/ent_overrides.txt)"
echo "node $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --nv --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
export TMPDIR=/scratch/ag11023/tmp PYTHONDONTWRITEBYTECODE=1
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $K/trees/base && PYTHONPATH=$K/trees/base python $K/scripts/gpu_checks.py $CKPT $K/results/gpu_checks_\$SLURM_JOB_ID.json $ENT
"
echo ALL_DONE
