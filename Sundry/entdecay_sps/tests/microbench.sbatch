#!/bin/bash
#SBATCH --job-name=edsps_micro
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=20
#SBATCH --mem=8gb
#SBATCH --cpus-per-task=2
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/logs/%x-%j.out
# usage: sbatch microbench.sbatch <source.c> <dump.bin> [gcc flags...]
K=/scratch/ag11023/tmp/claude/entdecay_sps
SRC=$1; DUMP=$2; shift 2
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
echo "node $(hostname) $(lscpu | grep 'Model name') src $SRC"
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
export TMPDIR=/scratch/ag11023/tmp
gcc -O2 -ffp-contract=off $* -o $K/results/micro_\$SLURM_JOB_ID $SRC -lm && $K/results/micro_\$SLURM_JOB_ID $DUMP 7
"
echo ALL_DONE
