#!/bin/bash
#SBATCH --job-name=og3_pull_browser
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=60
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/screenrec/logs/%x-%j.out
# Builds a SIF with Python + Playwright + headless Chromium for recording the HTML replays.
LOCAL_TMP=${SLURM_TMPDIR:-/tmp}/og3_pull_$SLURM_JOB_ID
mkdir -p "$LOCAL_TMP"
df -h "$LOCAL_TMP" | tail -1
export SINGULARITY_TMPDIR=$LOCAL_TMP  # local disk: NFS scratch rejects the image layers' xattrs
export SINGULARITY_CACHEDIR=$LOCAL_TMP/cache
trap 'rm -rf "$LOCAL_TMP"' EXIT
set -e
cd /scratch/ag11023/images/playwright
singularity pull --force "$LOCAL_TMP/pw.sif" docker://mcr.microsoft.com/playwright/python:v1.48.0-jammy
cp "$LOCAL_TMP/pw.sif" playwright_python_v1.48.0-jammy.sif
singularity exec playwright_python_v1.48.0-jammy.sif python -c "import playwright, sys; print('playwright ok', sys.version)"
singularity exec playwright_python_v1.48.0-jammy.sif bash -c 'ls /ms-playwright; which ffmpeg || echo no-system-ffmpeg'
