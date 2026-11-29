#!/bin/bash
#SBATCH --job-name=og3_screenrec
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=60
#SBATCH --mem=8gb
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/screenrec/logs/%x-%A_%a.out
# One array task per episode: screen-records the replay HTML in headless Chromium (Playwright container).
# Usage: sbatch --array=0-43 record.sbatch <manifest.json> [max_frames]
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
P=/scratch/ag11023/images/playwright
singularity exec --cleanenv -B /scratch \
  --env PYTHONPATH=$P/pylib,PLAYWRIGHT_BROWSERS_PATH=/ms-playwright,HOME=/scratch/ag11023/tmp,TMPDIR=/scratch/ag11023/tmp \
  $P/playwright_python_v1.48.0-jammy.sif python3 $KIT/screenrec/record_replay.py "$1" "$SLURM_ARRAY_TASK_ID" ${2:-}
