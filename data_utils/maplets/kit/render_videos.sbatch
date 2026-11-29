#!/bin/bash
#SBATCH --job-name=og3_videos
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=60
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/logs/%x-%j.out
# Renders case-2 (every car on the policy) maplet videos, 8 at a time, in the isolated og3 worktree.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
export TMPDIR=/scratch/ag11023/tmp MPLCONFIGDIR=/scratch/ag11023/tmp/mpl OMP_NUM_THREADS=1
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $CODE && export PYTHONPATH=$CODE
xargs -P 8 -n 1 python data_utils/maplets/render_maplet_video.py $K/suite_allpol /scratch/ag11023/experiments_og3 maplets_allpol /scratch/ag11023/og3_maplets_gallery/videos_allcars < $K/video_jobs.txt
"
echo ALL_DONE
