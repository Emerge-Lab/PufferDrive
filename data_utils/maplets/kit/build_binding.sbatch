#!/bin/bash
#SBATCH --job-name=og3_binding
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=30
#SBATCH --mem=8gb
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/logs/%x-%j.out
# Rebuilds only the drive binding (NO_TRAIN) in this checkout; the shared venv is only read.
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
export TMPDIR=/scratch/ag11023/tmp NO_TRAIN=1
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $CODE && python setup.py build_ext --inplace --force 2>&1 | grep -i -E 'warning|error' | head -40
cd $CODE && PYTHONPATH=$CODE python -c 'import opengigaflow.ocean.drive.binding as b; print(\"IMPORT_OK\")'
"
echo ALL_DONE
