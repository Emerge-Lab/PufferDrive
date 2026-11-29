#!/bin/bash
#SBATCH --job-name=og3_build
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=40
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/logs/%x-%j.out
# Builds the 3.0 binding + _C (CUDA ext for A100/H100) in this checkout; the shared venv is only read.
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
export TMPDIR=/scratch/ag11023/tmp MAX_JOBS=8 TORCH_CUDA_ARCH_LIST='8.0;9.0' CUDA_HOME=/usr/local/cuda
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $CODE && python setup.py build_ext --inplace --force 2>&1 | grep -v -E '^(copying|creating|running)' | tail -40
cd $CODE && PYTHONPATH=$CODE python -c 'import torch; import opengigaflow._C; import opengigaflow.ocean.drive.binding as b; print(\"IMPORT_OK\", torch.__version__)'
"
echo ALL_DONE
