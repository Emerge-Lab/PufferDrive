#!/bin/bash
# Runs the shared .venv python (read-only) inside the 22.04 image with the og3 maplets worktree on PYTHONPATH.
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate; cd $CODE; export PYTHONPATH=$CODE MPLCONFIGDIR=/scratch/ag11023/tmp/mpl; python $*"
