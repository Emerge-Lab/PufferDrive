#!/bin/bash
#SBATCH --job-name=edsps_pytest
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=120
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/logs/%x-%j.out
# usage: sbatch pytests.sbatch <tree>...: tests/unit_tests with pytest per tree (NO_TRAIN binding + base _C); pass/fail ids per tree
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
SING="singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif"
J=$SLURM_JOB_ID
echo "node $(hostname)"
for T in "$@"; do
$SING bash -c "
export TMPDIR=/scratch/ag11023/tmp PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $K/trees/$T
if [ ! -f pufferlib/ocean/drive/binding.cpython-310-x86_64-linux-gnu.so ]; then NO_TRAIN=1 python setup.py build_ext --inplace --force > $K/logs/build_pytest_${T}_$J.log 2>&1; fi
cp -n $K/trees/base/pufferlib/_C*.so pufferlib/ || true
export PYTHONPATH=$K/trees/$T:/scratch/ag11023/tmp/claude/pytest_pkgs
python -m pytest -q -p no:cacheprovider -rA tests/unit_tests > $K/logs/pytest_${T}_$J.log 2>&1
echo \"$T: \$(tail -1 $K/logs/pytest_${T}_$J.log)\"
grep -E '^(PASSED|FAILED|ERROR|SKIPPED)' $K/logs/pytest_${T}_$J.log | sort > $K/results/pytest_${T}_ids.txt
"
done
echo ALL_DONE
