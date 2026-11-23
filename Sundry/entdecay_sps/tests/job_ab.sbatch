#!/bin/bash
#SBATCH --job-name=edsps_ab
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=180
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/logs/%x-%j.out
# usage: sbatch job_ab.sbatch "<exact trees>" "<timed trees>" <repeats> [c_tests_tree...]
# builds every tree (NO_TRAIN + base _C), replays main (1200) and short (700) on each exact tree against the base
# recordings, then interleaves 600-step timed replays of the timed trees <repeats> times on this node
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
EXACT_TREES=$1; TIMED_TREES=$2; REPEATS=$3; shift 3; TEST_TREES="$*"
CKPT=$(ls -d /scratch/ag11023/experiments/s20brcpent_*)/models/model_puffer_drive_spline_werling_hybrid_007630.pt
ENT="$(tr '\n' ' ' < $K/scripts/ent_overrides.txt)"
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
SING="singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif"
SING24="singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif"
J=$SLURM_JOB_ID
echo "node $(hostname) $(lscpu | grep 'Model name') job $J"
for T in $TEST_TREES; do
  $SING24 bash -c "export TMPDIR=/scratch/ag11023/tmp; cd $K/trees/$T/tests/drive && make unit > $K/logs/ctest_${T}_$J.log 2>&1; echo \"ctest $T exit \$?\"; grep -c -E 'PASS|ok' $K/logs/ctest_${T}_$J.log; grep -E 'FAIL|rror' $K/logs/ctest_${T}_$J.log | head -10" || true
done
$SING bash -c "
set -e
export TMPDIR=/scratch/ag11023/tmp OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
for T in \$(echo $EXACT_TREES $TIMED_TREES | tr ' ' '\n' | sort -u); do
  cd $K/trees/\$T && NO_TRAIN=1 python setup.py build_ext --inplace --force > $K/logs/build_\${T}_$J.log 2>&1 || { tail -40 $K/logs/build_\${T}_$J.log; exit 1; }
  cp $K/trees/base/pufferlib/_C*.so $K/trees/\$T/pufferlib/
  echo \"built \$T, C warnings: \$(grep -c ': warning:' $K/logs/build_\${T}_$J.log)\"; grep ': warning:' $K/logs/build_\${T}_$J.log | head -5 || true
done
run() { tag=\$1; tree=\$2; acts=\$3; steps=\$4; shift 4; cd $K/trees/\$tree && PYTHONPATH=$K/trees/\$tree python $K/scripts/bench_hash.py replay \$tag $CKPT $K/actions/\$acts.npz $K/results/\$tag.json \$steps \"\$@\" > $K/logs/run_\$tag.log 2>&1 || { echo \"\$tag FAILED\"; tail -20 $K/logs/run_\$tag.log; return 0; }; python -c \"import json; r=json.load(open('$K/results/\$tag.json')); print('\$tag exact', r['exact'], r['first_divergent_step'], 'median ms', round(r['step_ms_median'],2), r['final_hash'][:12])\"; }
for T in $EXACT_TREES; do
  run exact_main_\${T}_$J \$T main 1200 $ENT
  run exact_short_\${T}_$J \$T short 700 $ENT env.scenario_length=300
done
for R in \$(seq $REPEATS); do
  for T in $TIMED_TREES; do
    run timed_\${T}_r\${R}_$J \$T main 600 $ENT
    grep -h '^SPS_PHASES' $K/logs/run_timed_\${T}_r\${R}_$J.log > /dev/null || echo \"no timers in \$T\"
  done
done
"
python3 $K/scripts/compare_timed.py $J "$TIMED_TREES" $REPEATS 600 || true
echo ALL_DONE
