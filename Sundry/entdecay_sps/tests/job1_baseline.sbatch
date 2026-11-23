#!/bin/bash
#SBATCH --job-name=edsps_job1
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=150
#SBATCH --mem=48gb
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/logs/%x-%j.out
# base 6d807a6c: record reference hashes (main 1200 steps, short-episode 700 steps), replay determinism, phase timers x2, probes
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
CKPT=$(ls -d /scratch/ag11023/experiments/s20brcpent_*)/models/model_puffer_drive_spline_werling_hybrid_007630.pt
ENT="$(tr '\n' ' ' < $K/scripts/ent_overrides.txt)"
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
SING="singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif"
echo "node $(hostname) $(lscpu | grep 'Model name')"
$SING bash -c "
set -e
export TMPDIR=/scratch/ag11023/tmp OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TORCH_CUDA_ARCH_LIST='8.0;8.9;9.0' MAX_JOBS=8
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $K/trees/base && python setup.py build_ext --inplace --force > $K/logs/build_base.log 2>&1 || { tail -40 $K/logs/build_base.log; exit 1; }
echo \"built base, warnings: \$(grep -c -i 'warning' $K/logs/build_base.log)\"
for T in base_timed base_probe; do
  cd $K/trees/\$T && NO_TRAIN=1 python setup.py build_ext --inplace --force > $K/logs/build_\$T.log 2>&1 || { tail -40 $K/logs/build_\$T.log; exit 1; }
  cp $K/trees/base/pufferlib/_C*.so $K/trees/\$T/pufferlib/
  echo \"built \$T, warnings: \$(grep -c -i 'warning' $K/logs/build_\$T.log)\"
done
run() { mode=\$1; tag=\$2; tree=\$3; acts=\$4; steps=\$5; shift 5; cd $K/trees/\$tree && PYTHONPATH=$K/trees/\$tree python $K/scripts/bench_hash.py \$mode \$tag $CKPT $K/actions/\$acts.npz $K/results/\$tag.json \$steps \"\$@\" > $K/logs/run_\$tag.log 2>&1 || { echo \"\$tag FAILED\"; tail -20 $K/logs/run_\$tag.log; }; python -c \"import json; r=json.load(open('$K/results/\$tag.json')); print('\$tag', r['exact'], r['first_divergent_step'], 'median ms', round(r['step_ms_median'],2), r['event_counts'], 'info_steps', r['info_steps'], r['final_hash'][:12])\"; }
run record rec_main base main 1200 $ENT
run record rec_short base short 700 $ENT env.scenario_length=300
run replay rep_main_base base main 1200 $ENT
run replay rep_short_base base short 700 $ENT env.scenario_length=300
run replay timed_a base_timed main 600 $ENT
run replay timed_b base_timed main 600 $ENT
run replay probe_a base_probe main 400 $ENT
grep -h -E '^SPS_PHASES|^PROBE' $K/logs/run_timed_a.log $K/logs/run_timed_b.log $K/logs/run_probe_a.log | cut -c1-200
"
echo ALL_DONE
