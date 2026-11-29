#!/bin/bash
# usage: eval_grid_sp3.sh (v5 grid on the 15 Hz suite with 3.0 self-play eval settings) <ego: seed_1000|seed_2000|seed_3000|reference|idm|pdm> <traffic: scripted|idm|pdm|selfplay> <benchmark_list> <output_dir_name> [traffic_seed] [time_min] [bench_tag: sp3]
# ego reference = the ego replays its scripted reference; traffic scripted = every other car replays its script (control_sdc_only);
# traffic idm/pdm/selfplay = every routed moving car <= 6 m runs that controller (all-policy suite), the rest replay.
# With selfplay traffic and a non-policy ego, traffic_seed picks the policy that drives the traffic.
EGO=$1; TRAFFIC=$2; LIST=$3; OUTNAME=$4; TRAFFIC_SEED=${5:-seed_1000}; TIME=${6:-120}; BENCH=${7:-sp3}
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
E=/scratch/ag11023/experiments_og3
case $TRAFFIC in
  scripted) YAML=$K/bench_$BENCH.yaml; AGENTS=8; TRAFFIC_EXTRA="" ;;
  idm|pdm) YAML=$K/bench_${BENCH}_allpol.yaml; AGENTS=128; TRAFFIC_EXTRA="env.non_sdc_controller=$TRAFFIC" ;;
  selfplay) YAML=$K/bench_${BENCH}_allpol.yaml; AGENTS=128; TRAFFIC_EXTRA="" ;;
  *) echo "bad traffic $TRAFFIC"; exit 1 ;;
esac
case $EGO in
  seed_1000|seed_2000|seed_3000) MODEL=$EGO; RUN_TAG=$EGO; EGO_EXTRA="" ;;
  reference) MODEL=$TRAFFIC_SEED; RUN_TAG=reference; EGO_EXTRA="env.sdc_controller=replay" ;;
  idm|pdm) MODEL=$TRAFFIC_SEED; RUN_TAG=$EGO; EGO_EXTRA="env.sdc_controller=$EGO" ;;
  *) echo "bad ego $EGO"; exit 1 ;;
esac
if [ "$TRAFFIC" = selfplay ] && [ "$RUN_TAG" != "$MODEL" ]; then RUN_TAG=${RUN_TAG}_traffic_${TRAFFIC_SEED}; fi
mkdir -p $E/$RUN_TAG
if [ "$RUN_TAG" != "$MODEL" ]; then cp -n $E/$MODEL/config.yaml $E/$RUN_TAG/; ln -sfn $E/$MODEL/final_model.pt $E/$RUN_TAG/final_model.pt; fi
JOB_NAME=og3s_${TRAFFIC}_${RUN_TAG}
sbatch --parsable --job-name=$JOB_NAME --account=torch_pr_355_general --partition=cpu_short --time=$TIME --mem=8gb --cpus-per-task=4 \
  --output=$K/logs/%x-%j.out --wrap "
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c '
export TMPDIR=/scratch/ag11023/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/scratch/ag11023/tmp/mpl
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $CODE && export PYTHONPATH=$CODE
python -m opengigaflow.rl eval $LIST load_model_path=$E/$RUN_TAG/final_model.pt eval.benchmark_config=$YAML train.device=cpu train.compile=false vec.num_envs=1 eval.num_agents=$AGENTS eval.render_scenarios=true eval.keep_zlib_replays=true eval.output_dir_name=$OUTNAME eval.output_subdir=run $EGO_EXTRA $TRAFFIC_EXTRA 2>&1 | grep -v -i -E \"warning|it/s|scenario/s\" | grep -E \"Evaluation|Wrote|Rendered|rror|ERROR|Traceback|line [0-9]\"
'
echo ALL_DONE"
