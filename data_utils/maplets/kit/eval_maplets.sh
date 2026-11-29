#!/bin/bash
# usage: eval_maplets.sh <model_tag: seed_1000|seed_2000|seed_3000|reference|pdm> <benchmark_yaml> <benchmark_list> <output_dir_name> [time_min]
# reference = the sim replays the ego's scripted reference log (solvability check); pdm = the PDM-Closed rule planner as ego.
TAG=$1; YAML=$2; LIST=$3; OUTNAME=$4; TIME=${5:-120}
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
CODE=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}
MODEL=seed_1000; EXTRA=""
case $TAG in
  seed_*) MODEL=$TAG ;;
  reference) EXTRA="env.sdc_controller=replay" ;;
  pdm) EXTRA="env.sdc_controller=pdm" ;;
  idm) EXTRA="env.sdc_controller=idm" ;;
esac
mkdir -p /scratch/ag11023/experiments_og3/$TAG
[ "$TAG" = "$MODEL" ] || { cp -n /scratch/ag11023/experiments_og3/$MODEL/config.yaml /scratch/ag11023/experiments_og3/$TAG/; ln -sf /scratch/ag11023/experiments_og3/$MODEL/final_model.pt /scratch/ag11023/experiments_og3/$TAG/final_model.pt; }
sbatch --parsable --job-name=og3m_${TAG} --account=torch_pr_355_general --partition=cpu_short --time=$TIME --mem=8gb --cpus-per-task=4 \
  --output=$K/logs/%x-%j.out --wrap "
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c '
export TMPDIR=/scratch/ag11023/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/scratch/ag11023/tmp/mpl
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
cd $CODE && export PYTHONPATH=$CODE
python -m opengigaflow.rl eval $LIST load_model_path=/scratch/ag11023/experiments_og3/$TAG/final_model.pt eval.benchmark_config=$YAML train.device=cpu train.compile=false vec.num_envs=1 eval.num_agents=${NUM_AGENTS:-8} eval.render_scenarios=true eval.keep_zlib_replays=true eval.output_dir_name=$OUTNAME eval.output_subdir=run $EXTRA ${EXTRA_ARGS:-} 2>&1 | grep -v -i -E \"warning|it/s|scenario/s\" | grep -E \"Evaluation|Wrote|Rendered|rror|ERROR|Traceback|line [0-9]\"
'
echo ALL_DONE"
