#!/bin/bash
#SBATCH --job-name=edsps_gpu_ab2
#SBATCH --account=torch_pr_355_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --time=55
#SBATCH --mem=110gb
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/gpu_ab/%x-%j.out
# usage: sbatch gpu_ab2.sbatch "<segment order of prebuilt arms, e.g. base final>" <seconds per segment>
# as gpu_ab.sbatch, with the arms' code dirs prebuilt by prebuild_arms.sbatch (gpu_ab/prebuilt/<arm>/code, read-only here)
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
P=$K/gpu_ab/prebuilt
ORDER=$1; SEGMENT_S=$2
OUT=$K/gpu_ab/run_$SLURM_JOB_ID
ENT=$(ls -d /scratch/ag11023/experiments/s20brcpent_*)
mkdir -p $OUT
for ARM in $(echo $ORDER | tr ' ' '\n' | sort -u); do cat $P/$ARM/COMMIT | sed "s/^/$ARM /"; done | tee $OUT/arms.txt
echo "node $(hostname)"; nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader; lscpu | grep 'Model name'
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --nv --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif /bin/bash <<INNER
set -e
export TMPDIR=/scratch/ag11023/tmp WANDB_INSECURE_DISABLE_SSL=true PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_\$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_\$SLURM_JOB_ID
mkdir -p \$CUDA_MPS_PIPE_DIRECTORY \$CUDA_MPS_LOG_DIRECTORY
SEG=0
for ARM in $ORDER; do
    SEG=\$((SEG + 1))
    # a fresh MPS daemon per segment: new clients hung after a timed-out trainer under the previous one
    if nvidia-cuda-mps-control -d; then HB_MODE=mps; else HB_MODE=none; fi
    echo "seg \$SEG heartbeat mode: \$HB_MODE"
    DIR=$OUT/seg\${SEG}_\$ARM
    mkdir -p \$DIR/data/models
    cp $ENT/trainer_state.pt \$DIR/data/
    cp $ENT/models/model_puffer_drive_spline_werling_hybrid_007630.pt \$DIR/data/models/
    grep "^puffer train " $ENT/sbatch_*.sh | sed -e "s# run_name=[^ ]*# run_name=edspsab_\$ARM#" -e "s# train.data_dir=[^ ]*# train.data_dir=\$DIR/data#" \
        -e "s# wandb=true# wandb=false#" -e "s# train.total_timesteps=20000000000# train.total_timesteps=21000000000#" > \$DIR/train.txt
    cd $P/\$ARM/code && export PYTHONPATH=$P/\$ARM/code
    HB_PID=""
    if [ \$HB_MODE = mps ]; then
        CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10 nice -n 19 python scripts/gpu_heartbeat.py 2> \$DIR/hb.log &
        HB_PID=\$!
    fi
    echo "=== seg \$SEG \$ARM start \$(date +%T)"
    timeout $SEGMENT_S bash \$DIR/train.txt > \$DIR/log.txt 2>&1 || echo "seg \$SEG \$ARM exit \$?"
    if [ -n "\$HB_PID" ]; then kill \$HB_PID; wait \$HB_PID 2>/dev/null || true; fi
    if [ \$HB_MODE = mps ]; then echo quit | nvidia-cuda-mps-control; sleep 10; fi
    echo "seg \$SEG \$ARM epochs logged: \$(grep -c '^EPOCH_TIMING' \$DIR/log.txt); errors: \$(grep -a -c -E 'Traceback|Error|Killed' \$DIR/log.txt || true)"
    grep -a -E 'Traceback|Error' \$DIR/log.txt | head -5 || true
done
INNER
python3 $K/scripts/parse_gpu_ab.py $OUT "$ORDER"
echo ALL_DONE
