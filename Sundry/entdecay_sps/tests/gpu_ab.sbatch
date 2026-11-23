#!/bin/bash
#SBATCH --job-name=edsps_gpu_ab
#SBATCH --account=torch_pr_355_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --time=170
#SBATCH --mem=110gb
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/gpu_ab/%x-%j.out
# usage: sbatch gpu_ab.sbatch "<arm>=<full sha> ..." "<segment order, e.g. base opt base opt>" <seconds per segment>
# entdecay's exact training line resumed from its final state (e7630) per segment, wandb off, same node; the heartbeat runs
# in every segment under MPS (10% threads) when the MPS daemon starts, else every segment runs without it (printed)
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
WT=/scratch/ag11023/EMERGE/PufferDrive_entdecay_sps
ARMS=$1; ORDER=$2; SEGMENT_S=$3
OUT=$K/gpu_ab/run_$SLURM_JOB_ID
ENT=$(ls -d /scratch/ag11023/experiments/s20brcpent_*)
mkdir -p $OUT
for PAIR in $ARMS; do
    ARM=${PAIR%%=*}; SHA=${PAIR#*=}
    mkdir -p $OUT/$ARM/code
    git -C $WT archive $SHA pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts | tar -x -C $OUT/$ARM/code
    echo "$SHA" > $OUT/$ARM/COMMIT
    # bench copy only: no forced 20-min startup firing; one timing line per epoch
    sed -i 's/^UNSEEN_STARTUP_SECONDS = 300.0/UNSEEN_STARTUP_SECONDS = 0.0/' $OUT/$ARM/code/scripts/gpu_heartbeat.py
    grep -c "^UNSEEN_STARTUP_SECONDS = 0.0" $OUT/$ARM/code/scripts/gpu_heartbeat.py
    python3 - $OUT/$ARM/code/pufferlib/pufferl.py <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = '            self.msg = f"Checkpoint saved at update {self.epoch}"\n\n        return logs\n'
assert text.count(anchor) == 1, "timing anchor"
line = ('        print("EPOCH_TIMING " + json.dumps({"epoch": self.epoch, "global_step": self.global_step, "wall": time.time(), '
        '**{name: prof["elapsed"] for name, prof in self.profile.profiles.items() if "elapsed" in prof}}, default=float), flush=True)\n')
open(path, "w").write(text.replace(anchor, anchor[: -len("        return logs\n")] + line + "        return logs\n"))
PY
done
echo "node $(hostname)"; nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader; lscpu | grep 'Model name'
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --nv --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif /bin/bash <<INNER
set -e
export TMPDIR=/scratch/ag11023/tmp WANDB_INSECURE_DISABLE_SSL=true TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" PYTHONUNBUFFERED=1 MAX_JOBS=16
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
for PAIR in $ARMS; do
    ARM=\${PAIR%%=*}
    cd $OUT/\$ARM/code && python setup.py build_ext --inplace --force > $OUT/\$ARM/build.log 2>&1 || { tail -30 $OUT/\$ARM/build.log; exit 1; }
    echo "built \$ARM, C warnings: \$(grep -c ': warning:' $OUT/\$ARM/build.log)"
done
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_\$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_\$SLURM_JOB_ID
mkdir -p \$CUDA_MPS_PIPE_DIRECTORY \$CUDA_MPS_LOG_DIRECTORY
if nvidia-cuda-mps-control -d; then HB_MODE=mps; else HB_MODE=none; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
echo "heartbeat mode: \$HB_MODE"
SEG=0
for ARM in $ORDER; do
    SEG=\$((SEG + 1))
    DIR=$OUT/seg\${SEG}_\$ARM
    mkdir -p \$DIR/data/models
    cp $ENT/trainer_state.pt \$DIR/data/
    cp $ENT/models/model_puffer_drive_spline_werling_hybrid_007630.pt \$DIR/data/models/
    grep "^puffer train " $ENT/sbatch_*.sh | sed -e "s# run_name=[^ ]*# run_name=edspsab_\$ARM#" -e "s# train.data_dir=[^ ]*# train.data_dir=\$DIR/data#" \
        -e "s# wandb=true# wandb=false#" -e "s# train.total_timesteps=20000000000# train.total_timesteps=21000000000#" > \$DIR/train.txt
    cd $OUT/\$ARM/code && export PYTHONPATH=$OUT/\$ARM/code
    HB_PID=""
    if [ \$HB_MODE = mps ]; then
        CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10 nice -n 19 python scripts/gpu_heartbeat.py 2> \$DIR/hb.log &
        HB_PID=\$!
    fi
    echo "=== seg \$SEG \$ARM start \$(date +%T)"
    timeout $SEGMENT_S bash \$DIR/train.txt > \$DIR/log.txt 2>&1 || echo "seg \$SEG \$ARM exit \$?"
    if [ -n "\$HB_PID" ]; then kill \$HB_PID; wait \$HB_PID 2>/dev/null || true; fi
    echo "seg \$SEG \$ARM epochs logged: \$(grep -c '^EPOCH_TIMING' \$DIR/log.txt); errors: \$(grep -a -c -E 'Traceback|Error|Killed' \$DIR/log.txt || true)"
    grep -a -E 'Traceback|Error' \$DIR/log.txt | head -5 || true
done
if [ \$HB_MODE = mps ]; then echo quit | nvidia-cuda-mps-control; fi
INNER
python3 $K/scripts/parse_gpu_ab.py $OUT "$ORDER"
echo ALL_DONE
