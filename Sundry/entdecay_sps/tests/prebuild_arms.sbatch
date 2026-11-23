#!/bin/bash
#SBATCH --job-name=edsps_prebuild
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=60
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ag11023/tmp/claude/entdecay_sps/logs/%x-%j.out
# usage: sbatch prebuild_arms.sbatch "<arm>=<full sha> ...": git archive + bench-only patches (heartbeat startup 0, per-epoch
# timing line) + full build (CUDA ext for sm_80/89/90) into gpu_ab/prebuilt/<arm>/code
set -e
K=/scratch/ag11023/tmp/claude/entdecay_sps
WT=/scratch/ag11023/EMERGE/PufferDrive_entdecay_sps
P=$K/gpu_ab/prebuilt
for PAIR in $1; do
    ARM=${PAIR%%=*}; SHA=${PAIR#*=}
    rm -rf $P/$ARM; mkdir -p $P/$ARM/code
    git -C $WT archive $SHA pufferlib setup.py setup.cfg pyproject.toml MANIFEST.in scripts | tar -x -C $P/$ARM/code
    echo "$SHA" > $P/$ARM/COMMIT
    sed -i 's/^UNSEEN_STARTUP_SECONDS = 300.0/UNSEEN_STARTUP_SECONDS = 0.0/' $P/$ARM/code/scripts/gpu_heartbeat.py
    grep -c "^UNSEEN_STARTUP_SECONDS = 0.0" $P/$ARM/code/scripts/gpu_heartbeat.py
    python3 - $P/$ARM/code/pufferlib/pufferl.py <<'PY'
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
export SINGULARITYENV_TMPDIR=/scratch/ag11023/tmp
singularity exec --overlay /scratch/ag11023/images/PufferDrive/overlay-15GB-500K.ext3:ro /scratch/ag11023/SIF/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif bash -c "
set -e
export TMPDIR=/scratch/ag11023/tmp TORCH_CUDA_ARCH_LIST='8.0;8.9;9.0' MAX_JOBS=16
source /scratch/ag11023/EMERGE/PufferDrive/.venv/bin/activate
for PAIR in $1; do
    ARM=\${PAIR%%=*}
    cd $P/\$ARM/code && python setup.py build_ext --inplace --force > $P/\$ARM/build.log 2>&1 || { tail -30 $P/\$ARM/build.log; exit 1; }
    echo \"built \$ARM, C warnings: \$(grep -c ': warning:' $P/\$ARM/build.log), \$(ls pufferlib/_C*.so pufferlib/ocean/drive/binding*.so | wc -l) extensions\"
done
"
echo ALL_DONE
