# entdecay SPS run with the entdecay_fast launch: this branch's code, heartbeat under CUDA MPS, H100/H200 only; nice 10 on
# the entdecay_fast run's account keeps that run ahead in the queue. Every launch_mps script sources this.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../launch/params.sh"
ENT_CONSTRAINT="$CONSTRAINT"
CONSTRAINT="h100|h200"
ACCOUNTS="torch_pr_355_tandon_advanced"
ENT_NICE=0
NICE=10
KIT=/scratch/ag11023/tmp/claude/entdecay_sps/launch_mps
ENT_HEARTBEAT_LINE='nice -n 19 python scripts/gpu_heartbeat.py &'
ENT_TRAP_LINE="trap 'kill \$HEARTBEAT_PID 2>/dev/null || true' EXIT"
MPS_LINES_FILE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/mps_lines.txt"
MPS_TRAP_LINE="trap 'kill \$HEARTBEAT_PID 2>/dev/null || true; echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT"
