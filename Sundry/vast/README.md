# Vast.ai smoke runs: entdecay hybrid on 4 GPUs (options A and B)

Code: entdecay_sps `c272264c` (the 20B entdecay recipe with the bit-exact SPS speedups). Both scripts use the 20B
overrides unchanged; they differ only in how the work is split across GPUs.

| | per GPU | per update (4 GPUs) | rows per optimizer step |
|---|---|---|---|
| `smoke_A.sh` (weak scaling) | 20 workers x 1024 cars, minibatch 65,536 | 10.5M steps | 262,144 |
| `smoke_B.sh` (strong scaling) | 20 workers x 256 cars, minibatch 16,384 | 2.62M steps (= the 20B run) | 65,536 (= the 20B run) |

Each smoke run trains 315M steps (A: 30 epochs, B: 120 epochs on 4 GPUs), is killed 60 s after its first checkpoint
(a simulated preemption), then the same command resumes it to the end. W&B: `emerge_/pufferdrive`, group `vast_smoke`.

## Box

Image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04` (Python 3.10, nvcc 12.8 for Blackwell sm_120), 4 GPUs,
>= 84 physical cores, >= 160 GB RAM, >= 100 GB disk.

## Steps

1. Torch login node, in this worktree: `bash Sundry/vast/push_to_box.sh root@<ssh host> <ssh port>`
   (copies the code and kit to `/workspace/pd_<sha>`, installs the W&B credential in the box's `~/.netrc`).
2. On the box: `bash /workspace/pd_<sha>/Sundry/vast/smoke_B.sh`, then `smoke_A.sh`. The first run also installs
   Python packages (`requirements.lock` = the cluster venv) and builds the extension.
3. Read the report at the end: resume, step target, final model, one W&B run, logged metrics, SPS, GPU memory, busy cores.

Knobs (environment): `NUM_GPUS` (4), `SMOKE_EPOCHS`, `CKPT_EVERY`, `WORK_DIR` (/workspace), `NCCL_P2P_DISABLE=1`
if the NCCL check hangs.
