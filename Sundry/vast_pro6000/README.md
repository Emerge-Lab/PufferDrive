# Vast.ai 1-hour check on a 4x RTX PRO 6000 box: wiring, W&B, weak vs strong scaling

Copy of `Sundry/vast` (original kit unchanged) reshaped for one ~1 hour rental. Code: entdecay_sps `c272264c`,
20B entdecay overrides with the entropy anneal end at 60B.

| script | ~time | what it proves / measures |
|---|---|---|
| `step1_wiring.sh` | 20 min | install, GPU/CPU/RAM preflight, W&B write + read-back probe, NCCL check, build; option B on 4 GPUs killed after its first checkpoint and resumed (one W&B run, resume line, final model) |
| `step2_strong.sh` | 15 min | 11-epoch timed runs: 20B batch on 1 GPU (baseline) and the same batch split over 4 GPUs (option B) |
| `step3_weak.sh` | 15 min | 11-epoch timed run: full 20B batch on each of 4 GPUs (option A), then the table |

Each run is capped at `MAX_RUN_SECONDS` (600). Speed is read over epochs 6-10, exactly between rank 0's profiler
updates; SPS is still rising there (H100: 100K at epochs 6-10, 136K over the rest of the 20B run), so
`scaling_table.py` also projects each run to its long-run speed by scaling each phase with the H100 run's own
late/early ratio (that projection gives 133K for the H100 itself). W&B: `emerge_/pufferdrive`, group `vast_pro6000_scaling`.

## Steps

1. Commit this folder (the push refuses uncommitted or untracked kit files, since `git archive` would drop them).
2. Torch login node: `bash Sundry/vast_pro6000/push_to_box.sh root@<ssh host> <ssh port>`.
3. On the box, in order: `step1_wiring.sh`, `step2_strong.sh`, `step3_weak.sh` (under `/workspace/pd_<sha>/Sundry/vast_pro6000/`).
4. From Torch, W&B seen from outside the box: `python3 Sundry/vast_pro6000/wandb_visible.py`.

Box: image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`, driver >= 570, >= 84 physical cores, >= 160 GB RAM, >= 100 GB disk.
Knobs: `MAX_RUN_SECONDS`, `MAX_WAIT_SECONDS` (900), `ALLOW_FEW_CORES=1`, `NCCL_CHECK_SECONDS` (120; a failed check is
retried once with `NCCL_P2P_DISABLE=1`), `WORK_DIR` (/workspace).
