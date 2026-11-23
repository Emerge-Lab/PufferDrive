# Entdecay SPS: exact speed-ups for the hybrid (entdecay) training run

Branch `aditya/entdecay_sps_research`, from entdecay's commit `6d807a6c`. Scratch results and logs:
`/scratch/ag11023/tmp/claude/entdecay_sps/` (`results/`, `logs/`, `gpu_ab/`).

## Changes (all bit-exact)

| Commit | Change | Why it is exact |
|---|---|---|
| `6101d5e8` | plan-obs envelope window reads `lattice_rail_profile_at` | same curvature / v_env bits: `x/0.5f == x*2.0f`, `(int) == floorf` for the clamped p >= 0, same clip, v_env never NaN |
| `b82d77ef` | one sample grid per lattice check | the same integer sample steps, computed once instead of twice |
| `1f6cfc82`, `d1fc2b61` | `LatticeSpeedPlanMemo`: each (speed, duration) quartic solved once per mask pass, its comfort levels and full-check verdict kept | identical thresholds and comparisons; the check depends only on (speed, duration) within one context; the decode builds its cell with a fresh memo |
| `f464992d` | shared observation array page-locked (`cudaHostRegister`); obs/max, min, mean read once per epoch | copies the same bytes; `send()` follows the `action.cpu()` sync that orders each copy; the same reductions on the same tensors |
| `3c7b3bd2` | encoder `LayerNorm` returns the autocast dtype before its ReLU | ReLU commutes with bf16 rounding; H200: forward and all 104 gradient tensors bitwise equal on 10,240 real rows |

## Evidence

- Hashes (`tests/bench_hash.py`): 1,024 cars, e7630 policy, seed 5, per-step sha1 of obs (mask tail included), rewards,
  terminals, truncations and info logs. Recording `main` (1,200 steps, 96,637 terminals) and `short`
  (`env.scenario_length=300`, 700 steps, two full resets, 2,048 truncations, one info dict). Base replays itself exactly;
  every tested tree replays both recordings with zero divergent steps (`results/exact_*.json`).
- C unit tests (`make unit`, 24.04 SIF): identical PASS sets, base vs optimized (`results/ctest_*_ids.txt`).
- Python unit tests (pytest): 336 passed on base and on the optimized trees, identical id sets (`results/pytest_*_ids.txt`).
- GPU checks (`tests/gpu_checks.py`, H200): AutocastLayerNorm bitwise; registered copy pinned, bytes and obs stats equal.

## Measured gains: C step (CPU, `tests/job_ab.sbatch`)

1,024 cars, replayed e7630 actions, 600 steps per run, phase timers (`tests/patch_timers*.py`), trees interleaved
3 times on one node; ms per step, mean [min, max].

| Node | base | + envelope | + sample grid | + memo (final) | final - base |
|---|---|---|---|---|---|
| cs629 (job 24163716) | 100.25 [99.62, 100.60] | 98.88 | 98.34 | 95.66 [95.08, 96.71] | -4.59 ms (-4.6%) |
| cs604 (job 24162280) | 130.13 [129.44, 130.52] | | | 123.01 [122.53, 123.44] | -7.12 ms (-5.5%) |

On cs604: lon block 43.5 -> 40.0 ms, observations 53.8 -> 50.4 ms (plan obs; rail obs -1.6 ms, cache), lat block -0.1.
The sample-grid change is inside the noise (it removes duplicated code, kept for that). Baseline phases (cs703,
2 repeats): C step 131.2 / 130.4 ms, observations 54.4 / 54.6 (rail obs 34.8 / 34.5), masks 61.1 / 59.5
(lon 43.3 / 42.0, lat 15.1 / 14.8), move 7.4 / 7.8, metrics 4.2.

## Measured gains: training (GPU A/B, `tests/prebuild_arms.sbatch` + `tests/gpu_ab2.sbatch`)

Entdecay's exact training line (`wandb=false`, `train.total_timesteps=21e9`, own data dir) resumed from its final state
(trainer_state.pt + e7630) in every segment; H200 (h200_public, 16 CPUs, 20 workers x 1024 cars, as the user asked);
heartbeat in every segment under MPS (10% threads, a fresh MPS daemon per segment); bench copies only: heartbeat
startup window 0 and one timing line per epoch. Arms: base 6d807a6c vs final 3c7b3bd2 (same machine code as the launch
sha). Every segment resumes from the same state, so arms are compared on the same epoch numbers (7633 on; the
2560-step episode gives a 20-epoch cycle). Phases are per-epoch seconds from the trainer's profiled epochs.

| Job (node, order) | base s/epoch (SPS) | final s/epoch (SPS) | paired final - base | env | obs copy | forward | PPO update |
|---|---|---|---|---|---|---|---|
| 24176465 (gh109, base then final, 29 epochs) | 43.75 (59.9K) | 40.92 (64.1K) | -2.83 s (SPS x1.069) | 33.12 -> 29.83 | 3.04 -> 0.62 | 3.48 -> 3.26 | 5.04 -> 4.51 |
| 24176466 (gh109, final then base, 28 epochs) | 45.08 (58.1K) | 41.83 (62.7K) | -3.25 s (SPS x1.078) | 36.45 -> 32.15 | 3.75 -> 0.63 | 3.64 -> 3.33 | 5.23 -> 4.61 |

Not measured: production's layout (H100, 24 CPUs) and its time-sliced heartbeat; with 16 CPUs for 20 workers the
env share here (~75% of the epoch) is larger than in production (~36%).

## Tried and dropped

- Rail-obs foot (`lattice_rail_obs_foot`, ~34 ms of the 131 ms C step): register argmin, two-pass argmin, a
  distance-from-car annulus index, branchless uniqueness test, a heading/curvature-only rail lookup. All bit-exact
  on 591,216 dumped real queries, none faster than the reference at -O2 (`tests/footbench*.c`); the reference coarse
  loop is a well-predicted branchy argmin, not latency-bound.
- Replacing `torch.multinomial` in the lattice sampler: torch 2.10's one-sample path already uses `_assert_async`
  (no host sync); the saving is a few small kernels.
- A memo for exactly-stopped cars: only 12% of car-steps, and the mask inputs include time, lights and other cars.
- L40S for the GPU A/B: the 65,536-row PPO minibatch does not fit in 44 GB.

## Harness notes

- Under MPS, a trainer killed by `timeout` left the next segment's CUDA clients spinning at start; restarting the MPS
  daemon around each segment fixed it (`tests/gpu_ab2.sbatch`).
- The per-epoch timing line must serialize numpy scalars (`default=float`); `global_step` is an int64 after resume.

## Launch

`launch/`: `dry.sh` writes the job script (only run_name and tag differ from entdecay's; same account), then
`CHECK_ONLY=1 EXPECTED_COMMIT=<sha> launch.sh <sha>` runs every guard on a throwaway archive; without CHECK_ONLY it
archives the sha into the run dir and submits the main job plus 4 afterany continuations.
