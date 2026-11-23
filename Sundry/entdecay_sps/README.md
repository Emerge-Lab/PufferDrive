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

## Measured gains: training (GPU A/B, `tests/gpu_ab.sbatch`)

See below.

## Tried and dropped

- Rail-obs foot (`lattice_rail_obs_foot`, ~34 ms of the 131 ms C step): register argmin, two-pass argmin, a
  distance-from-car annulus index, branchless uniqueness test, a heading/curvature-only rail lookup. All bit-exact
  on 591,216 dumped real queries, none faster than the reference at -O2 (`tests/footbench*.c`); the reference coarse
  loop is a well-predicted branchy argmin, not latency-bound.
- Replacing `torch.multinomial` in the lattice sampler: torch 2.10's one-sample path already uses `_assert_async`
  (no host sync); the saving is a few small kernels.
- A memo for exactly-stopped cars: only 12% of car-steps, and the mask inputs include time, lights and other cars.
