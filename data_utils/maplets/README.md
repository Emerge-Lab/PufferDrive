# OpenGigaFlow 3.0 maplet evals

This branch is 3.0 (`cda8d310`) plus the code that built the maplet scenarios, ran the frozen 3.0 policies on them, and made
the replays, tables, gallery pages and videos. Its three parts:

1. **Eval settings: no new code.** `make_benchmark.py <suite> <out.yaml> selfplay` copies the `selfplay` entry's env from
   3.0's own `benchmark.yaml` (dt 0.0667, 40 observed partners, ...) into every maplet's benchmark entry, keeping only the
   maplet's own map, scripts, goal, length and triggers.
2. **The maplets** (`data_utils/maplets/*.py`): `build_maplets.py` builds each scenario (map crop, scripted cars, ego
   route, goal) into a `.bin` + `.json`; `make_allpolicy_suite.py` makes the copies where partner cars are driven
   (policy / IDM / PDM); `analyze_maplets.py` scores the runs; `build_grid_gallery.py` and friends make the pages.
3. **Sim options** (8 files, all off by default; a maplet turns one on through its benchmark `env` overrides):

   | Option | Why a maplet needs it |
   |---|---|
   | `replay_late_spawn` | cars first seen later in the script join under policy control at their first logged pose |
   | `replay_sdc_skips_spawn_check` | an ego parked at the kerb is driven instead of frozen as a static obstacle |
   | `replay_trigger_agent_idx`, `replay_trigger_distance_m` | the pedestrian appears when the ego is this close, not at a fixed time |
   | `replay_end_goal_spacing_m` | all `num_goals` goals this far apart back from the route end (parking goal chain) |

   `viz.py` also writes the step `dt_seconds` into the replay header, so 15 Hz replays play at real speed.

`kit/` holds the scripts that ran each step (Slurm jobs on Torch).

## Paths

- `OGF_CODE`: this checkout (default `/scratch/ag11023/EMERGE/PufferDrive_ogf_evals`). Jobs run its code.
- `OGF_WORK`: working folder for suites, benchmark yamls, results and logs (default `/scratch/ag11023/tmp/claude/og3maplets`).
- Fixed in the scripts: the Slurm account, the 22.04 SIF + overlay + shared `.venv`, eval outputs
  `/scratch/ag11023/experiments_og3/<run_tag>/<outname>`, `#SBATCH --output` log folders (pass `--output` to move them),
  and the deliverable folders (`og3_selected_videos_selfplay_settings`, `og3_all_episodes_selfplay_settings`, `og3_maplets_gallery`).

## One-time setup

- Build once: `sbatch kit/build.sbatch` (binding + the `_C` advantage kernel that `opengigaflow.rl` imports; prints `IMPORT_OK`).
  After editing sim `.c`/`.h` files, `sbatch kit/build_binding.sbatch` rebuilds only the binding.
- Policy folders: `experiments_og3/seed_N/{config.yaml,final_model.pt}` = copies of `weights/opengigaflow_v_1_0_0_seed_N/`.
- Recorder image: `sbatch kit/screenrec/pull_browser.sbatch`, then
  `singularity exec <sif> python3 -m pip install --target /scratch/ag11023/images/playwright/pylib playwright==1.48.0`.

## The 44 videos with 3.0 self-play settings (11 tasks x 4 partner types, seed 1000)

1. `sbatch kit/sp3/build_sp3.sbatch`: the 31 maplets at 15 Hz (`suite_sp3`, `suite_sp3_allpol`, `bench_sp3*.yaml`).
   The launch lists are the last line of each make_benchmark log:
   `tail -1 sp3/logs/bench_sp3.log > sp3/bench_sp3_list.txt` (same for `_allpol`).
2. `kit/sp3/launch_grid_sp3.sh`: 30 eval jobs (4 partner types x 6 egos; `eval_grid_sp3.sh` runs one).
3. `kit/sp3/grid_post_sp3.sh`: `results_sp3_<partners>.json`.
4. `python3 kit/sp3/build_all_episodes.py <results_prefix> /scratch/ag11023 og3_all_episodes_selfplay_settings [zip_dir]`:
   every HTML replay in one folder (parking ones open with the red reference hidden).
5. `python kit/screenrec/make_manifest.py <videos_root> <manifest.json> 2 1 60 <episodes_dir>`, then
   `sbatch --array=0-43 --cpus-per-task=4 --mem=8gb kit/screenrec/record.sbatch <manifest.json>`
   (headless Chromium, 2x speed, HUD hidden, 60 fps; 2-CPU tasks hang on screenshots).
6. `check_videos.py <manifest.json>` (inside the Playwright SIF), then `results_table.py <out_dir> <results_prefix> <suite>`
   for `results.md` / `results.csv`; `tables_sp3.py <out.md>` for the full PASS/FAIL tables.

## Parking videos (folders 06-08 without the red reference, 12-16)

1. `sbatch kit/sp3park/build_sp3park.sbatch`: the 9 parking variants (`suite_sp3park`, `suite_sp3park_allpol`, `bench_sp3park*.yaml`).
2. `kit/sp3park/launch_grid_park.sh maplet_<name>` per variant, then `kit/sp3park/grid_post_park.sh`
   (`results_sp3park_<partners>.json`, merged with the 31 into `results_sp3all_<partners>.json`).
3. `make_manifest_park.py <episodes_dir> <videos_root> <manifest.json> <folder_number> <scenario>` and `record.sbatch`
   (jobs set `hide_ghost`); `results_park.py <out_dir>` appends sections 12-15 to `results.md`.
   Folders 06-08 reuse their entries from the 44-video manifest with `"hide_ghost": true` added.
4. Self-play chain sweep (folder 16): run `kit/sp3/eval_grid_sp3.sh seed_N selfplay <comma list> grid_sp3park_selfplay seed_1000 30 sp3park`
   for N = 1000, 2000, 3000; `analyze_maplets.py experiments_og3 grid_sp3park_selfplay <suite_sp3park_allpol> <out.json>`;
   `kit/sp3park/chain_sweep_post.py <out.json> <manifest.json> <videos_root>`; `record.sbatch`.
5. `kit/sp3park/build_parking_page.py <gallery_root>` writes `parking_videos.html`;
   `park_test_figure.py <bin> <json> <png>` draws the judged-test design.

## Earlier 10 Hz grid (v5), gallery and case-2 videos

- `kit/launch_grid.sh` / `kit/eval_grid.sh` / `kit/grid_post.sh` (10 Hz suite `suite_v5`), `kit/update_grid_results.py <names>`
  for targeted reruns; `build_grid_gallery.py <suite> <gallery> <results_dir> ...` builds the gallery index.
- `kit/build_episode_folder.py`, `kit/gallery_figures.py`, `kit/scenario_figures.py`: episode zips and key-moment figures.
- Case 1 / case 2 (ego only vs every car on the policy): `kit/eval_maplets.sh`; matplotlib videos: `kit/render_videos.sbatch`
  (`render_maplet_video.py`, job list lines `seed_N:<maplet>`).
- Serve the gallery: `python3 kit/serve_gallery.py <port> <token>` (binds 127.0.0.1; tunnel to the same login node).
