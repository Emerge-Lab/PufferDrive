#!/bin/bash
#SBATCH --job-name=og3_sp3_build
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=90
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/sp3/logs/%x-%j.out
# 31 v5 maplets rebuilt at 10 Hz (reproduction check vs suite_v5) and at 15 Hz (3.0 self-play eval dt 0.0667), all-policy copies, benchmark yamls.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
S=$K/sp3
M=data_utils/maplets
NAMES="cruise_highway_traffic_town06 cruise_speed_zone_town06 cruise_urban_lights_town05 ebrake_cutin_town06 ebrake_lead_2s_town06 ebrake_lead_tight_town06 ebrake_reveal_stalled_town06 highway_merge_dense_town06 parallel_park_town01 ped_dart_town01 red_light_runner_town05 reverse_behind_bus_town01 reverse_unpark_town01 roundabout_busy_town03 stale_contraflow_town03 stale_detour_crowded_town05 stale_detour_sparse_town05 stale_highway_blockade_town04 stale_highway_bottleneck_town04 stale_highway_short_blockade_town04 stale_kturn_narrow_town01 stale_lane_drop_town06 stale_oncoming_long_town03 stale_oncoming_short_town03 stale_turnaround_crowded_town05 stale_turnaround_sparse_town05 stalled_bus_overtake_town01 tight_unpark_town01 unprotected_left_town05 uturn_cul_de_sac_town03 wrong_way_driver_town01 "
$KIT/venvpy.sh $M/build_maplets.py $S/suite_v5_check $NAMES > $S/logs/build_v5_check.log 2>&1
$KIT/venvpy.sh $M/build_maplets.py --log-dt 0.0667 $K/suite_sp3 $NAMES > $S/logs/build_sp3.log 2>&1
$KIT/venvpy.sh $M/make_allpolicy_suite.py $K/suite_sp3 $K/suite_sp3_allpol > $S/logs/allpol_sp3.log 2>&1
$KIT/venvpy.sh $M/make_benchmark.py $K/suite_sp3 $K/bench_sp3.yaml selfplay > $S/logs/bench_sp3.log 2>&1
$KIT/venvpy.sh $M/make_benchmark.py $K/suite_sp3_allpol $K/bench_sp3_allpol.yaml selfplay > $S/logs/bench_sp3_allpol.log 2>&1
echo ALL_DONE
