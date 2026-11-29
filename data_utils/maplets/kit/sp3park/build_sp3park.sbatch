#!/bin/bash
#SBATCH --job-name=og3_sp3park_build
#SBATCH --account=torch_pr_355_general
#SBATCH --partition=cpu_short
#SBATCH --time=120
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/ag11023/tmp/claude/og3maplets/sp3park/logs/%x-%j.out
# Parking variants at 15 Hz (3.0 self-play eval dt 0.0667), all-policy copies and benchmark yamls; parallel_park_town01 itself is in build_sp3.sbatch.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
S=$K/sp3park
M=data_utils/maplets
NAMES="parallel_park_forward_town01 parallel_park_front_small_goal_town01 parallel_park_test_town01 parallel_park_goal_chain_town01 parallel_park_goal_chain_60s_town01 parallel_park_goal_chain_2m_town01 parallel_park_goal_chain_4m_town01 parallel_park_goal_chain_6m_town01 parallel_park_goal_chain_4m_120s_town01"
mkdir -p $S/logs
$KIT/venvpy.sh $M/build_maplets.py --log-dt 0.0667 $K/suite_sp3park $NAMES > $S/logs/build_sp3park.log 2>&1
$KIT/venvpy.sh $M/make_allpolicy_suite.py $K/suite_sp3park $K/suite_sp3park_allpol > $S/logs/allpol_sp3park.log 2>&1
$KIT/venvpy.sh $M/make_benchmark.py $K/suite_sp3park $K/bench_sp3park.yaml selfplay > $S/logs/bench_sp3park.log 2>&1
$KIT/venvpy.sh $M/make_benchmark.py $K/suite_sp3park_allpol $K/bench_sp3park_allpol.yaml selfplay > $S/logs/bench_sp3park_allpol.log 2>&1
echo ALL_DONE
