#!/bin/bash
# Analyze the sp3 grid runs (15 Hz suite, 3.0 self-play eval settings) into results_sp3_<traffic>.json.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
E=/scratch/ag11023/experiments_og3
for T in scripted idm pdm selfplay; do
  SUITE=$K/suite_sp3_allpol; [ $T = scripted ] && SUITE=$K/suite_sp3
  $KIT/venvpy.sh data_utils/maplets/analyze_maplets.py $E grid_sp3_$T $SUITE $K/sp3/results_sp3_$T.json > $K/sp3/summary_sp3_$T.txt 2>&1
done
