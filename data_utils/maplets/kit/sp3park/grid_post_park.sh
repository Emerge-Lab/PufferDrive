#!/bin/bash
# Analyze the forward-goal parking grid into results_sp3park_<traffic>.json, then merge with the 31-maplet sp3 results into results_sp3all_<traffic>.json.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
E=/scratch/ag11023/experiments_og3
for T in scripted idm pdm selfplay; do
  SUITE=$K/suite_sp3park_allpol; [ $T = scripted ] && SUITE=$K/suite_sp3park
  $KIT/venvpy.sh data_utils/maplets/analyze_maplets.py $E grid_sp3park_$T $SUITE $K/sp3park/results_sp3park_$T.json > $K/sp3park/summary_sp3park_$T.txt 2>&1
  python3 -c "
import json, sys
merged = json.load(open('$K/sp3/results_sp3_$T.json'))
park = json.load(open('$K/sp3park/results_sp3park_$T.json'))
assert not set(merged) & set(park)
merged.update(park)
json.dump(merged, open('$K/sp3park/results_sp3all_$T.json', 'w'), indent=1)
print('$T', len(merged), 'maplets')
"
done
