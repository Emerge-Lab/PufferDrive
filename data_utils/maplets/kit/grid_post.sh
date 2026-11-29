#!/bin/bash
# Analyze the v5 grid runs and draw the per-traffic path overlays.
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
E=/scratch/ag11023/experiments_og3
G=/scratch/ag11023/og3_maplets_gallery
for T in scripted idm pdm selfplay; do
  SUITE=$K/suite_v5_allpol; [ $T = scripted ] && SUITE=$K/suite_v5
  $KIT/venvpy.sh data_utils/maplets/analyze_maplets.py $E grid_v5_$T $SUITE $K/results_grid_$T.json > $K/grid_summary_$T.txt 2>&1
  $KIT/venvpy.sh data_utils/maplets/maplet_paths_overlay.py $SUITE $E grid_v5_$T $G/paths_grid/$T grid:$T 2>&1 | grep -c "^ok"
done
