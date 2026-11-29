#!/bin/bash
# Submit the 4 traffic x 6 ego grid for the forward-goal parking maplet (15 Hz, 3.0 self-play eval settings, bench_sp3park*.yaml).
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
G=$KIT/sp3/eval_grid_sp3.sh
LIST=${1:-maplet_parallel_park_forward_town01}
OUT=$K/sp3park/jobs_grid_$LIST.txt
: > $OUT
for TRAFFIC in scripted idm pdm selfplay; do
  for EGO in seed_1000 seed_2000 seed_3000; do
    echo "$($G $EGO $TRAFFIC $LIST grid_sp3park_$TRAFFIC seed_1000 30 sp3park) $TRAFFIC $EGO" >> $OUT
  done
  for EGO in reference idm pdm; do
    if [ $TRAFFIC = selfplay ]; then
      for TSEED in seed_1000 seed_2000 seed_3000; do
        echo "$($G $EGO $TRAFFIC $LIST grid_sp3park_$TRAFFIC $TSEED 30 sp3park) $TRAFFIC ${EGO}_traffic_$TSEED" >> $OUT
      done
    else
      echo "$($G $EGO $TRAFFIC $LIST grid_sp3park_$TRAFFIC seed_1000 30 sp3park) $TRAFFIC $EGO" >> $OUT
    fi
  done
done
wc -l $OUT
