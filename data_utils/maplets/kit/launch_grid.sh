#!/bin/bash
# Submit the full v5 grid: 4 traffic types x 6 egos (selfplay traffic with a non-policy ego: x 3 traffic seeds).
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
OUT=$K/jobs_grid_v5.txt
: > $OUT
for TRAFFIC in scripted idm pdm selfplay; do
  LIST=$(cat $K/bench_v5_list.txt)
  [ $TRAFFIC = scripted ] || LIST=$(cat $K/bench_v5_allpol_list.txt)
  for EGO in seed_1000 seed_2000 seed_3000; do
    echo "$($KIT/eval_grid.sh $EGO $TRAFFIC $LIST grid_v5_$TRAFFIC seed_1000 150) $TRAFFIC $EGO" >> $OUT
  done
  for EGO in reference idm pdm; do
    if [ $TRAFFIC = selfplay ]; then
      for TSEED in seed_1000 seed_2000 seed_3000; do
        echo "$($KIT/eval_grid.sh $EGO $TRAFFIC $LIST grid_v5_$TRAFFIC $TSEED 150) $TRAFFIC ${EGO}_traffic_$TSEED" >> $OUT
      done
    else
      echo "$($KIT/eval_grid.sh $EGO $TRAFFIC $LIST grid_v5_$TRAFFIC seed_1000 150) $TRAFFIC $EGO" >> $OUT
    fi
  done
done
wc -l $OUT
