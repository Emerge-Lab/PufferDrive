#!/bin/bash
# Submit the full grid on the 15 Hz suite with 3.0's self-play eval settings: 4 traffic types x 6 egos (selfplay traffic with a non-policy ego: x 3 traffic seeds).
K=${OGF_WORK:-/scratch/ag11023/tmp/claude/og3maplets}
KIT=${OGF_CODE:-/scratch/ag11023/EMERGE/PufferDrive_ogf_evals}/data_utils/maplets/kit
OUT=$K/sp3/jobs_grid_sp3.txt
: > $OUT
for TRAFFIC in scripted idm pdm selfplay; do
  LIST=$(cat $K/sp3/bench_sp3_list.txt)
  [ $TRAFFIC = scripted ] || LIST=$(cat $K/sp3/bench_sp3_allpol_list.txt)
  for EGO in seed_1000 seed_2000 seed_3000; do
    echo "$($KIT/sp3/eval_grid_sp3.sh $EGO $TRAFFIC $LIST grid_sp3_$TRAFFIC seed_1000 150) $TRAFFIC $EGO" >> $OUT
  done
  for EGO in reference idm pdm; do
    if [ $TRAFFIC = selfplay ]; then
      for TSEED in seed_1000 seed_2000 seed_3000; do
        echo "$($KIT/sp3/eval_grid_sp3.sh $EGO $TRAFFIC $LIST grid_sp3_$TRAFFIC $TSEED 150) $TRAFFIC ${EGO}_traffic_$TSEED" >> $OUT
      done
    else
      echo "$($KIT/sp3/eval_grid_sp3.sh $EGO $TRAFFIC $LIST grid_sp3_$TRAFFIC seed_1000 150) $TRAFFIC $EGO" >> $OUT
    fi
  done
done
wc -l $OUT
