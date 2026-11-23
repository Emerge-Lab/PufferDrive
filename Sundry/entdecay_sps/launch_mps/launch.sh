#!/bin/bash
# Launch the entdecay SPS run with the MPS launch after dry.sh: entdecay's launch guards, a line-by-line match to entdecay's job script, a W&B name check.
# usage: EXPECTED_COMMIT=<full sha> launch.sh <full sha>   (CHECK_ONLY=1 runs every guard and submits nothing)
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/params.sh"
cd "$KIT"
SHA=$1
[ -n "$EXPECTED_COMMIT" ] || { echo "refusing: set EXPECTED_COMMIT to the tested full sha"; exit 1; }
[ "$SHA" = "$EXPECTED_COMMIT" ] || { echo "refusing: sha $SHA is not EXPECTED_COMMIT $EXPECTED_COMMIT"; exit 1; }
IFS='|' read -r _ NAME DRY_PREFIX DRY_NICE SCRIPT <<< "$(cat dry_scripts_run.txt)"
[ "$DRY_NICE" = "$NICE" ] || { echo "refusing: dry nice differs from params.sh; rerun dry.sh"; exit 1; }
[ "$NAME" = "$RUN_NAME" ] && [ "$DRY_PREFIX" = "$PREFIX" ] || { echo "refusing: dry run name/prefix $NAME/$DRY_PREFIX differ from params.sh"; exit 1; }
python3 "$HERE/same_as_ent_mps.py" "$ENT_SCRIPT" "$SCRIPT" "$ENT_RUN_NAME" "$ENT_PREFIX" "$RUN_NAME" "$PREFIX" "$ENT_CONSTRAINT" "$CONSTRAINT" "$MPS_LINES_FILE" "$ENT_HEARTBEAT_LINE" "$ENT_TRAP_LINE" "$MPS_TRAP_LINE" "$ENT_NICE" "$NICE"
QUERY=$(python3 -c "import json,sys;print(json.dumps({'query':'query{project(name:\"'+sys.argv[2]+'\",entityName:\"'+sys.argv[3]+'\"){run(name:\"'+sys.argv[1]+'\"){id}}}'}))" "$RUN_NAME" "$WANDB_PROJECT" "$WANDB_ENTITY")
WANDB_RUN=$(curl -s --max-time 60 --netrc -H 'Content-Type: application/json' -d "$QUERY" https://api.wandb.ai/graphql | python3 -c "import json,sys;d=json.load(sys.stdin);print('ERROR' if 'errors' in d or d.get('data',{}).get('project') is None else d['data']['project']['run'])")
[ "$WANDB_RUN" = "None" ] || { echo "refusing: W&B run $RUN_NAME exists or the query failed ($WANDB_RUN)"; exit 1; }
ACCOUNT=$(sed -n 's/^#SBATCH --account=//p' "$SCRIPT")
case " $ACCOUNTS " in *" $ACCOUNT "*) ;; *) echo "refusing: account $ACCOUNT is not one of $ACCOUNTS"; exit 1;; esac
grep -q -x -F "#SBATCH --constraint=$CONSTRAINT" "$SCRIPT" || { echo "refusing: constraint is not $CONSTRAINT"; exit 1; }
grep -q -x -F "#SBATCH --cpus-per-task=$CPUS" "$SCRIPT" || { echo "refusing: cpus are not $CPUS"; exit 1; }
REQ="$RCP_OVERRIDES $ENT_OVERRIDES train.total_timesteps=$STEPS run_name=$RUN_NAME tag=$PREFIX wandb=true"
FORBID="maplet reward_velocity_scale transfer adv_filter_threshold_scale=1e-2 update_epochs=3 reward_goal_final_speed_gate guide train.ent_coef= cpu_offload max_minibatch_size lattice_action_design lattice_ignore_feasibility reward_speed_bonus wandb=false resume_state_path load_model_path"
echo "=== run $RUN_NAME nice $NICE account $ACCOUNT constraint $CONSTRAINT cpus $CPUS time $TIME_MINUTES continuations $CONTINUATIONS"
"$HERE/../launch/launch_isolated_ent_sps.sh" "$WORKTREE" "$SHA" "$SCRIPT" "$ACCOUNT" "$NICE" "$TIME_MINUTES" "$CONTINUATIONS" "$REQ" "$FORBID" | tee -a "$KIT/launch_run.log"
