# entdecay SPS 20B run: the entdecay run's launch values unchanged, code from this branch; every kit script sources this.
ENT_COEF_FINAL=0.002
ENT_COEF_ANNEAL_END_STEP=12000000000
ENT_OVERRIDES="train.ent_coef_anneal_end_step=$ENT_COEF_ANNEAL_END_STEP train.ent_coef_final=$ENT_COEF_FINAL"
RCP_OVERRIDES="env.goal_source=map env.lattice_light_in_view=true env.obs_light_facing_only=true env.lattice_oncoming_overtake=true env.lattice_turnaround=true env.reward_trajectory_consistency=2e-3 env.reward_wait_penalty_frac=7e-4 env.reward_oncoming_penalty_frac=2.5e-4 env.reward_wait_full_speed_mps=5.0 train.adv_filter_threshold_scale=5e-3 train.update_epochs=2 train.learning_rate=4e-4 train.checkpoint_keep_interval=250 env.lattice_exit_mode=policy env.obs_rail_frame=true env.lattice_trail_keep_m=60"
MAIN_CONFIG=puffer_drive_spline_werling_hybrid
STEPS=20000000000
CONSTRAINT="a100|h100|h200"
CPUS=24
COMPUTE_CONFIG=ag11023_priority_anygpu_cpu24.yaml
PROGRAM_CONFIG=spline_werling.yaml
ACCOUNTS="torch_pr_355_tandon_priority torch_pr_355_tandon_advanced"
# the tested full sha; launch.sh refuses while it is empty
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}
NICE=0
CONTINUATIONS=4
TIME_MINUTES=2400
ENT_COMMIT=6d807a6ca6e30218d44bc9090240b72a9a01acee
ENT_RUN_NAME=spline_werling_fix20b_hybf5_railcar_policyexit_entdecay
ENT_PREFIX=s20brcpent
ENT_SCRIPT=/scratch/ag11023/experiments/s20brcpent_spline_werling_goal_sourcemap_lattice_light_in_viewtrue_obs_light_facing_onlytrue_lattice_oncomi_512e07f/sbatch_s20brcpent_spline_werling_goal_sourcemap_lattice_light_in_viewtrue_obs_light_facing_onlytrue_lattice_oncomi_512e07f.sh
WORKTREE=/scratch/ag11023/EMERGE/PufferDrive_entdecay_sps
MAIN_TREE=/scratch/ag11023/EMERGE/PufferDrive
RUN_NAME=spline_werling_fix20b_hybf5_railcar_policyexit_entdecay_sps
PREFIX=s20brcpents
KIT=/scratch/ag11023/tmp/claude/entdecay_sps/launch
WANDB_ENTITY=emerge_
WANDB_PROJECT=pufferdrive
