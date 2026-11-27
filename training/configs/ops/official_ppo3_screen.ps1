# PPO run 3 (2026-11-27 morning): continues RL from PPO run 2 last checkpoint u724 (val s0 tie with bc2, freedoom2 28.5 vs 23.4).
# Same gentle settings as run 2; fresh optimizer and return scale, so a short value warm-up (20).
param([string]$RunDir = "runs/official/ppo3_screen", [int]$MaxSeconds = 3600, [string]$InitFrom = "runs/official/ppo2_screen/checkpoint_u000724.pt")
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$env:CUDA_VISIBLE_DEVICES = "-1"
python -u -m train.run_doom --env official --maps generated --shaping official_score `
  --workers 8 --envs-per-worker 4 --allow-multi-instance 32 --torch-threads 4 --device cpu `
  --curriculum-config curriculum/config_official_b4.json `
  --init-from $InitFrom --value-warmup-updates 20 --lr 2e-5 --lr-warmup-updates 100 `
  --clip 0.1 --epochs 2 --kl-stop 0.02 --entropy-coef 0.002 --goal-head-coef 0.5 `
  --bc-data data/teacher/off_v2_route,data/teacher/off_v2_route_b4,data/teacher/off_v2_explore --bc-max-gb 1.0 `
  --bc-coef 1.0 --bc-coef-final 1.0 --bc-decay-mode exp --bc-decay-rate 0.9995 `
  --checkpoint-every-updates 50 --max-seconds $MaxSeconds --run-dir $RunDir

