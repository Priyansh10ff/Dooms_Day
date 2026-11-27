# PPO run 1 on the official doom_env (2026-11-26 evening), from the imitation model runs/official/bc2_screen.pt.
# Settings carry today's lessons: value + lr warm-up, small clip, KL stop, entropy bonus 0.005
# (day run 1b collapsed without it), imitation pull decaying to a 0.75 floor, checkpoints every
# 50 updates for averaging and mid-run validation. 8 workers x 4 envs (581 decisions/s, 3 GiB free).
# Imitation pull uses the batch-4 route data + exploration data only (about 400k decisions): all three
# sets held ~1.9 GiB in the main process at the 19:35 smoke, too much next to 32 engines.
param([string]$RunDir = "runs/official/ppo2_screen", [int]$MaxSeconds = 3600, [string]$InitFrom = "runs/official/bc2_screen.pt")
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$env:CUDA_VISIBLE_DEVICES = "-1"
python -u -m train.run_doom --env official --maps generated --shaping official_score `
  --workers 8 --envs-per-worker 4 --allow-multi-instance 32 --torch-threads 4 --device cpu `
  --curriculum-config curriculum/config_official_b4.json `
  --init-from $InitFrom --value-warmup-updates 50 --lr 2e-5 --lr-warmup-updates 100 `
  --clip 0.1 --epochs 2 --kl-stop 0.02 --entropy-coef 0.002 --goal-head-coef 0.5 `
  --bc-data data/teacher/off_v2_route,data/teacher/off_v2_route_b4,data/teacher/off_v2_explore --bc-max-gb 1.0 `
  --bc-coef 1.0 --bc-coef-final 1.0 --bc-decay-mode exp --bc-decay-rate 0.9995 `
  --checkpoint-every-updates 50 --max-seconds $MaxSeconds --run-dir $RunDir

