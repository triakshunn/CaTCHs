#!/bin/bash
# CaTCh push comparison (Dec 7): every arm on random300 with the 30 ms scuff window, over the push conditions, the same pushes
# for every arm (trials.py's push RNG, seed 7). Needs results/liu_push150_confout_a10_dom + stall_g_push150.mat (our chain),
# results/rl/rl_c{0,5,50}.npz (experiments/rl_train.py), results/vf/vf_push150.npz (experiments/vf_train.py); then
# experiments/compare_arms.py. Ours runs fmincon: MATLAB env as experiments/grid_fallback.sh.
# Usage: bash experiments/sweep_push.sh ["ours rl vf"] [PROCS_FMINCON=24] [PROCS=40]
set -u
ARMS=${1:-"ours rl vf"}; PM=${2:-24}; PP=${3:-40}
CONDS=("" "--push 150" "--push 150 --push-mode fixed" "--push 200 --push-mode fixed" "--push 250 --push-mode fixed" "--push 300 --push-mode fixed")
run() { uv run --python 3.12 "$@" --scuff 0.03; }
for c in "${CONDS[@]}"; do
  if [[ $ARMS == *ours* ]]; then
    run --with "matlabengine>=26.1,<26.2" python experiments/trials.py random300 proposed --para push150_confout_a10 --exact \
        --stall 0.01 --stall-tag push150 --fallback --solver fmincon --procs $PM $c
  fi
  if [[ $ARMS == *rl* ]]; then for C in 0 5 50; do run python experiments/trials.py random300 rl:c$C --procs $PP $c; done; fi
  if [[ $ARMS == *vf* ]]; then for t in 0.9 0.97; do run python experiments/trials.py random300 vf:push150:$t --procs $PP $c; done; fi
done
