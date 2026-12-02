#!/bin/bash
# Replay a random sample (seed 0) of Liu's recorded steps (Sim_results.mat) through his simulator, split over NPROC
# MATLAB processes.  Usage: ./run_replay_parallel.sh [NSAMPLE=900] [NPROC=6]  -> results/replay/part_*.csv
# Env: MATLAB (default: `matlab` on PATH, else /Applications/MATLAB_R2026a.app/bin/matlab)
cd "$(dirname "$0")"; NS=${1:-900}; NP=${2:-6}; HERE="$(pwd)"; mkdir -p results/replay
MATLAB="${MATLAB:-$(command -v matlab || echo /Applications/MATLAB_R2026a.app/bin/matlab)}"
for k in $(seq 1 $NP); do
  "$MATLAB" -batch "addpath('$HERE'); setup_liu; rng(0); S = load('Sim_results.mat'); \
    idx = sort(randperm(numel(S.result), $NS)); idx = idx($k:$NP:end); \
    replay_liu_data(idx, '$HERE/results/replay/part_$k.csv');" > results/replay/log_$k.txt 2>&1 &
done
wait; echo done
