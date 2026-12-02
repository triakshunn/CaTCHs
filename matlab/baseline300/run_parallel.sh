#!/bin/bash
# Run run_trials.m (naive and proposed) on every trial of a spec file, split over NPROC MATLAB processes.
# Usage: ./run_parallel.sh SPECS TAG [NPROC=6]   ->  results/TAG_part*.csv, results/TAG_log*.txt
# Summary afterwards, in MATLAB from this folder: run('../liu_matlab/setup_liu.m'); summarize_trials('TAG')
# Env: MATLAB (default: `matlab` on PATH, else /Applications/MATLAB_R2026a.app/bin/matlab)
cd "$(dirname "$0")"; HERE="$(pwd)"; SPEC="$HERE/$1"; TAG=$2; NP=${3:-6}; OUT="$HERE/results"; mkdir -p "$OUT"
MATLAB="${MATLAB:-$(command -v matlab || echo /Applications/MATLAB_R2026a.app/bin/matlab)}"
N=$(($(wc -l < "$SPEC") - 1))
for k in $(seq 1 $NP); do
  "$MATLAB" -batch "run('$HERE/../liu_matlab/setup_liu.m'); run_trials('$SPEC', $k:$NP:$N, '$OUT/${TAG}_part$k.csv');" \
    > "$OUT/${TAG}_log$k.txt" 2>&1 &
done
wait; echo done
