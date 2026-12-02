#!/bin/bash
# Run Liu's closed loop (naive and proposed: his fmincon + his simulator) on every trial of a spec file,
# split over NPROC MATLAB processes.  Usage: ./run_trials_parallel.sh SPECS TAG [NPROC=6]
#   -> results/trials/TAG_{naive,proposed}_part*.csv     (summary: analysis/summarize_trials.py TAG)
# Env: MATLAB (default: `matlab` on PATH, else /Applications/MATLAB_R2026a.app/bin/matlab)
cd "$(dirname "$0")"; HERE="$(pwd)"; SPEC="$HERE/$1"; TAG=$2; NP=${3:-6}; OUT="$HERE/results/trials"; mkdir -p "$OUT"
MATLAB="${MATLAB:-$(command -v matlab || echo /Applications/MATLAB_R2026a.app/bin/matlab)}"
N=$(($(wc -l < "$SPEC") - 1))
for k in $(seq 1 $NP); do
  "$MATLAB" -batch "addpath('$HERE'); idx = $k:$NP:$N; \
    run_trials('naive', '$SPEC', idx, '$OUT/${TAG}_naive_part$k.csv'); \
    run_trials('proposed', '$SPEC', idx, '$OUT/${TAG}_proposed_part$k.csv');" > "$OUT/${TAG}_log$k.txt" 2>&1 &
done
wait; echo done
