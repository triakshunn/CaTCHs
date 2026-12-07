#!/bin/bash
# Plan step R6, second grid: --fallback in place of --retry, on the server. Usage: bash experiments/grid_fallback.sh [PROCS] [SOLVER]
# Arms per protocol: Liu released; stalls-out a10 and a05 with the exact check; each with no stall check and with it at alpha 5%;
# W2 (Liu's recipe on our simulator) with Liu's ell and with the exact check. SOLVER: trust-constr (default) or fmincon (needs
# MATLAB: run with LD_LIBRARY_PATH=<matlabroot>/bin/glnxa64 and, in the server container, MATLAB_ENGINE_OPTS set for online licensing).
set -u
P=${1:-54}
S=${2:-trust-constr}
W=(); [ "$S" = fmincon ] && W=(--with "matlabengine>=26.1,<26.2")
run() { uv run --python 3.12 "${W[@]}" python experiments/trials.py "$@" --solver "$S" --procs "$P"; }
for proto in random300 jump300; do
  for g in "" "--stall 0.05"; do
    run $proto proposed --fallback $g
    for s in confout_a10 confout_a05; do run $proto proposed --para $s --exact --fallback $g; done
  done
  run $proto proposed --para w2 --fallback
  run $proto proposed --para w2 --exact --fallback
done
