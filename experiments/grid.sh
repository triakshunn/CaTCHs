#!/bin/bash
# Plan step R6: the closed-loop grid, every arm on one machine (the server), trust-constr. Usage: bash experiments/grid.sh [PROCS]
# Arms per protocol: naive; Liu released as is; Liu released + retry; the four rebuilt sets with the exact check + retry;
# stalls-out a05 with Liu's ell + retry (exact vs ell); each certified arm with no stall check and with it at alpha 1, 2, 5%.
set -u
P=${1:-54}
run() { uv run --python 3.12 python experiments/trials.py "$@" --procs "$P"; }
for proto in random300 jump300; do
  run $proto naive
  run $proto proposed
  for g in "" "--stall 0.01" "--stall 0.02" "--stall 0.05"; do
    run $proto proposed --retry $g
    for s in w2 confout_a10 confout_a05 confout_a01; do run $proto proposed --para $s --exact --retry $g; done
  done
  for g in "" "--stall 0.01"; do run $proto proposed --para confout_a05 --retry $g; done
done
