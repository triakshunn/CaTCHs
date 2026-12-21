# CaTCHS: Calibrated Template Certificates for Hybrid Systems

Abhirup Banerjee, Akshunn Trivedi, Ryan Tsai. ECE 563 (Hybrid Systems), University of Michigan, Fall 2026.

<img src="docs/media/teaser.png" alt="RABBIT walking under pushes and the certified lower edge of the hip velocity" width="480">

*This paper proposes a method to design gaits for the planar biped RABBIT that are certified, at a stated per-step miss
rate, to be tracked by the full-order robot.*

## Introduction

Designing safe gaits online for legged robots can be challenging due to the high dimensionality of its full-order
(anchor) dynamics. A commonly adopted solution is to generate sampled bounds on the error between the anchor and a
simplified (template) model, and use the template to pick gait parameters that remain safe over the anchor's reachable
sets. These provide guarantees only when the sampled error bounds are valid, and bounds built from simulated steps do not
state how often a new step exceeds them. In this work, we propose a method that calibrates said error bounds, using
conformal prediction, to a per-step miss rate stated before testing, and reduces backward falls that were previously
unmodeled with a separately calibrated check. The stated level trades how aggressive the controller may be vs. how often
it is allowed to fail: changing it only requires recalibration, not retraining. On a simulated five-link RABBIT, our
method falls in 14 of 299 trials, against 22 without a certificate. Under external pushes at matched stated levels of 5%
and above, it mostly fails less often than a calibrated reach-avoid filter while tracking the commanded speed nearly as
well, and its stated levels hold on the failures they cover except at the tightest level under out-of-distribution
pushes; domain-randomized reinforcement learning fails least inside its training range but barely tracks the command.
Tightening the level, however, did not reduce closed-loop failures, so in this setting the level bounds the risk rather
than setting it.

## Demo

<img src="docs/media/comparison.gif" alt="Ours, DR RL and Reach-avoid on the same command and pushes" width="900">

*Three controllers that see the same command and pushes. Our method slows toward the command and recovers from the
−134 N push at step 10. Reach-avoid keeps a long step; its hip velocity decays and the robot stalls before touchdown at
step 11. RL slows down while the command is still high.*

## Method

<img src="docs/media/models.png" alt="Anchor RABBIT and template SBM with their walking outputs" width="360">

*The anchor RABBIT model and template Simplified Biped Model used throughout the paper, with their walking outputs.*

<img src="docs/media/pipeline.png" alt="Pipeline" width="900">

*Pipeline. Liu's template, outputs and program are kept. The error bounds are calibrated on held-out steps, a separately
calibrated stall check is added, the reachable set of the hip velocity is computed from the calibrated bands, and the two
plan steps are certified over the whole gait set.*

## Results

<img src="docs/media/sim.png" alt="Ours, the safety filter and DR RL on the same trial" width="900">

*Simulation and tracking results for three controllers that see the same command and pushes: our method at (9, 1)% and
the calibrated safety filter at α = 10%, both at a stated per-step level of 10%, and DR RL without extra fall penalty
(C = 0).*

<img src="docs/media/frontier.png" alt="Speed error against failures per step" width="900">

*Speed error against failures per step; the ideal is the origin (star). Changing the stated level does not move our
method along a trade-off between speed error and failures.*

Comparison over 299 trials without pushes (bands at 10%, stall check at 1%; failures are falls plus scuffs):

| | Completed | Falls fwd. | Falls back | Scuff | Failures | Infeasible solution |
|---|---|---|---|---|---|---|
| Naive MPC | 268 | 5 | 17 | 9 | 31 | 0 |
| Liu et al., released | 253 | 0 | 27 | 9 | 36 | 10 |
| Liu et al., refit | 172 | 0 | 53 | 4 | 57 | 70 |
| Ours, bands | 245 | 0 | 33 | 19 | 52 | 2 |
| Ours, bands + stall | 267 | 0 | 14 | 9 | 23 | 9 |

Comparison over 299 trials with pushes: failed trials per push condition; per-step failure rate (%, with its one-sided
95% Clopper–Pearson bound), speed error (m/s) and infeasible trials in-distribution (ID). Stated: per-step level (%)
fixed before testing.

| | Stated | 0 N | ID | ±150 | ±200 | ±250 | ±300 | Per step | \|v̄−v\| | Infeasible |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, (2, 0.5)% | 2.5 | 41 | 73 | 87 | 93 | 116 | 128 | 1.97 (2.39) | 0.30 | 22 |
| Ours, (4, 1)% | 5 | 36 | 45 | 74 | 90 | 105 | 132 | 1.10 (1.41) | 0.29 | 3 |
| Ours, (9, 1)% | 10 | 33 | 43 | 65 | 83 | 112 | 134 | 1.06 (1.36) | 0.27 | 4 |
| Ours, (19, 1)% | 20 | 39 | 50 | 61 | 88 | 115 | 140 | 1.25 (1.58) | 0.27 | 3 |
| DR RL, C = 0 | – | 9 | 13 | 41 | 82 | 132 | 165 | 0.30 (0.47) | 0.36 | 0 |
| DR RL, C = 5 | – | 3 | 3 | 22 | 68 | 120 | 144 | 0.07 (0.17) | 0.44 | 0 |
| DR RL, C = 50 | – | 0 | 0 | 4 | 40 | 122 | 167 | 0.00 (0.07) | 0.40 | 0 |
| Safety filter, α = 2.5% | 2.5 | 32 | 59 | 73 | 100 | 119 | 135 | 1.46 (1.81) | 0.23 | 0 |
| Safety filter, α = 5% | 5 | 30 | 60 | 68 | 99 | 120 | 136 | 1.49 (1.84) | 0.23 | 0 |
| Safety filter, α = 10% | 10 | 43 | 62 | 82 | 109 | 128 | 141 | 1.55 (1.91) | 0.25 | 0 |
| Safety filter, α = 20% | 20 | 61 | 82 | 92 | 116 | 132 | 146 | 2.15 (2.57) | 0.24 | 0 |

## Requirements

- Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/) (MuJoCo 3.3.7, NumPy, SciPy, pandas, Matplotlib)
- PyTorch, for DR RL and the safety filter
- MATLAB R2026a with the Optimization Toolbox and the MATLAB Engine for Python 26.1, for fmincon
- MOSEK 11, for the SOS steps

## Overview

- `sim/`: RABBIT simulator, a Python port of Liu et al.'s MATLAB simulator
- `mpc/`: the online MPC (Liu's program and our rows), the DR RL policy and the safety filter
- `experiments/`: step data, calibration, stall check, reach tables, training, trials and comparison
- `matlab/liu_matlab/`: Liu's MATLAB steps without FROST, our conformal bounds and set inclusion for y1
- `tests/`, `reference/matlab/`: checks of the port against Liu's MATLAB code
- `third_party/TA_GaitDesign/`: Liu et al.'s code (submodule)

## Getting started

```
git clone --recurse-submodules git@github.com:triakshunn/CaTCHs.git
cd CaTCHs
uv sync
cd matlab/liu_matlab && ./build_mex.sh && matlab -batch smoke_test     # once, for the MATLAB side
```

Checks of the port: `uv run python tests/check_w2_vs_matlab.py` and `uv run python tests/check_mpc_vs_matlab.py`.

### Reproducing the report

Run from the repo root. MATLAB lines need `addpath('matlab/liu_matlab'); setup_liu;` first, and MOSEK on the path.

Step data: `w2` without pushes, `push150` with pushes F ~ U[-150, 150] N.

```
uv run python experiments/gen_steps.py --tag w2
uv run python experiments/gen_steps.py --tag push150 --push 150 --scuff 0.03
```

Calibrated bands and stall check, for each TAG. ALPHAS is the band level α_band: 0.10 for `w2`,
[0.02 0.04 0.09 0.19] for `push150`.

```
uv run python experiments/liu_step3.py --tag TAG                    # Liu's bounds rebuilt on the fit split
matlab -batch "... conformal_bounds('results/liu_TAG', 'results/steps_TAG.csv', ALPHAS, 'results/TAG_conf', 'out')"
uv run python experiments/stall_check.py --tag TAG --alphas 0.005 0.01
```

Move each `results/TAG_conf/liu_confout_aXX` to `results/liu_SET`, with SET = `confout_aXX` (`w2`) or
`push150_confout_aXX`. Then, for each SET:

```
uv run python experiments/liu_steps4to6.py --tag SET --dom          # Liu's set inclusions on the calibrated bands
matlab -batch "... cd('results/liu_SET_dom'); export_b1; gen_ell_y1"
uv run python experiments/reach_table.py SET                        # reach tables L, U and y*
```

Liu et al., refit: `liu_steps4to6.py --tag w2 --dom` on the bounds from `liu_step3.py --tag w2`.

Baselines:

```
uv run --with torch python experiments/rl_train.py cC C --fmax 150 --scuff 0.03    # DR RL, C = 0, 5, 50
uv run --with torch python experiments/vf_train.py --tag push150 --fit-only         # safety filter
```

Trials. Every run below is `uv run python experiments/trials.py random300 ... --scuff 0.03`. The MPC runs (naive, Liu,
ours) also take `--strict --solver fmincon` and need `--with "matlabengine>=26.1,<26.2"` after `uv run`. Use
`--procs N` to set the number of parallel workers.

No pushes:

```
naive
proposed --fallback                                                 # Liu et al., released
proposed --para w2 --fallback                                       # Liu et al., refit
proposed --para confout_a10 --exact --reach3 ystar --plan-domain --fallback                           # ours, bands
proposed --para confout_a10 --exact --reach3 ystar --plan-domain --fallback --stall 0.01 --stall-tag w2   # + stall
```

Pushes, for each condition COND: none (0 N), `--push 150` (ID), or `--push F --push-mode fixed` with
F = 150, 200, 250, 300:

```
proposed --para push150_confout_aXX --stall S --stall-tag push150 --exact --reach3 ystar --plan-domain --fallback COND
    # ours, (XX, S) = (02, 0.005), (04, 0.01), (09, 0.01), (19, 0.01)
rl:cC COND                                                          # DR RL
vf:push150fit:aA COND                                               # safety filter, A = 5, 10, 20
vf:push150fit:0.648930013179779 COND                                # safety filter at 2.5%
```

`uv run python experiments/compare_arms.py` then prints the push table (all but the 2.5% filter row) and writes the
speed-error plot's data to `results/compare_frontier.csv`.

## Citation

```bibtex
@misc{banerjee2026catchs,
  title  = {{CaTCHS}: Calibrated Template Certificates for Hybrid Systems},
  author = {Banerjee, Abhirup and Trivedi, Akshunn and Tsai, Ryan},
  note   = {ECE 563 course project, University of Michigan},
  year   = {2026}
}
```

## Related projects

J. Liu, P. Zhao, Z. Gan, M. Johnson-Roberson, and R. Vasudevan, "Leveraging the template and anchor framework for safe,
online robotic gait design," ICRA 2020. Code: [pczhao/TA_GaitDesign](https://github.com/pczhao/TA_GaitDesign).

## Credits

Abhirup Banerjee, Akshunn Trivedi, Ryan Tsai (University of Michigan). Generative AI (Claude) was used to assist writing
code for the experiments.
