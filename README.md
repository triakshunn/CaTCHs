# CaTCHS: Calibrated Template Certificates for Hybrid Systems

Abhirup Banerjee, Akshunn Trivedi, Ryan Tsai. ECE 563 (Hybrid Systems), University of Michigan, Fall 2026.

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
−134 N push at step 10. Reach-avoid keeps a long step; its hip velocity slows down and the robot stalls before touchdown at
step 11. RL slows down while the command is still high.*

## Requirements

- Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/)
- MATLAB R2026a with the Optimization Toolbox (fmincon, through the MATLAB Engine for Python)
- MOSEK 11, with `MOSEK_TOOLBOX` set to its MATLAB toolbox folder
- PyTorch, for the DR RL and safety filter baselines

## Code overview

- `sim/`: RABBIT simulator, a Python port of Liu et al.'s MATLAB simulator
- `mpc/`: the online MPC, the DR RL policy and the safety filter
- `experiments/`: step data, calibration, stall check, training and trials
- `matlab/liu_matlab/`: Liu et al.'s offline steps and our conformal bounds
- `third_party/TA_GaitDesign/`: Liu et al.'s code

## Getting started

```
git clone --recurse-submodules https://github.com/triakshunn/CaTCHs.git
cd CaTCHs && uv sync
(cd matlab/liu_matlab && ./build_mex.sh)
```

Example: our method at (9, 1)% under pushes in the training range. Results go to `results/`.

```
# 1. step data with pushes (fit / cal / test splits)
uv run python experiments/gen_steps.py --tag push150 --push 150 --scuff 0.03

# 2. calibrated bands at 9% and stall check at 1%
uv run python experiments/liu_step3.py --tag push150
matlab -batch "addpath('matlab/liu_matlab'); setup_liu; conformal_bounds('results/liu_push150', 'results/steps_push150.csv', 0.09, 'results/push150_conf', 'out')"
mv results/push150_conf/liu_confout_a09 results/liu_push150_confout_a09
uv run python experiments/stall_check.py --tag push150 --alphas 0.01

# 3. set inclusions and reachable set of the hip velocity
uv run python experiments/liu_steps4to6.py --tag push150_confout_a09 --dom
matlab -batch "addpath('matlab/liu_matlab'); setup_liu; addpath(getenv('MOSEK_TOOLBOX')); cd('results/liu_push150_confout_a09_dom'); export_b1; gen_ell_y1"
uv run python experiments/reach_table.py push150_confout_a09

# 4. 299 trials
uv run --with "matlabengine>=26.1,<26.2" python experiments/trials.py random300 proposed --para push150_confout_a09 \
    --stall 0.01 --stall-tag push150 --exact --reach3 ystar --plan-domain --fallback --strict --solver fmincon \
    --scuff 0.03 --push 150
```

Baselines on the same trials:

```
uv run --with torch python experiments/rl_train.py c0 0 --fmax 150 --scuff 0.03      # DR RL, fall penalty C = 0
uv run --with torch python experiments/vf_train.py --tag push150 --fit-only           # safety filter
uv run python experiments/trials.py random300 rl:c0 --push 150 --scuff 0.03
uv run python experiments/trials.py random300 vf:push150fit:a10 --push 150 --scuff 0.03   # α = 10%
```

Other settings:

- Pushes: leave out `--push` for none, `--push 150` for the training range, `--push 300 --push-mode fixed` for ±300 N.
- Stated level: bands at 0.02, 0.04, 0.09 or 0.19 (`a02`, `a04`, `a09`, `a19`), stall check at 0.01 (0.005 with `a02`).
- Without pushes: tag `w2` and no `--push`, bands at 0.10 moved to `results/liu_confout_a10`, then
  `--para confout_a10 --stall-tag w2`.
- Liu et al.'s MPC: `proposed --fallback` (no `--para`); the naive MPC: `naive`.
- `uv run python experiments/compare_arms.py` summarizes failures, per-step failure rate and speed error.
