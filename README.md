# CaTCHs

Python version of the RABBIT gait-design experiments from Liu et al., *Leveraging the Template and Anchor Framework for
Safe, Online Robotic Gait Design* (ICRA 2020), checked against their MATLAB code. Their repo
([pczhao/TA_GaitDesign](https://github.com/pczhao/TA_GaitDesign)) is a submodule in `third_party/`.

This branch holds the code for our ECE 563 report, *CaTCHS: Calibrated Template Certificates for Hybrid Systems*
(Banerjee, Trivedi, Tsai). The commands for it are under [ECE 563 report](#ece-563-report).

## Setup

```
git clone --recurse-submodules git@github.com:triakshunn/CaTCHs.git
cd CaTCHs
uv sync
```

The `fmincon` solver and everything in `matlab/` need MATLAB (tested with R2026a + Optimization Toolbox; MOSEK only for
Liu's SOS steps).

## Layout

| | |
|---|---|
| `sim/` | walking simulator (`plant.py`, class `W2`), Liu's gait library and walking controller (`rabbit_core.py`) |
| `mpc/` | Liu's online MPC: cost and constraints from his `online_para.mat`; solvers `trust-constr`, `SLSQP` or `fmincon` |
| `experiments/` | `trials.py` runs closed-loop trials, `compare.py` compares them with MATLAB |
| `tests/` | checks against MATLAB values |
| `reference/matlab/` | MATLAB results the checks and comparisons use |
| `matlab/liu_matlab/` | runs Liu's MATLAB code on macOS without FROST; produced `reference/matlab/replay` and `jump300` |
| `matlab/baseline300/` | Liu's 300-trial protocol in MATLAB (`EXPERIMENT_SPEC.md`); produced `reference/matlab/random300` |

## Run

```
uv run python tests/check_w2_vs_matlab.py          # simulator vs MATLAB (~10 min)
uv run python tests/check_mpc_vs_matlab.py         # MPC cost and constraints vs MATLAB

uv run python experiments/trials.py random300 proposed --solver trust-constr
uv run --with "matlabengine>=26.1,<26.2" python experiments/trials.py random300 proposed --solver fmincon --procs 6
uv run python experiments/compare.py random300 --solver fmincon
```

Protocols: `fig3`, `jump300`, `random300`. Methods: `naive`, `proposed`. Results go to `results/` (not tracked).

MATLAB side (from `matlab/liu_matlab/`): `./build_mex.sh` once, then `matlab -batch smoke_test`.
The 300-trial run: `matlab/baseline300/run_parallel.sh specs_random300.csv random300 6`.

## ECE 563 report

Run from the repo root. MATLAB lines need `addpath('matlab/liu_matlab'); setup_liu;` first, and MOSEK on the path.

Step data: `w2` without pushes, `push150` with pushes F ~ U[-150, 150] N.

```
uv run python experiments/gen_steps.py --tag w2
uv run python experiments/gen_steps.py --tag push150 --push 150 --scuff 0.03
```

Calibrated bands and stall check (Sec. III), for each TAG. ALPHAS is the band level α_band: 0.10 for `w2`,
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

Trials (Sec. IV). Every run below is `uv run python experiments/trials.py random300 ... --scuff 0.03`.
The MPC runs (naive, Liu, ours) also take `--strict --solver fmincon` and need
`--with "matlabengine>=26.1,<26.2"` after `uv run`. Use `--procs N` to set the number of parallel workers.

Table I (no pushes):

```
naive
proposed --fallback                                                 # Liu et al., released
proposed --para w2 --fallback                                       # Liu et al., refit
proposed --para confout_a10 --exact --reach3 ystar --plan-domain --fallback                           # ours, bands
proposed --para confout_a10 --exact --reach3 ystar --plan-domain --fallback --stall 0.01 --stall-tag w2   # + stall
```

Table II and Figs. 5–6, for each push condition COND: none (0 N), `--push 150` (ID), or
`--push F --push-mode fixed` with F = 150, 200, 250, 300:

```
proposed --para push150_confout_aXX --stall S --stall-tag push150 --exact --reach3 ystar --plan-domain --fallback COND
    # ours, (XX, S) = (02, 0.005), (04, 0.01), (09, 0.01), (19, 0.01)
rl:cC COND                                                          # DR RL
vf:push150fit:aA COND                                               # safety filter, A = 5, 10, 20
vf:push150fit:0.648930013179779 COND                                # safety filter at 2.5%
```

`uv run python experiments/compare_arms.py` then prints the Table II numbers (all but the 2.5% filter row) and writes
the Fig. 6 data to `results/compare_frontier.csv`.
