# CaTCHs

Python version of the RABBIT gait-design experiments from Liu et al., *Leveraging the Template and Anchor Framework for
Safe, Online Robotic Gait Design* (ICRA 2020), checked against their MATLAB code. Their repo
([pczhao/TA_GaitDesign](https://github.com/pczhao/TA_GaitDesign)) is a submodule in `third_party/`.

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
