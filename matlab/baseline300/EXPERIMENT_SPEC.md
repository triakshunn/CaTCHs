# Liu et al. 300-trial speed-tracking experiment: exact specification

This is a reference for porting the experiment to Python. It covers the trial generation, initial conditions, the
closed loop, both optimizers, the simulator contract, the metrics and the validation numbers. All paths are relative
to `TA_GaitDesign-master/`. Implementation:
- `experiments/make_specs.m`: trial list;
- `experiments/run_trials.m`: closed loop;
- `experiments/summarize_trials.m`: metrics;
- `experiments/run_parallel.sh`: parallel launcher.

Liu's own code is used unmodified, apart from the 1-line fix in `Step6.MPC/run_Example_naive.m` (§10).

---

## 1. What the paper claims

Liu, Zhao, Gan, Johnson-Roberson, Vasudevan, *Leveraging the Template and Anchor Framework for Safe, Online Robotic
Gait Design*, ICRA 2020 (arXiv 1909.11125), Section VI:

- **Setup:** 300 simulation trials, "the robot is required to track a random desired speed". N = 3 (3-step
  look-ahead). P = [0.25, 2] × [0.15, 0.7].
- **Methods compared:**
  - **naive:** MPC on the template (SBM) speed model, domain constraints only;
  - **proposed:** the same MPC plus Liu's safety constraints (FRS ℓ-functions + Assumption 3 error bounds);
  - **direct:** FROST full-order optimal control. Not reproducible without FROST + Mathematica.
- **Reported:**
  - computation time per decision: naive 0.01 s, direct 93.12 s, proposed 0.11 s;
  - falls: naive 2%, proposed 0%, direct 0%.
- **Protocol** (published version, Section V, as recorded in `ece563-rabbit/README.md` §4; arXiv only has v1,
  which omits it, and the published version is paywalled, so it wasn't re-checked here):
  - desired speed holds a random value for steps 1–4, then switches to a different random value from step 5;
  - both values lie in [0.2, 2] m/s;
  - start on the library gait whose speed is closest to the first value.
- **Not released:** the trial generator and the initial states.

Everything below marked **[choice]** is our reading where the paper is silent.

---

## 2. Notation and units

| Symbol | Meaning |
|---|---|
| `q` (7) | `[x_hip, z_hip, q_torso, q_st_hip, q_st_knee, q_sw_hip, q_sw_knee]`, stance leg = "right" in Liu's code |
| `dq` (7) | time derivative of `q`. State `y = [q; dq]` (14). |
| θ | stance-leg angle `q(3) + q(4) + q(5)/2` (MATLAB 1-based). Mid-stance is θ = π. |
| φ | swing-leg angle `q(3) + q(6) + q(7)/2` |
| y1 | θ̇ = `dq(3) + dq(4) + dq(5)/2` at mid-stance |
| P = (p1, p2) | gait: p1 = nominal average speed (m/s), p2 = step length (m) |
| decision i | at each mid-stance, choose P(i) and simulate one step: mid-stance i → touchdown → mid-stance i+1 |

All indices in this document are MATLAB 1-based, including Sim_results record numbers.

### Liu's scaling (from `Step3.Dynamics_Bounds/my_bnd.mat`, full precision)

```
p_mid     = [1.1198148547043485, 0.40084822428423911]
p_scale   = [1.959623522592409,  0.79797882812103926]
dth_mid   = 0.51002505697130873
dth_scale = 7.804209416541628
th_mid    = 3.1415926535897931    (pi)
th_scale  = 2                     (so the scaled theta is theta - pi: pi -> 0, pi/2 -> -1.5708, 3pi/2 -> +1.5708)

P_scaled  = (P  - p_mid)   * 2 ./ p_scale
y1_scaled = (y1 - dth_mid) * 2 /  dth_scale
```

The reachable-set y1 range is `dth_mid ± dth_scale/2` = [-3.392, 4.412] rad/s.

---

## 3. Trial generation (`make_specs.m` → `experiments/specs_random300.csv`)

| Item | Value |
|---|---|
| Number of trials | 300 (`trial` = 1..300 = row index) |
| RNG | MATLAB `rng(563, 'twister'); v = 0.2 + 1.8 * rand(300, 2)`, so `v1 = v(:,1)`, `v2 = v(:,2)` |
| Distribution [choice] | v1, v2 independent U[0.2, 2]. "Different value" holds with probability 1. |
| CSV columns | `trial, v1, v2, p1_0, p2_0` |

**Python equivalent of the draws** (verified identical to the CSV to 5e-15, which is just the CSV's print precision):
```python
u = np.random.RandomState(563).random_sample(600).reshape(2, 300).T   # MATLAB rand(n,2) is column-major
v1, v2 = 0.2 + 1.8 * u[:, 0], 0.2 + 1.8 * u[:, 1]
```
Simplest: read `specs_random300.csv`.

### 3.1 Start gait P0 [choice]

1. **Library:** `Utils/BezierTools/Bez_fit_res_all.mat`, `P_map` (1770 × 4: columns p1, p2, ptime, theta_len).
   `unique(P_map(:,1:2), 'rows')` gives 1690 gaits on a 0.02 grid, p1 ∈ [0.2, 2.0], p2 ∈ [0.1, 0.8].
2. **Keep gaits inside all of the following.** 1152 gaits remain, p1 ∈ [0.30, 1.98].
   - **Liu's MPC box,** in scaled coordinates: `LB = [-0.8775, -0.7039]`, `UB = [0.8881, 0.7498]`. Unscaled that is
     [0.26, 1.99] × [0.12, 0.70].
   - **Liu's MPC polygon,** in scaled coordinates, with
     `pt = [-0.8775 -0.7039; 0.8881 0.7498; -0.8775 -0.6538; -0.1223 0.7498; -0.7346 -0.7039; 0.8881 0.2986]`:
     ```
     ps2 <= (pt(4,2)-pt(3,2))/(pt(4,1)-pt(3,1)) * (ps1-pt(3,1)) + pt(3,2)     (upper edge)
     ps2 >= (pt(6,2)-pt(5,2))/(pt(6,1)-pt(5,1)) * (ps1-pt(5,1)) + pt(5,2)     (lower edge)
     ```
   - **The paper's P:** p1 ∈ [0.25, 2], p2 ∈ [0.15, 0.7].
3. **Choose:** the grid p1 nearest v1 (all gaits within 1e-9 of the minimum distance). Among those, the p2 whose
   **MPC speed model** `s(P)` is closest to v1. `s` is `para.speed` from `Step6.MPC/online_para.mat` (§6.1),
   evaluated at P_scaled.

Why this rule:
- Ranking by `s(P)` alone picks gaits the robot barely walks, e.g. (1.62, 0.70) for v1 = 0.45. Those trials fall on
  decision 1 under both methods.
- `s(P)` is a fit of actual walking speed and differs from p1. For example, (1.40, 0.63) settles near 1.0 m/s. The
  fit is only valid inside the MPC domain: over the whole library it ranges from −2.4 to 1.5.
- The maximum of `s` over the allowed gaits is about 1.48 m/s. So desired speeds above that can't be tracked by
  either method.

### 3.2 Initial state [choice]

1. **Candidate records:** Liu's recorded data `Step3.Dynamics_Bounds/Sim_results.mat`, `result` (1 × 7957 struct).
   Fields used:
   - `k_minus` (1 × 2), the gait walked on the step before the record;
   - `y_minus` (14 × 1), the mid-stance state.

   Record gaits are continuous and random over p1 ∈ [0.24, 2.0], p2 ∈ [0.10, 0.70].
2. **Ordering:** sort records by squared distance in scaled gait space,
   `sum(((k_minus - p_mid)*2./p_scale - (P0 - p_mid)*2./p_scale).^2)`, ascending (MATLAB `sort`, stable).
3. **Warm-up:** for the nearest record first, then up to the 5th nearest:
   - `q0 = y_minus(1:7)`, `dq0 = y_minus(8:14)`;
   - simulate **2 warm-up steps** with `Sim_RABBIT_walking(q0, dq0, P0(1), P0(2), 0)`, each time setting
     `[q0; dq0] = info(2).state(end, :)`;
   - success = every warm-up step has `numel(info) >= 2` and `err ∈ {0, 2}`;
   - the first record that succeeds is used.
4. **If all 5 fail:** the trial is excluded (err −10). In the main run this happened for 3 trials (232, 238, 241),
   all with start gait (0.70, 0.22).
5. **Trial start:** the state after warm-up, with `P(0) = P0`.
6. **Per-trial log:** the record used is printed as `start: record r, gait [...]`.
   `results/random300_starts.csv` lists, per trial: the spec, `record`, its `k_minus`, `y1_at_decision1` (θ̇ after
   warm-up, the same for both methods) and `warmup_ok`. Use it to check a port's warm-up.

Why not Liu's no-argument initial condition (`Sim_RABBIT_walking.m` lines 25–34: `FindBezTraj(P0)`,
`EvalBezier(Bez, 0.5)`, `dq /= ptime`, `Joint2Hip`):
- With it, warm-up fails (err 8) on almost every gait below 0.8 m/s. The state starts near mid-stance with too little
  momentum, touches down twice and never reaches the next mid-stance (events `1-1`).
- The time-parameterised Bézier (`FindBezTraj(..., 1)`) doesn't fix it.

---

## 4. Closed loop (`run_trials.m`), identical to Liu's `Step6.MPC/run_Example_*.m` loop

```
NSTEP = 15                                         # [choice] as in his examples and Fig. 3
ref   = [v1]*4 + [v2]*(NSTEP - 2)                  # length 17; decision k uses ref[k : k+3] (3-step look-ahead)
state = warm-up state;  P = P0                     # both methods start from the SAME warmed-up state
for k = 1..15:
    preP = P
    y1   = dq(3) + dq(4) + dq(5)/2
    g    = [0.3, 0.1] + (ref(k) - 0.3)/(1.65 - 0.3) * ([1.5, 0.4] - [0.3, 0.1])    # [choice] fmincon guess
    t0 = tic
    if y1 < 0:              Pn = []                                   # both optimizers refuse y1 < 0
    elif method == naive:   Pn = online_opt_naive(y1, ref(k:k+2), 100, g')
    else:                   [Pn, warn] = online_opt_speedtracker(y1, ref(k:k+2), 100, preP, g)
    t_opt = toc(t0)
    if Pn empty:                          err = -2; record; stop trial     # no feasible solution
    if FindBezTraj(Pn(1), Pn(2)) empty:   err = -1; record; stop trial     # gait outside the library grid
    P = Pn(1:2)
    [~, ~, info, err] = Sim_RABBIT_walking(q, dq, P(1), P(2), 0)
    record outputs (§4.1)
    if numel(info) < 2 or err not in {0, 2}: stop trial
    [q; dq] = info(2).state(end, :)
```

- **fmincon guess:** Liu hard-codes (1.5, 0.4) at 1.65 m/s and (0.3, 0.1) at 0.3 m/s. The guess is linear in the
  desired speed through those two points, and extrapolates outside them.
- **Only P(i) is applied.** P(i+1) and P(i+2) are discarded. The problem is re-solved at every mid-stance.
- **`preP`** is the gait applied at the previous decision, P0 at k = 1. The naive method doesn't use it.
- **Timing:** `t_opt` wraps the whole optimizer call. That includes Liu's `load online_para.mat` and
  `load my_bnd.mat`, which he does inside every call, plus fmincon. A Python port that loads once will be faster;
  say which you measure.

### 4.1 Recorded per decision (CSV columns)

| Columns | Meaning |
|---|---|
| `method, trial, k, v1, v2, v_des` | `v_des = ref(k)` |
| `y1` | θ̇ at the decision's mid-stance (optimizer input) |
| `p1m, p2m` | `preP` |
| `p1, p2, p1n, p2n, p1nn, p2nn` | optimizer output P(i), P(i+1), P(i+2), unscaled |
| `warn` | proposed method's warn flag |
| `err` | simulator err code (§7), or −1 / −2 / −10 |
| `y1n` | θ̇ at the end of `info(2)` (mid-stance i+1) = `Y2(end,10) + Y2(end,11) + Y2(end,12)/2` |
| `y2` | φ at the end of `info(1)` (pre-impact) = `Y1(end,3) + Y1(end,6) + Y1(end,7)/2` |
| `y3, y4` | min / max θ over the stacked states of `info(1)` and `info(2)` |
| `speed` | `(info(2).state(end,1) - info(1).state(1,1)) / info(2).time(end)`: Liu's `speed_hist` formula. Time is cumulative within one simulator call. |
| `t_opt, t_sim` | wall-clock seconds |
| `opt_exit` | fmincon status: `converged` (exitflag 1), `feasible_stop` (2), `stopped` (0), `infeasible` (−2), `none` (not called) |
| `ie_seq` | events ending each simulated segment, `-`-separated, e.g. `1-2-1`. Simultaneous events are joined by `+`; `x` = no event in 5 s. |
| `dt_last` | duration of the last segment (s) |

The last three columns come from the logging runner (§8). For Liu's safety outputs, the paper's Theorem 2 requires
y1 ≥ 0, y2 ≤ π, y3 > π/2 and y4 < 3π/2.

---

## 5. Data files the port needs

| File | Content |
|---|---|
| `Utils/BezierTools/Bez_fit_res_all.mat` | `P_map` (1770 × 4), `Bez_map_theta` (1770 × 6 × 5: degree-5 Bézier, 6 control points, 5 coordinates q3..q7), `Bez_map_time` |
| `Utils/BezierTools/FindBezTraj.m`, `EvalBezier.m` | bilinear interpolation of Bézier points on the 0.02 grid (§7.4); evaluation and derivative |
| `Utils/BezierTools/Midstance_y2traj.m` (+ `y_mid.mat`) | guesses the previous gait from a mid-stance state (used inside the simulator) |
| `Step1.Gait_Library/GeneratedData/th0_fit.m`, `th_len_fit.m` | θ0(P) and θ_len(P) fits (phase variable) |
| `Step6.MPC/online_para.mat` | `para`: every polynomial used by the MPC (§6.1) |
| `Step3.Dynamics_Bounds/my_bnd.mat` | scaling constants (§2) |
| `Step3.Dynamics_Bounds/Sim_results.mat` | recorded states for the initial conditions (§3.2) |
| `Utils/Dynamics/*.cc` | FROST-generated C++: `Mmat_five_link_walker`, `Ce{1,2,3}_vec{1..7}_five_link_walker`, `Ge_vec_five_link_walker`, `Jh_RightToe_RightStance`, `dJh_RightToe_RightStance`, `u_leftFootHeight_RightStance`. Can be compiled into a shared library for ctypes. |
| `Utils/Kinematics/Joint2LeftToePos.m`, `Joint2Hip.m` | swing-toe position (step-length check); hip position and velocity from joints |
| `experiments/specs_random300.csv` | the 300 trials |
| `experiments/results/random300_part*.csv` | per-decision results (reference for the port) |

---

## 6. The two optimizers (`Step6.MPC/online_opt_naive.m`, `online_opt_speedtracker.m`)

Decision variable: `p` (6) = scaled [P(i), P(i+1), P(i+2)].

| | naive | proposed |
|---|---|---|
| Cost | `100 (s(P_i) - d1)^2 + (s(P_{i+1}) - d2)^2 + (s(P_{i+2}) - d3)^2`, with s = `para.speed` and d = `ref(k:k+2)` | same |
| Bounds | `LB = [-0.8775 -0.7039]` × 3, `UB = [0.8881 0.7498]` × 3 | same |
| Initial point | `[g_scaled, 0, 0, 0, 0]` | `[g_scaled, 0.6, 0.3, 0.6, 0.3]` |
| fmincon options | `SpecifyObjectiveGradient`, `SpecifyConstraintGradient` = true; `MaxIterations` 1e4; algorithm default (interior-point) | same + `MaxFunctionEvaluations` 1e4 |
| Returns `[]` | only if exitflag == −2. Exitflags 0, 1 and 2 are all applied. | same (+ `warn = 1`) |
| Constraints | 7 (below) | 15 (below) |

**Naive constraints** (all ≤ 0):
- `c1..c6`: polygon upper and lower edges for P(i), P(i+1), P(i+2);
- `c7 = -1 + exclude(y1, P(i))`.

**Proposed constraints** (all ≤ 0). Here `yh_j` = `para.f_yihat(j)`, the SBM template prediction in the scaled
θ chart:

| | Constraint |
|---|---|
| c1, c2 | polygon edges for P(i) |
| c3, c4 | `-Pprime(P(i+1))`, `-Pprime(P(i+2))` |
| c5 | `-1 + exclude(y1, P(i))` |
| c6 | `-100 * ell(y1, P(i))`: the FRS set-inclusion ℓ-function, so y1(i+1..i+3) ≥ 0 |
| c7 | `yh_2(y1, P(i)) + B2_upp(p2(i-1), y1, p2(i))`: y2 ≤ π |
| c8 | `-yh_3(y1, P(i)) - B3_low(y1, P(i)) - 1.5708 + 1e-4`: y3 > π/2 |
| c9 | `yh_4(y1, P(i)) + B4_upp(y1, P(i)) - 1.5708 + 1e-4`: y4 < 3π/2 |
| c10, c11 | `-ell_y2(p2(i), p2(i+1))`, `-ell_y2(p2(i+1), p2(i+2))` |
| c12, c13 | `-ell_y3(P(i+1))`, `-ell_y3(P(i+2))` |
| c14, c15 | `-ell_y4(P(i+1))`, `-ell_y4(P(i+2))` |

All arguments are scaled. `p2(i-1)` comes from `preP`.

### 6.1 Polynomial format in `online_para.mat`

Every `para.<name>.f` holds a row `M` (1 × K) and an exponent matrix `p` (K × nvars). **`p` is stored sparse:
convert it to dense.** The value is

```
f(x) = M @ prod(x[None, :] ** p, axis=1)      # x = the scaled argument row, in the order listed above
```

Gradients `para.<name>.df` have the same format, with one row of `M` per variable.

| `para.` | Terms | Variables | Degree |
|---|---|---|---|
| speed | 28 | p1, p2 | 6 |
| f_yihat(1..4) | 15, 3, 3, 3 | y1, p1, p2 | 4, 2, 2, 2 |
| B2_upp | 165 | p2(i−1), y1, p2(i) | 8 |
| B3_low, B4_upp | 165 | y1, p1, p2 | 8 |
| ell | 680 | y1, p1, p2 | 14 |
| ell_y2 | 91 | p2(i), p2(i+1) | 12 |
| ell_y3, ell_y4 | 91 | p1, p2 | 12 |
| exclude | 1771 | y1, p1, p2 | 20 |
| Pprime | 5 | p1, p2 | 2 |

**fmincon ≠ scipy.** Interior-point from the same start can still land on a different local optimum, and the
proposed method's choices depend on it. For an exact match use fmincon through `matlab.engine`, or accept
decision-level differences and compare statistics.

---

## 7. Simulator contract (`Step2.Walking_Controller/Sim_RABBIT_walking.m`)

`[t, y, info, err] = Sim_RABBIT_walking(q0, dq0, p1, p2, plot_flag)` starts at a mid-stance state. It returns up to
3 segments in `info`, each with fields `time`, `state`, `ie` and `k`:

| Segment | Normal end (event) | Meaning |
|---|---|---|
| 1 | 1 (touchdown) | mid-stance i → touchdown (pre-impact state) |
| 2 | 2 (mid-stance forward) | after impact → mid-stance i+1 |
| 3 | 1 (touchdown) | mid-stance i+1 → next touchdown, same gait (look-ahead check) |

A normal decision gives `ie_seq = 1-2-1`.

### 7.1 Dynamics

- Pinned stance toe. Solve `[M, -Jᵀ; J, 0] [ddq; λ] = [F + B·τ; -dJ·dq]`, where:
  - `J = Jh_RightToe_RightStance(q)` with row 2 removed (x and z constraints only);
  - `B = [0₃ₓ₄; 50·I₄]` (gear ratio 50);
  - `F = calcDriftVector(q, dq)` is the sum of the 21 `Ce*` functions + `Ge_vec`, already = −C·dq − G.
- ode45 on [0, 5] s per segment, `RelTol = AbsTol = 1e-7`.

### 7.2 Controller (motor-side command `u`, joint torque = 50 u)

- **Phase:** `s = clip(1.1 · (θ - θ0)/θ_len, 0, 1)`, with `θ0 = th0_fit(P)` and `θ_len = th_len_fit(P)`.
- **Reference:** `q_des, dq_des = EvalBezier(Bez_theta(P), s)`; `dq_des /= ptime`; `dq_des = 0` if s ∈ {0, 1}.
- **Blending with the previous gait** (before the first touchdown only, i.e. while `flag_smoothPD` = 1, and when θ ≥ π):
  - the previous gait is guessed with `[Bez_m, km] = Midstance_y2traj([q0(3:7); dq0(3:7)])`;
  - `s_m = clip(1.1 · (θ - θ0(km))/θ_len(km), 0, 1)`, and `q_des_m = EvalBezier(Bez_m, s_m)`;
  - `β = 2(s_m - 0.5)` if `θ_len > θ_len_m`, else `(s - s0)/(1 - s0)`; then `β = clip(β, 0, 1)`;
  - `q_des = β·q_des + (1-β)·q_des_m`;
  - `s0 = 1.05 · (θ_start - θ0)/θ_len`, recomputed if segment 1 ends with event 2.
- **PD on the 4 joints**, `q(4:7)` vs `q_des(2:5)`:
  - `Kp = 500·[10, 1, 10, 1]`, `Kd = 0.5·[100, 10, 100, 10]`;
  - `u = -Kp·e - Kd·de + F(4:7)/100`. **The offset divides by 100 while B uses 50.** Port it as is.
  - Saturate `u` to [−30, 30].

### 7.3 Events (all terminal)

| ie | Value | Direction | Meaning |
|---|---|---|---|
| 1 | `u_leftFootHeight_RightStance(q)` | −1 | swing toe touches down |
| 2 | θ − π | +1 | mid-stance, moving forward |
| 3 | θ − π | −1 | mid-stance, rolling back |
| 4 | θ̇ | −1 | θ̇ = 0 (stall) |
| 5 | θ − 3π/2 | +1 | falls forward |

Masks, using time relative to the segment start: all values NaN while `t < 1e-3`; value 4 NaN while `t < 1e-2` or
θ < π.

### 7.4 Impact and checks at touchdown (end of segment 1)

1. `p_foot2 = Joint2LeftToePos(q(3:7))`. If `p_foot2(1) < 0`: **err 4**.
2. **Reset map:**
   - swap legs: `q⁺ = blkdiag(I₃, T)·q`, with T mapping `[q4..q7] → [q6, q7, q4, q5]`; same for dq;
   - plastic impact at the new stance toe: `[M, -Jᵀ; J, 0] [dq⁺; Λ] = [M·dq⁻; 0]`.
3. If θ⁺ > π: **err 3**. The fall is continued with `Sim_RABBIT_fail` for logging, then the call returns.
4. If `p_foot2(1) > p2 + 0.05`: **err 1**. The simulation continues; Liu's loop stops afterwards.
   If `p_foot2(1) < p2 - 0.05`: **err 2** (the loop continues).
5. `FindBezTraj` nudges p by +1e-4 when it lies exactly on the 0.02 grid. It returns `[]` if any of the 4 grid
   corners is missing.

### 7.5 Error codes

| err | Where | Meaning |
|---|---|---|
| 0 | | success |
| 1 / 2 | touchdown | step length > p2 + 5 cm / < p2 − 5 cm |
| 3 | touchdown | θ > π after impact: falls forward. Violates y2 ≤ π. |
| 4 | touchdown or segment 2 | swing toe behind the stance toe at touchdown, or θ̇ = 0 in segment 2 |
| 5 | segment 2 | θ = 3π/2 (falls forward) |
| 6 | segment 1 | rolls back through mid-stance before touchdown |
| 8 | any | **catch-all** for an unexpected event or no event in 5 s. Includes real falls **and** the foot scuff (§9). |

---

## 8. Logging runner

`run_trials.m` now always writes the extra columns `opt_exit`, `ie_seq` and `dt_last`. The main run
(`results/random300_part*.csv`) predates them. Its failed trials were re-run with them
(`results/random300diag_part*.csv`). `opt_exit` is parsed from the message
Liu's fmincon call prints, since he leaves `Display` at its default; a Python port gets the exitflag directly. It
reproduces the main run's decisions and error codes exactly (checked on trials 4 and 7). Everything is
deterministic: the same inputs give the same output.

---

## 9. Metrics (`summarize_trials.m`)

- **Outcome of a trial** = err of its last decision. Trials with err −10 (warm-up failed) are excluded.
  - **fell:** err 3–8;
  - **step too long:** err 1;
  - **no solution:** err −2. The paper admits (OL) may have no feasible solution, so it isn't counted as a fall.
  - **outside library:** err −1;
  - **completed:** k = 15 and err ∈ {0, 2}.
- **Fall rate:** falls / trials, with a Wilson 95% CI.
- **Kinds of fall** (from the last decision's `err`, `ie_seq`, `dt_last` and `y1n`):
  - **scuff:** err 8, exactly 2 segments, the second ends with event 1 and `dt_last < 0.02` s. The old stance foot
    touches the ground again within 20 ms of impact. This is the released simulator's artifact: Liu's recorded data
    never shows it, and the robot hasn't fallen.
  - **forward:** err 3, 5 or 7, or event 5 anywhere.
  - **backward:** err 4 or 6, or err 8 with `y1n < 0` or the last segment ending with event 3 or 4.
  - **other:** any remaining err 8.
- **Certified** (proposed only): the failing decision had `opt_exit ∈ {converged, feasible_stop}`. That means all 15
  of Liu's safety constraints were satisfied, so his Theorem 2 claims N = 3 safe steps.
- **Optimizer time:** median and mean of `t_opt` over all decisions. Run single-process for timing: 6 parallel
  MATLAB processes roughly double it.
- **Speed error:** mean |speed − v_des| over all simulated decisions.

---

## 10. Validation checkpoints for the port

**Dynamics** (Liu's example state):
```
q0  = [0, 0.693374218246076, 0.323279209010822, 2.36287849262207, 1.03743346468823, 2.79486680505606, 1.07713719714608]
dq0 = [1.43439702458653, 0.114754525860054, -0.0994226913800137, 2.66689445269301, -1.03494098801163, -4.03811062635543, 3.03124194921512]
```
- `M(q0)` is symmetric, with minimum eigenvalue 0.9734 and `M(1,1)` = 32.000 kg;
- `F(q0, 0)(2)` = −313.92 N;
- `Sim_RABBIT_walking(q0, dq0, 1.5150, 0.4365)` gives err 0 with `ie = [1 2 1]`;
- θ̇ at the end = 1.7355.

**Kinematics:** `p_RightToe(q0)` = (−0.04394, 0, −2.2e−16), `p_LeftToe(q0)` = (−0.3383, 0, 0.09574).

**Liu's Fig. 3 examples** (`run_Example_naive.m` / `run_Example_proposed.m`, from q0 and dq0 above, P = (1.5150, 0.4365)):

| | Decisions before the switch | At the switch | Outcome |
|---|---|---|---|
| **Naive** (1.65 → 0.3 m/s after 4 decisions) | P = (1.7098, 0.4495) × 4 | (0.3671, 0.1570) | **err 3 at decision 5** |
| **Proposed** (switch after 5 decisions) | (1.7098, 0.4495) × 5 | (0.4267, 0.2662) | **15 decisions, err 0** |

The proposed method's decisions 7–15 are (0.3447, 0.2041), (0.3759, 0.1522), (0.3707, 0.1552), (0.3839, 0.1461),
(0.3878, 0.1419), (0.3896, 0.1393), (0.3315, 0.1689), (0.3910, 0.1364), (0.3282, 0.1696). Its fmincon output
depends on the solver.

The naive script needed one fix: line 75 called `Animate(t_hist, y_hist, [])`, but the function takes two
arguments, so it errored after the simulation finished. It's now `Animate(t_hist, y_hist)`.

**Trial-level references** (this protocol; same as the main run):

| | Trial 4, proposed | Trial 7, naive |
|---|---|---|
| Specs | v1 = 0.2228, v2 = 0.3433, P0 = (0.30, 0.16) | v1 = 1.2275, v2 = 0.8039, P0 = (1.22, 0.54) |
| Start record | 3082, k_minus = (0.315, 0.153) | 6805, k_minus = (1.22, 0.544) |
| Decisions 1–4 | P ≈ (0.31, 0.17), y1 falls from 1.04 to 0.57 | no failure |
| Failing decision | k = 5: y1 = 0.569, preP = (0.312, 0.168) | k = 5: preP = (1.219, 0.544) |
| Chosen gait | **(1.404, 0.700)**, `opt_exit` converged (largest constraint value −7.5e-7, i.e. satisfied) | (0.673, 0.288) |
| Result | err 8, `ie_seq` 1-1, dt_last 1.258 s, **y1n = −1.240**: a real backward fall on a **certified** decision | err 8, `ie_seq` 1-1, **dt_last = 0.004 s**: the foot scuff |

The trial 7 case reproduces the "touches down again 6–13 ms after impact" artifact found when replaying Liu's
`Sim_results.mat`.

---

## 11. Results (main run, 2 Dec 2026)

- **Setup:** MATLAB R2026a on an M4 MacBook (10 cores). 6 processes, 69 min (`run_parallel.sh specs_random300.csv
  random300 6`).
- **Logged re-run:** the 90 trials that didn't complete were re-run with the logging runner. Every outcome was
  identical.
- **Summary:** `summarize_trials('random300', 'random300diag')`.
- **Excluded:** 3 trials whose warm-up failed (§3.2), leaving 297 trials per method. Both methods started from the
  same warmed-up state in each trial.

| | Naive | Proposed | Paper |
|---|---|---|---|
| Trials | 297 | 297 | 300 |
| Decisions made (CSV rows) | 4083 | 3905 | |
| **Falls, err 3–8** | 37 (12.5%, CI 9.2–16.7) | 35 (11.8%, CI 8.6–15.9) | naive 2%, proposed 0% |
| of which foot scuffs | 8 | 6 | |
| **Real falls (excluding scuffs)** | **29 (9.8%, CI 6.9–13.7)** | **29 (9.8%, CI 6.9–13.7)** | |
| Real falls by kind | 5 forward, 18 backward, 6 other | 28 backward, 1 other | |
| Falls on certified decisions | n/a | **34 of 35** (28 of 29 real) | proposed: never falls |
| No feasible solution (err −2) | 0 | 15 (all fmincon "infeasible"; 12 at decision 5) | paper: possible, not counted |
| Gait outside library (err −1) | 0 | 3 (fmincon stopped at p2 = 0.12) | |
| Completed 15 decisions | 260 | 244 | |
| Mean \|speed − desired\| | 0.228 m/s | 0.221 m/s | |
| Optimizer time, single process (pilot: 12 trials, 311 decisions) | median 0.022 s, mean 0.029 s | median 0.097 s, mean 0.115 s | 0.01 s / 0.11 s |
| Optimizer time, 6 parallel processes (inflated) | median 0.047 s | median 0.191 s | |

**Reproduced:** the optimizer time per decision, proposed 0.10–0.12 s vs his 0.11 s. Liu's two Fig. 3 examples
also reproduce (§10).

**Not reproduced:** the fall rates. Naive falls 9.8% (not 2%) and proposed 9.8% (not 0%), with 95% CIs that exclude
both of his numbers.

### Where the proposed method falls

- **The pattern:** 23 of its 28 backward falls follow the same script (the other 5: trials 14, 17, 19, 107, 142). The desired speed is low (median 0.33 m/s).
  The MPC chooses the corner gait P ≈ (1.40–1.42, **0.70**), the step-length limit.
  - fmincon reports `converged`, so every one of Liu's 15 constraints holds and Theorem 2 claims 3 safe steps.
  - The robot then stalls about 56 ms after mid-stance (event 4, θ̇ = 0), or touches down and rolls back
    (y1 = −1.2).
- **Usage count:** the proposed method picked that corner 48 times in 24 trials; 23 of those steps failed. The
  naive method never picked it.
- **Why the corner gets picked:** the MPC's speed polynomial has a spurious dip along p2 = 0.7. It predicts
  s(1.40, 0.70) = 0.40 m/s while s(1.40, 0.60) = 1.17 m/s. For reference, real slow gaits are s(0.34, 0.18) = 0.33
  and s(0.40, 0.17) = 0.35. So for a low desired speed, the corner costs about as little as a real slow gait.
- **Hypothesis, not checked:** from the low-momentum states (y1 = 0.2–0.7 rad/s) where this happens, Liu's
  constraints may reject the real slow gaits while accepting the corner, where their polynomials also extrapolate.
  Testing it means evaluating his 15 constraints at the naive method's choice for the same state.
- **Timing:** real falls happen at decisions 1–2 (14; trials that start slow and jump straight to the corner),
  5–7 (13; after the switch) and 9 or 13 (2).

### Where the naive method falls

- 24 of its 29 real falls are at decision 5, the speed switch.
- 18 backward, 5 forward (err 3, y2 > π: the failure mode of his Fig. 3), 6 other err 8.

### Possible reasons for the gap to the paper

1. **Protocol choices** (§3, §4) differ from his unreleased ones, especially the start states and how slow
   desired speeds (0.2–0.4 m/s) are approached.
2. **The released simulator differs** from the one his bounds were fitted to (`ece563-rabbit/README.md` §3.3). Of
   his recorded successful steps, 83 of 828 fail in it, through the same foot-scuff and θ̇ = 0 events seen here.
3. **The speed-model and constraint polynomials are exploited at the edge of the gait region** (above). That would
   be a real weakness of the method, not an artifact of the port.

Checks that would separate them: rerun with p2 ≤ 0.65; rerun with v ∈ [0.5, 2]; replay the corner decisions with
the constraints evaluated at the naive method's gait.

### Output files

| File | Content |
|---|---|
| `results/random300_part{1..6}.csv` | all decisions, both methods (§4.1 columns, without the last 3) |
| `results/random300diag_part{1..6}{n,p}.csv` | the 90 failed (method, trial) pairs re-run with `opt_exit`, `ie_seq` and `dt_last` |
| `results/random300_starts.csv` | per-trial start record and decision-1 y1 |
| `results/random300_log*.txt`, `random300diag_log*.txt` | MATLAB logs |
| `results/pilot2_part1.csv` | pilot: trials 1–12, single process (timing reference) |
