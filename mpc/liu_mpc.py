"""Liu's online MPC (Step6.MPC/online_opt_speedtracker.m = 'proposed', online_opt_naive.m = 'naive') in Python.

Decision variable p (6) = scaled [P(i), P(i+1), P(i+2)]. Cost, constraints (c <= 0) and their gradients are Liu's,
term by term, from the polynomials in online_para.mat (mpc/polys.py). Only the solver can differ (SOLVERS): a scipy solver
in place of fmincon (interior-point), or fmincon itself (solver='fmincon': Liu's own online_opt_*.m, unmodified, through
the MATLAB Engine for Python; needs MATLAB, e.g. uv run --with "matlabengine>=26.1,<26.2" ... for R2026a). Liu's callers apply the
answer unless fmincon reports that no feasible point was found (exitflag -2); for the scipy solvers that is a final
constraint violation above fmincon's ConstraintTolerance (1e-6).
Optional stall check (Stall, plan step R5): one more constraint on P(i), g(y1, P(i), (P(i) - P(i-1)) / 2) <= tau, from
experiments/stall_check.py; with fmincon it runs matlab/liu_matlab/online_opt_stall.m, Liu's optimizer with that row added.
Optional exact check (b1 = mpc.polys.load_b1, plan step R5b; with fmincon, online_opt_stall.m with B1_low.mat): row 5, Liu's ell (an SOS inner approximation),
is replaced by the first step's exact lower edge, y1hat + B1_low >= 0 rad/s. One step on any gait in K (Liu's disc P') never
takes y1 below 0 from a speed in [0, 3.6] rad/s in our bound sets with alpha_band >= 4% (it does at 0.5%).
Optional plan domain (l1 = mpc.polys.load_ell_y1; with fmincon, online_opt_stall.m with ell_y1_online.mat): the plan gaits
P(i+1), P(i+2) range over the gait domain polygon, as Liu's (OL), instead of P'; ell_y1 >= 0 on each
(matlab/liu_matlab/gen_ell_y1.m) certifies y1 >= 0 on those steps from any y1 in [0, 3.6] rad/s.
Optional exact 3-step reach rows (r3 = Reach3, Dec 17; with fmincon, online_opt_stall.m with reach3_K.mat; on top of the
exact check): the reachable y1 over the next 3 steps, step 1 on P(i) at the measured y1 (I1 from yhat1 + B1_low, B1_upp),
steps 2-3 on the worst gait in Liu's disc K (I2, I3 from the tables of experiments/reach_table.py), with no SOS; rows
appended at the end: I1 top <= 3.63 rad/s, bottom of I1, I2, I3 >= 0, top of I2, I3 <= 3.63 ('full'), or the bottom
row alone ('lower'). Where B1's band crosses, its two edges are swapped (hull; see Reach3).
'ystar' (Dec 18): the same check as 'full', reduced offline to I1 in [0, y*] (Reach3.ystar from the same tables), so the
rows are smooth polynomials with exact gradients: both edges of I1 <= y*, and B1_upp's edge >= 0 (B1_low's is the exact row)."""
import io, os, time, warnings
import numpy as np, scipy.io as sio
from scipy.optimize import minimize, Bounds, NonlinearConstraint
from .polys import load_para, load_b1, scale_y1, scale_P, unscale_P, PARA_FILE, REPO, ROOT

N_WEIGHT = 100                                        # weight on the first step's speed error (his scripts pass n = 100)
LB = np.array([-0.8775, -0.7039] * 3)                 # box on the scaled gaits (both optimizers)
UB = np.array([0.8881, 0.7498] * 3)
PT = np.array([[-0.8775, -0.7039], [0.8881, 0.7498], [-0.8775, -0.6538],
               [-0.1223, 0.7498], [-0.7346, -0.7039], [0.8881, 0.2986]])          # vertices of the gait domain polygon
SLOPE_UP = (PT[3, 1] - PT[2, 1]) / (PT[3, 0] - PT[2, 0])                          # upper edge through pt3, pt4
SLOPE_LO = (PT[5, 1] - PT[4, 1]) / (PT[5, 0] - PT[4, 0])                          # lower edge through pt5, pt6
FEAS_TOL = 1e-6                                       # fmincon's default ConstraintTolerance
STALL_FILE = os.path.join(ROOT, 'results', 'stall_g_w2.mat')
Y1_ZERO = scale_y1(0.0)                               # y1 = 0 rad/s, scaled
Y1_MAX = 0.8                                          # top of Liu's Y1 (gen_ell.m), scaled = 3.63 rad/s


def polygon(pa, pb):
    """The two polygon edges for one scaled gait (pa, pb), as c <= 0, and their gradients."""
    c = [pb - (SLOPE_UP * (pa - PT[2, 0]) + PT[2, 1]), -pb + (SLOPE_LO * (pa - PT[4, 0]) + PT[4, 1])]
    return c, [[-SLOPE_UP, 1.0], [SLOPE_LO, -1.0]]


def cost(p, d, L, n=N_WEIGHT):
    """n (s1 - d1)^2 + (s2 - d2)^2 + (s3 - d3)^2, s = Liu's speed model of each gait; and its gradient."""
    f, g = 0.0, np.zeros(6)
    for j, w in enumerate((n, 1, 1)):
        a, b = p[2 * j], p[2 * j + 1]
        e = L['speed'](a, b) - d[j]
        f += w * e ** 2
        g[2 * j:2 * j + 2] = 2 * w * e * L['speed'].grad(a, b)
    return f, g


class Stall:
    """The stall check of experiments/stall_check.py at one alpha: g(y1, P(i), (P(i) - P(i-1)) / 2) - tau <= 0, scaled."""
    def __init__(self, alpha, path=STALL_FILE):
        S = sio.loadmat(path, squeeze_me=True)
        self.path, self.M, self.p = path, S['M'], S['p']
        self.tau = float(S['tau'][np.flatnonzero(np.isclose(S['alphas'], alpha))[0]])

    def at(self, y1s, preps):
        """g - tau and its gradient w.r.t. P(i), as a function of the scaled P(i), for y1s and the scaled P(i-1) preps."""
        def f(P):
            x = np.r_[y1s, P, (P - preps) / 2]
            d = lambda j: self.p[:, j] * np.prod(x ** np.where(np.arange(5) == j, np.maximum(self.p - 1, 0), self.p), axis=1)
            return self.M @ np.prod(x ** self.p, axis=1) - self.tau, np.array([self.M @ (d(1) + d(3) / 2), self.M @ (d(2) + d(4) / 2)])
        return f


class Reach3:
    """The exact 3-step reach rows of one bound set (online_opt_stall.m's reach3_rows, same arithmetic), c <= 0, scaled.
    mode 'full': I1 top - 3.63 rad/s, 0 - bottom of I1, I2 and I3, top of I2 and I3 - 3.63; 'lower': the middle row.
    I(k+1) = [min of L over I(k), max of U over I(k)], the tables' linear interpolation, I(k) clipped to the tables' range.
    Hull where B1's band crosses (B1_upp < B1_low): the next speed is anywhere between the two edges, swapped, in I1 and in
    the tables.
    mode 'ystar': I1 in [0, y*] gives R3 in [0, 3.63] when one K step from [0, 3.63] never goes below 0 (min L >= 0 there,
    asserted): then the bottoms of I2, I3 are >= 0, and with Ubar the running max of U, the tops are <= Ubar(top of I1) and
    <= Ubar(Ubar(top of I1)). y* = the largest table speed <= 3.63 with both <= 3.63. Rows: B1_upp's edge - y*, B1_low's
    edge - y*, 0 - B1_upp's edge (I1's two edges in either order, as the hull)."""
    def __init__(self, para_file, mode='full'):
        self.path, self.mode = os.path.join(os.path.dirname(para_file), 'reach3_K.mat'), mode
        T = sio.loadmat(self.path, squeeze_me=True)
        self.y, self.L, self.U = (np.asarray(T[k], float).ravel() for k in ('y', 'L', 'U'))
        self.lo, self.up = load_b1(para_file), load_b1(para_file, 'upp')
        if mode == 'ystar':
            assert self.L[self.y <= Y1_MAX].min() >= Y1_ZERO, self.path
            self.ystar = Reach3.y_star(self.y, self.U)

    @staticmethod
    def y_star(y, U):
        Ub = np.maximum.accumulate(U)
        ok = (y <= Y1_MAX) & (Ub <= Y1_MAX) & (np.interp(Ub, y, Ub) <= Y1_MAX)
        return float(y[ok].max())

    def _next(self, a, b):
        a, b = np.clip([a, b], self.y[0], self.y[-1])
        inner = (self.y > a) & (self.y < b)
        return min(np.min(np.interp([a, b], self.y, self.L)), np.min(self.L[inner], initial=np.inf)), \
               max(np.max(np.interp([a, b], self.y, self.U)), np.max(self.U[inner], initial=-np.inf))

    def c(self, y1s, p1, p2, yhat1):
        f = yhat1(y1s, p1, p2)
        if self.mode == 'ystar':
            a, b = f + self.lo(y1s, p1, p2), f + self.up(y1s, p1, p2)
            return np.array([b - self.ystar, a - self.ystar, Y1_ZERO - b])
        lo1, hi1 = sorted((f + self.lo(y1s, p1, p2), f + self.up(y1s, p1, p2)))   # hull: swapped where crossed
        lo2, hi2 = self._next(lo1, hi1)
        lo3, hi3 = self._next(lo2, hi2)
        low = Y1_ZERO - min(lo1, lo2, lo3)
        return np.array([hi1 - Y1_MAX, low, max(hi2, hi3) - Y1_MAX]) if self.mode == 'full' else np.array([low])

    def rows(self, y1s, p1, p2, yhat1, h=1e-6):
        """c and its Jacobian (central differences in P(i); the tables have corners; exact for 'ystar')."""
        if self.mode == 'ystar':
            g = yhat1.grad(y1s, p1, p2)
            gl, gu = g + self.lo.grad(y1s, p1, p2), g + self.up.grad(y1s, p1, p2)
            J = np.zeros((3, 6)); J[0, :2], J[1, :2], J[2, :2] = gu, gl, -gu
            return self.c(y1s, p1, p2, yhat1), J
        J = np.zeros((1 + 2 * (self.mode == 'full'), 6))
        for j, e in ((0, (h, 0)), (1, (0, h))):
            J[:, j] = (self.c(y1s, p1 + e[0], p2 + e[1], yhat1) - self.c(y1s, p1 - e[0], p2 - e[1], yhat1)) / (2 * h)
        return self.c(y1s, p1, p2, yhat1), J


def constraints_proposed(p, y1s, prep2s, L, stall=None, b1=None, l1=None, r3=None):
    """online_opt_speedtracker.m nlconstr: 15 constraints (c <= 0) and their 15 x 6 Jacobian; with stall (Stall.at), a
    16th row, the stall check on P(i); with b1 (load_b1), row 5 is the exact first-step check in place of ell; with l1
    (load_ell_y1), rows 2-3 are the plan gaits' polygon upper edges in place of P', and 4 rows follow at the end: their
    lower edges and -ell_y1 on each (online_opt_stall.m's y1_file); with r3 (Reach3), its rows last."""
    c, J = np.zeros(15), np.zeros((15, 6))
    p1, p2, p3, p4, p5, p6 = p
    c[0:2], J[0:2, 0:2] = polygon(p1, p2)                                          # P(i) in the gait domain
    c[2], J[2, 2:4] = -L['Pprime'](p3, p4), -L['Pprime'].grad(p3, p4)             # P(i+1), P(i+2) in K
    c[3], J[3, 4:6] = -L['Pprime'](p5, p6), -L['Pprime'].grad(p5, p6)
    if l1 is not None:                                                              # plan gaits in the gait domain (OL)
        (c[2], _), (J[2, 2:4], _) = polygon(p3, p4)
        (c[3], _), (J[3, 4:6], _) = polygon(p5, p6)
    c[4], J[4, 0:2] = -1 + L['exclude'](y1s, p1, p2), L['exclude'].grad(y1s, p1, p2)
    c[5], J[5, 0:2] = -L['ell'](y1s, p1, p2) * 100, -L['ell'].grad(y1s, p1, p2) * 100          # y1 >= 0 for N steps
    if b1 is not None:                                                              # exact: y1(i+1) >= 0 rad/s
        c[5] = Y1_ZERO - L['yhat1'](y1s, p1, p2) - b1(y1s, p1, p2)
        J[5, 0:2] = -L['yhat1'].grad(y1s, p1, p2) - b1.grad(y1s, p1, p2)
    gB2 = L['B2_upp'].grad(prep2s, y1s, p2)                                         # rows: d/dp2(i-1), d/dp2(i)
    c[6] = L['yhat2'](y1s, p1, p2) + L['B2_upp'](prep2s, y1s, p2) - 0                # y2 <= pi
    J[6, 0:2] = L['yhat2'].grad(y1s, p1, p2); J[6, 1] += gB2[1]
    c[7] = -L['yhat3'](y1s, p1, p2) - L['B3_low'](y1s, p1, p2) + (-1.5708) + 0.0001  # y3 > pi/2
    J[7, 0:2] = -L['yhat3'].grad(y1s, p1, p2) - L['B3_low'].grad(y1s, p1, p2)
    c[8] = L['yhat4'](y1s, p1, p2) + L['B4_upp'](y1s, p1, p2) - 1.5708 + 0.0001      # y4 < 3 pi/2
    J[8, 0:2] = L['yhat4'].grad(y1s, p1, p2) + L['B4_upp'].grad(y1s, p1, p2)
    g = L['ell_y2'].grad(p2, p4); c[9] = -L['ell_y2'](p2, p4); J[9, 1], J[9, 3] = -g[0], -g[1]
    g = L['ell_y2'].grad(p4, p6); c[10] = -L['ell_y2'](p4, p6); J[10, 3], J[10, 5] = -g[0], -g[1]
    c[11], J[11, 2:4] = -L['ell_y3'](p3, p4), -L['ell_y3'].grad(p3, p4)
    c[12], J[12, 4:6] = -L['ell_y3'](p5, p6), -L['ell_y3'].grad(p5, p6)
    c[13], J[13, 2:4] = -L['ell_y4'](p3, p4), -L['ell_y4'].grad(p3, p4)
    c[14], J[14, 4:6] = -L['ell_y4'](p5, p6), -L['ell_y4'].grad(p5, p6)
    if stall is not None:
        s, gs = stall(p[:2])
        c, J = np.r_[c, s], np.r_[J, [np.r_[gs, 0, 0, 0, 0]]]
    if l1 is not None:                                                              # lower edges, then ell_y1 >= 0
        (_, lo3), (_, g3) = polygon(p3, p4)
        (_, lo5), (_, g5) = polygon(p5, p6)
        E = np.zeros((4, 6))
        E[0, 2:4], E[1, 4:6], E[2, 2:4], E[3, 4:6] = g3, g5, -l1.grad(p3, p4), -l1.grad(p5, p6)
        c, J = np.r_[c, lo3, lo5, -l1(p3, p4), -l1(p5, p6)], np.r_[J, E]
    if r3 is not None:
        cr, Jr = r3.rows(y1s, p1, p2, L['yhat1'])
        c, J = np.r_[c, cr], np.r_[J, Jr]
    return c, J


_a, _b = np.meshgrid(np.linspace(LB[0], UB[0], 60), np.linspace(LB[1], UB[1], 40))
GRID = [g for g in np.c_[_a.ravel(), _b.ravel()] if max(polygon(*g)[0]) <= 0]      # scaled P(i) inside the gait domain


def feasible_start(y1, desired, preP, para_file=PARA_FILE, stall=None, b1=None):
    """Restart point for a 'proposed' solve that found no feasible answer from Liu's guess: the GRID gait (unscaled) that
    passes the current step's constraints (rows 0-1 and 4-8, and the stall row) with model speed nearest desired[0];
    None if no GRID gait passes."""
    L, y1s, preps = load_para(para_file), scale_y1(y1), scale_P(preP)
    st = None if stall is None else stall.at(y1s, preps)
    rows = [0, 1, 4, 5, 6, 7, 8] + [15] * (st is not None)
    ok = [g for g in GRID if np.all(constraints_proposed(np.r_[g, 0.6, 0.3, 0.6, 0.3], y1s, preps[1], L, st, b1)[0][rows] <= 0)]
    return None if not ok else unscale_P(min(ok, key=lambda g: abs(L['speed'](*g) - desired[0])))


def constraints_naive(p, y1s, L):
    """online_opt_naive.m nlconstr_pd: the polygon for all three gaits + the exclusion region; 7 x 6 Jacobian."""
    c, J = np.zeros(7), np.zeros((7, 6))
    for j in range(3):
        c[2 * j:2 * j + 2], J[2 * j:2 * j + 2, 2 * j:2 * j + 2] = polygon(p[2 * j], p[2 * j + 1])
    c[6], J[6, 0:2] = -1 + L['exclude'](y1s, p[0], p[1]), L['exclude'].grad(y1s, p[0], p[1])
    return c, J


SOLVERS = ('trust-constr', 'SLSQP', 'fmincon')
_eng, _eng_para = None, None


def matlab_engine(para_file=PARA_FILE):
    """One MATLAB engine per process, with Liu's Step6.MPC (his optimizers) and Step3 (my_bnd.mat) on the path. Liu's
    optimizers load online_para.mat by name, so another para_file's folder is put first on the path."""
    global _eng, _eng_para
    if _eng is None:
        import matlab.engine
        for attempt in range(10):           # online licensing turns away some of many sessions starting at once: retry, spread out
            try:
                _eng = matlab.engine.start_matlab(os.environ.get('MATLAB_ENGINE_OPTS', '-nodesktop')); break   # server: online licensing
            except matlab.engine.EngineError:
                if attempt == 9: raise
                time.sleep(5 + os.getpid() % 30)
        _eng.addpath(os.path.join(REPO, 'Step6.MPC'), os.path.join(REPO, 'Step3.Dynamics_Bounds'), nargout=0)
        _eng.addpath(os.path.join(ROOT, 'matlab', 'liu_matlab'), '-end', nargout=0)         # online_opt_stall.m
        _eng.warning('off', 'all', nargout=0)                     # msspoly objects in online_para.mat load as plain data
    if para_file != _eng_para:
        if _eng_para not in (None, PARA_FILE): _eng.rmpath(os.path.dirname(_eng_para), nargout=0)
        if para_file != PARA_FILE: _eng.addpath(os.path.dirname(para_file), '-begin', nargout=0)
        _eng_para = para_file
    return _eng


def solve_fmincon(method, y1, desired, guess, preP, para_file=PARA_FILE, stall=None, b1=None, l1=None, r3=None):
    """Liu's own optimizer call, exactly as his run_Example_*.m scripts make it (online_opt_stall.m with a stall check,
    the exact check, b1 = load_b1(para_file), the plan domain, l1 = load_ell_y1(para_file), or the reach rows,
    r3 = Reach3(para_file, mode)); status parsed from fmincon's message."""
    import matlab
    eng, msg = matlab_engine(para_file), io.StringIO()
    d = matlab.double([[float(x)] for x in desired])               # ref(k:k+2), a column
    if method == 'proposed' and (stall is not None or b1 is not None or l1 is not None or r3 is not None):
        P, _ = eng.online_opt_stall(float(y1), d, 100.0, matlab.double([list(map(float, preP))]),
                                    matlab.double([list(map(float, guess))]), stall.path if stall else '', stall.tau if stall else 0.0,
                                    os.path.join(os.path.dirname(para_file), 'B1_low.mat') if b1 else '',
                                    os.path.join(os.path.dirname(para_file), 'ell_y1_online.mat') if l1 else '',
                                    r3.path if r3 else '', r3.mode if r3 else '',
                                    nargout=2, stdout=msg, stderr=msg)
    elif method == 'proposed':
        P, _ = eng.online_opt_speedtracker(float(y1), d, 100.0, matlab.double([list(map(float, preP))]),
                                           matlab.double([list(map(float, guess))]), nargout=2, stdout=msg, stderr=msg)
    else:
        P = eng.online_opt_naive(float(y1), d, 100.0, matlab.double([[float(g)] for g in guess]), nargout=1, stdout=msg, stderr=msg)
    P = np.asarray(P, float).ravel()
    if P.size == 0:
        return None, 'infeasible'
    return P, 'stopped' if 'stopped prematurely' in msg.getvalue() else 'ok'


def solve(method, y1, desired, guess, preP=None, solver='trust-constr', para_file=PARA_FILE, maxiter=10000, stall=None, b1=None,
          l1=None, strict=False, r3=None):
    """One MPC decision. y1 = theta-dot at this mid-stance; desired = 3 desired speeds (ref(k:k+2));
    guess = Liu's fmincon starting guess for P(i), unscaled; preP = gait applied at the previous decision (proposed only);
    stall = a Stall to add the stall check; b1 = load_b1(para_file) for the exact check; l1 = load_ell_y1(para_file) for
    the plan over the gait domain; r3 = Reach3(para_file, mode) for the exact 3-step reach rows, with b1 (all four
    proposed only); strict = fmincon's early stop that breaks a constraint
    (max_c > FEAS_TOL) counts as no answer ('infeasible'), not applied as in Liu's loop.
    Returns dict: P (6, unscaled [P(i), P(i+1), P(i+2)]) or None; status: 'ok', 'stopped' (solver stopped early but
    feasible: applied, as fmincon's exitflag 0), 'infeasible' (no answer, as exitflag -2) or 'y1<0'; cost; max_c (largest
    constraint value); nit (solver iterations)."""
    L = load_para(para_file)
    if y1 < 0:                                         # both of Liu's optimizers refuse a negative y1
        return dict(P=None, status='y1<0', cost=np.nan, max_c=np.nan, nit=0)
    y1s = scale_y1(y1)
    st = None if stall is None else stall.at(y1s, scale_P(preP))
    if solver == 'fmincon':
        P, status = solve_fmincon(method, y1, desired, guess, preP, para_file, stall, b1, l1, r3)
        if P is None: return dict(P=None, status=status, cost=np.nan, max_c=np.nan, nit=np.nan)
        p = scale_P(P.reshape(3, 2)).ravel()
        c = constraints_proposed(p, y1s, scale_P(preP)[1], L, st, b1, l1, r3)[0] if method == 'proposed' else constraints_naive(p, y1s, L)[0]
        max_c = float(np.max(c))
        if strict and status == 'stopped' and max_c > FEAS_TOL:     # --strict: no answer, so the fallback (or a stop) follows
            return dict(P=None, status='infeasible', cost=np.nan, max_c=max_c, nit=np.nan)
        return dict(P=P, status=status, cost=cost(p, desired, L)[0], max_c=max_c, nit=np.nan)
    if method == 'proposed':
        x0 = np.r_[scale_P(guess), 0.6, 0.3, 0.6, 0.3]
        prep2s = scale_P(preP)[1]
        con = lambda p: constraints_proposed(p, y1s, prep2s, L, st, b1, l1, r3)
    elif method == 'naive':
        x0 = np.r_[scale_P(guess), 0, 0, 0, 0]
        con = lambda p: constraints_naive(p, y1s, L)
    else:
        raise ValueError(method)
    x0 = np.clip(x0, LB, UB)
    fun = lambda p: cost(p, desired, L)
    if solver == 'trust-constr':                     # interior point, like fmincon's default algorithm
        nl = NonlinearConstraint(lambda p: con(p)[0], -np.inf, 0, jac=lambda p: con(p)[1])
        with warnings.catch_warnings():              # quasi-Newton update notices on flat steps
            warnings.simplefilter('ignore', UserWarning)
            r = minimize(fun, x0, jac=True, method='trust-constr', bounds=Bounds(LB, UB), constraints=[nl],
                         options=dict(maxiter=maxiter, gtol=1e-6, xtol=1e-10))
    elif solver == 'SLSQP':
        nl = dict(type='ineq', fun=lambda p: -con(p)[0], jac=lambda p: -con(p)[1])
        r = minimize(fun, x0, jac=True, method='SLSQP', bounds=list(zip(LB, UB)), constraints=[nl],
                     options=dict(maxiter=maxiter, ftol=1e-10))
    else:
        raise ValueError(solver)
    max_c = float(np.max(con(r.x)[0]))
    ok = max_c <= FEAS_TOL
    P = unscale_P(r.x.reshape(3, 2)).ravel() if ok else None
    return dict(P=P, status=('ok' if r.success else 'stopped') if ok else 'infeasible', cost=float(r.fun), max_c=max_c,
                nit=int(r.nit))
