"""Closed-loop trials of Liu's MPC on the Python plant W2, following the loop of Liu's Step6.MPC/run_Example_*.m.

Protocols (each a fixed trial list; every method runs the same trials):
  fig3       Liu's two released examples: his initial state on P = (1.5150, 0.4365); desired speed 1.65 m/s, then 0.3 m/s
             after 4 decisions (run_Example_naive.m) or 5 (run_Example_proposed.m); fmincon guesses (1.5, 0.4) / (0.3, 0.1).
  jump300    our single-jump test, as ece563-rabbit/liu_matlab/run_trials.m (reference/matlab/jump300/specs_jump300.csv).
  random300  Liu's 300-trial experiment as the MATLAB baseline runs it (TA_GaitDesign-master/experiments/EXPERIMENT_SPEC.md):
             v1 for decisions 1-4, v2 after, both U[0.2, 2]; start gait and start state by its sections 3.1-3.2;
             fmincon guess on the line through Liu's two guesses.
Each decision: y1 at the mid-stance -> Liu's optimizer (mpc/liu_mpc.py) -> P(i) applied for one W2 step. The trial stops
when the solver finds no feasible solution (err -2), P(i) is outside the gait library (-1), or err is not 0 or 2; -10 = warm-up failed.
--para TAG uses the reach set results/liu_<TAG>_dom/online_para.mat instead of Liu's released one; --stall ALPHA adds the
stall check of experiments/stall_check.py (proposed only). max_c = largest constraint value of the applied answer.
--retry: when a solve finds no feasible answer from Liu's guess, solve once more from mpc/liu_mpc.py feasible_start
(proposed only); retried = 1 on those decisions. --fallback: when a solve finds no feasible answer, apply the next step of
the last certified plan (P(i+1), then P(i+2)); fallback = 1 or 2 on those decisions; stop when both are used (proposed only).
--strict: an fmincon answer that stopped early and breaks a constraint counts as no answer (Liu's loop applies it), so
--fallback (or a stop) follows; such rows have opt_status 'infeasible' with max_c filled in.
--exact: Liu's ell replaced by the exact first-step check (mpc/liu_mpc.py;
proposed with a --para set that has B1_low.mat). --plan-domain: the plan gaits P(i+1), P(i+2) range over the gait domain,
as Liu's (OL), instead of his code's disc P', with ell_y1 >= 0 on each (proposed with a --para set that has
ell_y1_online.mat, matlab/liu_matlab/gen_ell_y1.m).
--reach3 full|lower (with --exact; Dec 17): adds the exact 3-step reach rows of mpc/liu_mpc.py Reach3 (step 1 on P(i) at the
measured y1, steps 2-3 on the worst gait in Liu's disc K, no SOS); full: y1 in [0, 3.63] rad/s on all 3 steps, lower:
y1 >= 0 only; both: B1's edges swapped where they cross (a --para set with B1_upp.mat and reach3_K.mat, experiments/reach_table.py).
--reach3 ystar (Dec 18): the same check as full, reduced offline to the next step's y1 in [0, y*] (Reach3.ystar): smooth rows.
--scuff SEC: W2's scuff test (sim/plant.py scuff_window): a swing-toe re-touch within SEC of touchdown is let through;
scuff_depth on each decision.
--push FMAX: pushes as in sim/pushes.py on the decision steps (none in warm-up), F ~ U[-FMAX, FMAX] (--push-mode id) or
+-FMAX with a random sign (fixed), from an RNG of the trial's own seeded (--push-seed, trial), so every method gets the
same pushes step by step; push_t (s) and push_F (N) on each decision. --stall-tag TAG: the stall check's model
results/stall_g_<TAG>.mat (default w2).
Methods rl:NAME (the DR RL policy results/rl/rl_NAME.npz, mpc/rl_policy.py, its mean action) and vf:TAG:TAU (the reach-avoid
filter results/vf/vf_TAG.npz at threshold TAU, mpc/value_filter.py; TAU = aPCT: the tau that experiments/vf_train.py
--fit-only calibrated at alpha = PCT%) pick from the candidate gait grid with no solver
(--solver unused); when Liu's domain check allows no candidate at y1 they hold the previous gait (opt_status 'held').
Alphas below 1% or not whole percents name the stall tag with p for the point (0.005 -> g0p5).
Usage:  uv run python experiments/trials.py PROTOCOL METHOD [--solver trust-constr] [--para TAG] [--stall ALPHA] [--stall-tag TAG] [--exact [--reach3 full|lower|ystar]] [--retry | --fallback] [--plan-domain] [--scuff SEC] [--push FMAX [--push-mode id|fixed] [--push-seed S]] [--trials A:B] [--procs N]
Writes results/<protocol>_<method>[_<TAG>][_gXX][_exact][_reach3 | _reach3low | _reach3ys][_retry][_fallback][_plandom][_scuffMS][_pushF | _pushFfixed][_psS]_<solver>.csv,
one row per decision; for rl and vf, METHOD with ':' as '-' and no solver part."""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'sim'))
from plant import W2
import pushes
from rabbit_core import REPO
from mpc.liu_mpc import solve, feasible_start, polygon, LB, UB, Stall, Reach3
from mpc.polys import load_para, load_b1, load_ell_y1, scale_P, PARA_FILE

NSTEP = 15                                               # decisions per trial (Liu's examples)
LIU_Q0 = [0, 0.693374218246076, 0.323279209010822, 2.36287849262207, 1.03743346468823, 2.79486680505606, 1.07713719714608]
LIU_DQ0 = [1.43439702458653, 0.114754525860054, -0.0994226913800137, 2.66689445269301, -1.03494098801163, -4.03811062635543, 3.03124194921512]
LIU_P0 = (1.5150, 0.4365)
G_HIGH, G_LOW = np.array([1.5, 0.4]), np.array([0.3, 0.1])     # Liu's fmincon guesses at 1.65 m/s and 0.3 m/s


def interp_guess(v):
    """random300 guess for desired speed v: the line through Liu's two guesses (extrapolated outside them)."""
    return G_LOW + (v - 0.3) / (1.65 - 0.3) * (G_HIGH - G_LOW)


def library_speeds():
    """Library gaits inside Liu's MPC domain (polygon + box) and the paper's P, with their MPC model speed."""
    P_map = sio.loadmat(os.path.join(REPO, 'Step1.Gait_Library', 'GeneratedData', 'Bez_fit_res_all.mat'))['P_map']
    P = np.unique(P_map[:, :2], axis=0)                  # the copy MATLAB loads first on the path
    ps = scale_P(P)
    up, lo = polygon(ps[:, 0], ps[:, 1])[0]
    inside = ((up <= 0) & (lo <= 0) & np.all((ps >= LB[:2]) & (ps <= UB[:2]), axis=1)
              & (P[:, 0] >= 0.25) & (P[:, 0] <= 2) & (P[:, 1] >= 0.15) & (P[:, 1] <= 0.7))
    speed = load_para()['speed']
    return P[inside], np.array([speed(*x) for x in ps[inside]])


def specs(protocol, method):
    """The trial list: dicts with trial, start ('liu' | 'gait' | 'record'), P0, ref (desired speeds), guess per decision."""
    if protocol == 'fig3':
        kj = 4 if method == 'naive' else 5
        return [dict(trial=0, kj=kj, start='liu', P0=LIU_P0, ref=[1.65] * kj + [0.3] * (NSTEP + 3 - kj),
                     guess=[G_HIGH if k <= kj else G_LOW for k in range(1, NSTEP + 1)])]
    if protocol == 'jump300':
        S = pd.read_csv(os.path.join(ROOT, 'reference', 'matlab', 'jump300', 'specs_jump300.csv'))
        return [dict(trial=int(s.trial), kj=int(s.kj), start='liu' if s.liu_example else 'gait', P0=(s.p1_0, s.p2_0),
                     ref=[1.65] * int(s.kj) + [0.3] * (NSTEP + 3 - int(s.kj)),
                     guess=[G_HIGH if k <= s.kj else G_LOW for k in range(1, NSTEP + 1)]) for s in S.itertuples()]
    if protocol == 'random300':
        u = np.random.RandomState(563).random_sample(600).reshape(2, 300).T       # = MATLAB rng(563,'twister'); rand(300,2)
        v = 0.2 + 1.8 * u
        P, s = library_speeds()
        out = []
        for t, (v1, v2) in enumerate(v, 1):
            d = np.abs(P[:, 0] - v1); c = np.flatnonzero(d <= d.min() + 1e-9)        # grid p1 nearest v1, then
            P0 = P[c[np.argmin(np.abs(s[c] - v1))]]                                   # the p2 whose model speed is nearest v1
            ref = [v1] * 4 + [v2] * (NSTEP - 2)
            out.append(dict(trial=t, v1=v1, v2=v2, start='record', P0=(float(P0[0]), float(P0[1])), ref=ref,
                            guess=[interp_guess(r) for r in ref[:NSTEP]]))
        return out
    raise ValueError(protocol)


_w, _rec = None, None
def walker():
    global _w
    if _w is None: _w = W2()
    return _w


def records():
    """Liu's recorded mid-stance states (Step3.Dynamics_Bounds/Sim_results.mat): gaits k_minus (n x 2), states y_minus (n x 14)."""
    global _rec
    if _rec is None:
        R = sio.loadmat(os.path.join(REPO, 'Step3.Dynamics_Bounds', 'Sim_results.mat'), squeeze_me=True, struct_as_record=False)['result']
        _rec = np.array([r.k_minus for r in R], float), np.array([r.y_minus for r in R], float)
    return _rec


def warm_up(w, P0, n=2):
    """n steps on P0; True if none fails (err 0 or 2, as the MATLAB runners)."""
    for _ in range(n):
        o = w.step(P0)
        if o.get('fell') or o['err'] not in (0, 2): return False
    return True


def start(w, spec):
    """Put W2 at the trial's start. Returns the Sim_results record used (1-based, random300), 0 otherwise, None if warm-up failed."""
    P0 = spec['P0']
    if spec['start'] == 'liu':
        w.reset_from_liu(LIU_Q0, LIU_DQ0); return 0
    if spec['start'] == 'gait':                          # Liu's no-argument start for P0 (Bezier at s = 0.5) + 2 warm-up steps
        w.reset_gait(P0); return 0 if warm_up(w, P0) else None
    K, Y = records()                                     # nearest recorded gait first (scaled), up to the 5th
    order = np.argsort(np.sum((scale_P(K) - scale_P(P0)) ** 2, axis=1), kind='stable')
    for r in order[:5]:
        w.reset_from_liu(Y[r, :7], Y[r, 7:])
        if warm_up(w, P0): return int(r) + 1
    return None


def policy(method):
    """rl:NAME or vf:TAG:TAU -> f(y1, d, preP, k) giving solve()'s dict, its P with no plan (NaN); None for naive/proposed."""
    if method.startswith('rl:'):
        from mpc import rl_policy as RP
        prm = RP.load(os.path.join(ROOT, 'results', 'rl', 'rl_%s.npz' % method[3:]))
        pick = lambda y1, d, preP, k: RP.act(RP.actor_np(prm, RP.obs_vec(y1, preP, d, k - 1)), y1, C, Cs, L)
    elif method.startswith('vf:'):
        from mpc import value_filter as VF
        tag, tau = method[3:].rsplit(':', 1)
        prm = VF.load(os.path.join(ROOT, 'results', 'vf', 'vf_%s.npz' % tag))
        if tau.startswith('a'): tau = prm['tau'][np.flatnonzero(np.isclose(prm['alphas'], float(tau[1:]) / 100))[0]]
        pick = lambda y1, d, preP, k: VF.decide(prm, float(tau), y1, preP, d[0], C, Cs, L)[0]
    else:
        return None
    from mpc.rl_policy import candidates
    C, Cs = candidates(walker().lib); L = load_para()
    def f(y1, d, preP, k):
        P = pick(y1, d, preP, k)
        return dict(P=np.r_[P if P else preP, [np.nan] * 4], status='ok' if P else 'held', cost=np.nan, max_c=np.nan)
    return f


def run_trial(job):
    method, solver, spec, para, alpha, retry, exact, fallback, scuff, push, stall_tag, plan_domain, strict, reach3 = job
    stall = None if alpha is None else Stall(alpha, os.path.join(ROOT, 'results', 'stall_g_%s.mat' % stall_tag))
    b1, pol = load_b1(para) if exact else None, policy(method)
    l1 = load_ell_y1(para) if plan_domain else None
    r3 = Reach3(para, reach3) if reach3 else None
    fmax, mode, pseed = push
    prng = np.random.default_rng([pseed, spec['trial']])
    w = walker(); w.scuff_window = 0.0                  # warm-up on Liu's event logic, so the starts match the runs without --scuff
    base = dict(method=method, trial=spec['trial'], **{k: spec[k] for k in ('kj', 'v1', 'v2') if k in spec})
    rec = start(w, spec)
    if rec is None: return [dict(base, k=0, err=-10)]
    w.scuff_window = scuff
    P, rows, plan = tuple(spec['P0']), [], []
    for k in range(1, NSTEP + 1):
        preP = P
        _, dqL = w.liu_state(); y1 = dqL[2] + dqL[3] + dqL[4] / 2
        d = spec['ref'][k - 1:k + 2]
        t0 = time.time()
        o = pol(y1, d, preP, k) if pol else solve(method, y1, d, spec['guess'][k - 1], preP, solver=solver, para_file=para, stall=stall,
                                                  b1=b1, l1=l1, strict=strict, r3=r3)
        g0 = feasible_start(y1, d, preP, para, stall, b1) if retry and o['status'] == 'infeasible' else None
        if g0 is not None: o = solve(method, y1, d, g0, preP, solver=solver, para_file=para, stall=stall, b1=b1, l1=l1, strict=strict, r3=r3)
        t_opt = time.time() - t0
        row = dict(base, start_record=rec, k=k, v_des=d[0], y1=y1, p1m=preP[0], p2m=preP[1], opt_status=o['status'],
                   cost=o['cost'], max_c=o['max_c'], retried=int(g0 is not None), fallback=0, t_opt=t_opt)
        if o['P'] is not None:
            row.update(zip(('p1', 'p2', 'p1n', 'p2n', 'p1nn', 'p2nn'), o['P']))
            P = (float(o['P'][0]), float(o['P'][1])); plan = [(float(o['P'][2]), float(o['P'][3])), (float(o['P'][4]), float(o['P'][5]))]
        elif fallback and plan:
            row.update(fallback=3 - len(plan)); P = plan.pop(0); row.update(p1=P[0], p2=P[1])
        else:
            rows.append(dict(row, err=-2)); break
        if not w.lib.valid(*P):
            rows.append(dict(row, err=-1)); break
        x0 = w.d.qpos[0]; w.push = pushes.draw(prng, P, fmax, mode)
        t0 = time.time(); s = w.step(P); t_sim = time.time() - t0
        pu, w.push = w.push, None
        fell = bool(s.get('fell'))
        rows.append(dict(row, err=s['err'], why=s.get('why', ''), y1n=s['y1'], y2=s['y2'], y3=s['y3'], y4=s['y4'],
                         speed=np.nan if fell else (w.d.qpos[0] - x0) / s['t'],        # Liu's speed_hist: hip x over the step
                         dt_last=w.tseg if fell else np.nan, t_sim=t_sim, scuff_depth=s['scuff_depth'],
                         push_t=pu[0] if pu else np.nan, push_F=pu[2] if pu else 0.0))
        if fell or s['err'] not in (0, 2): break
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol', choices=['fig3', 'jump300', 'random300'])
    ap.add_argument('method', help='naive | proposed | rl:NAME | vf:TAG:TAU')
    ap.add_argument('--solver', default='trust-constr')
    ap.add_argument('--para', default=None, help='reach set results/liu_<TAG>_dom/online_para.mat (default: Liu released)')
    ap.add_argument('--stall', type=float, default=None, help='alpha of the stall check (proposed only)')
    ap.add_argument('--stall-tag', default='w2', help='stall model results/stall_g_<TAG>.mat')
    ap.add_argument('--exact', action='store_true', help="exact first-step check in place of Liu's ell (proposed only)")
    ap.add_argument('--reach3', choices=['full', 'lower', 'ystar'], default=None, help='exact 3-step reach rows, with --exact (proposed only)')
    ap.add_argument('--retry', action='store_true', help='restart failed solves from a feasible grid gait (proposed only)')
    ap.add_argument('--fallback', action='store_true', help='no feasible answer: run the last certified plan, then stop (proposed only)')
    ap.add_argument('--plan-domain', action='store_true', help="plan gaits over the gait domain with ell_y1 rows, not Liu's disc P' (proposed only)")
    ap.add_argument('--strict', action='store_true', help='fmincon: an early stop that breaks a constraint counts as no answer')
    ap.add_argument('--scuff', type=float, default=0.0, help='let a swing-toe re-touch within SEC of touchdown through (0 = off)')
    ap.add_argument('--push', type=float, default=0.0, help='push size FMAX (N) on a share of the decision steps (0 = off)')
    ap.add_argument('--push-mode', choices=['id', 'fixed'], default='id', help='F ~ U[-FMAX, FMAX] (id) or +-FMAX (fixed)')
    ap.add_argument('--push-seed', type=int, default=7, help="seed of the pushes' RNG (with the trial number)")
    ap.add_argument('--trials', default=':', help='slice of the trial list, e.g. 0:20')
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if not (a.method in ('naive', 'proposed') or (a.method.startswith('rl:') and len(a.method) > 3)
            or (a.method.startswith('vf:') and a.method.count(':') == 2)): ap.error('method: naive, proposed, rl:NAME or vf:TAG:TAU')
    if (a.stall is not None or a.retry or a.exact or a.fallback or a.plan_domain) and a.method != 'proposed':
        ap.error('--stall, --exact, --retry, --fallback and --plan-domain need the proposed method')
    if a.retry and a.fallback: ap.error('--retry or --fallback, not both')
    if a.reach3 and not a.exact: ap.error('--reach3 needs --exact')
    para = PARA_FILE if a.para is None else os.path.join(ROOT, 'results', 'liu_%s_dom' % a.para, 'online_para.mat')
    pol = ':' in a.method
    pct = lambda x: '%02d' % round(100 * x) if abs(100 * x - round(100 * x)) < 1e-9 else ('%g' % (100 * x)).replace('.', 'p')
    name = '_'.join([a.protocol, a.method.replace(':', '-')] + ([a.para] if a.para else []) + (['g' + pct(a.stall)] if a.stall else [])
                    + ([a.stall_tag] if a.stall and a.stall_tag != 'w2' else []) + ['exact'] * a.exact + ({'full': ['reach3'], 'lower': ['reach3low'], 'ystar': ['reach3ys']}[a.reach3] if a.reach3 else []) + ['retry'] * a.retry + ['fallback'] * a.fallback
                    + ['plandom'] * a.plan_domain + ['strict'] * a.strict + (['scuff%d' % round(1000 * a.scuff)] if a.scuff else []) + (['push%g%s' % (a.push, 'fixed' * (a.push_mode == 'fixed'))] if a.push else [])
                    + (['ps%d' % a.push_seed] if a.push and a.push_seed != 7 else []) + ([] if pol else [a.solver]))
    S = specs(a.protocol, a.method)
    lo, hi = [int(x) if x else None for x in a.trials.split(':')]
    jobs = [(a.method, a.solver, s, para, a.stall, a.retry, a.exact, a.fallback, a.scuff, (a.push, a.push_mode, a.push_seed), a.stall_tag,
             a.plan_domain, a.strict, a.reach3) for s in S[lo:hi]]
    t0 = time.time()
    with Pool(min(a.procs, len(jobs))) as pool: out = pool.map(run_trial, jobs, chunksize=1)
    D = pd.DataFrame([r for rows in out for r in rows]).sort_values(['trial', 'k'])
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    path = os.path.join(ROOT, 'results', name + '.csv')
    D.to_csv(path, index=False)
    last = D.groupby('trial').tail(1)
    fell = last.err.between(3, 8)
    print('%s: %d trials in %.0f s | completed %d | fell %d | step too long %d | no feasible solution %d | warm-up failed %d'
          % (name, len(last), time.time() - t0, ((last.k == NSTEP) & last.err.isin([0, 2])).sum(),
             fell.sum(), (last.err == 1).sum(), (last.err == -2).sum(), (last.err == -10).sum()))
    print('wrote', path)
