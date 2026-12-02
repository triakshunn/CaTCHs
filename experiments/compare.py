"""Compare the Python closed loop (results/<protocol>_<method>_<solver>.csv, from experiments/trials.py) with the MATLAB
runs in reference/matlab/: jump300 from ece563-rabbit/liu_matlab/run_trials.m; random300 from the baseline described in
TA_GaitDesign-master/experiments/EXPERIMENT_SPEC.md (its main run, plus its logging re-run for the fall kinds).
Usage:  uv run python experiments/compare.py PROTOCOL [--solver trust-constr]
Prints the outcome table for both methods and the trial-by-trial agreement; writes results/compare_<protocol>_<solver>.csv."""
import argparse, glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, 'reference', 'matlab')
NSTEP = 15


def load_matlab(protocol):
    """MATLAB per-decision rows (with ie_seq and dt_last where the logging runner recorded them) and start records."""
    if protocol == 'jump300':
        return pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(REF, 'jump300', 'jump300_*_part*.csv'))]), None
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(REF, 'random300', 'random300_part*.csv'))])
    G = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(REF, 'random300', 'random300diag_part*.csv'))])
    D = D.merge(G[['method', 'trial', 'k', 'ie_seq', 'dt_last']], on=['method', 'trial', 'k'], how='left')
    starts = pd.read_csv(os.path.join(REF, 'random300', 'random300_starts.csv'))
    return D, starts


def kind_matlab(r):
    """Fall kind from the failing decision, as EXPERIMENT_SPEC.md section 9."""
    seg = r['ie_seq'].split('-') if isinstance(r.get('ie_seq'), str) else []
    if r['err'] in (3, 5, 7) or any('5' in s for s in seg): return 'forward'
    if r['err'] == 8 and len(seg) == 2 and seg[1] == '1' and r['dt_last'] < 0.02: return 'scuff'
    if r['err'] in (4, 6) or (r['err'] == 8 and (r['y1n'] < 0 or (seg and seg[-1] in ('3', '4')))): return 'backward'
    return 'other'


def kind_python(r):
    """Fall kind from W2's failure label (sim/plant.py, why), mapped to the same four kinds."""
    why = r['why'] if isinstance(r['why'], str) else ''
    if r['err'] in (3, 5) or why == 'seg1_overrun': return 'forward'
    if why == 'seg2_swing_retouch' and r['dt_last'] < 0.02: return 'scuff'
    if r['err'] in (4, 6) or why in ('seg1_stall', 'seg2_back_through_pi') or r['y1n'] < 0: return 'backward'
    return 'other'


def outcomes(D, kind):
    """One row per trial: outcome of its last decision and, for a fall, its kind."""
    last = D.sort_values(['trial', 'k']).groupby(['method', 'trial']).tail(1).copy()
    def outcome(r):
        if r['err'] == -10: return 'warm-up failed'
        if r['err'] == -2: return 'no feasible solution'
        if r['err'] == -1: return 'outside library'
        if 3 <= r['err'] <= 8: return 'fell'
        if r['err'] == 1: return 'step too long'
        return 'completed' if r['k'] == NSTEP else 'stopped'
    last['outcome'] = last.apply(outcome, axis=1)
    last['kind'] = [kind(r) if o == 'fell' else '' for (_, r), o in zip(last.iterrows(), last.outcome)]
    return last.set_index(['method', 'trial'])


def wilson(k, n, z=1.96):
    """95% Wilson interval for k of n, in percent."""
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def table(O, D):
    """Outcome counts, fall kinds and speed error for one simulator and one method."""
    O = O[O.outcome != 'warm-up failed']; n = len(O); f = (O.outcome == 'fell').sum(); real = f - (O.kind == 'scuff').sum()
    ok = D[D.err.isin([0, 2]) & np.isfinite(D.speed)]                       # decisions that completed their step
    lo, hi = wilson(real, n)
    return {'trials': n, 'completed 15 decisions': (O.outcome == 'completed').sum(), 'fell (err 3-8)': f,
            'real falls (no scuffs)': '%d (%.1f%%, CI %.1f-%.1f)' % (real, 100 * real / n, lo, hi),
            'kinds: fwd/back/other/scuff': '/'.join(str((O.kind == k).sum()) for k in ('forward', 'backward', 'other', 'scuff')),
            'no feasible solution (-2)': (O.outcome == 'no feasible solution').sum(), 'outside library (-1)': (O.outcome == 'outside library').sum(),
            'step too long (err 1)': (O.outcome == 'step too long').sum(),
            'mean |speed - desired| (m/s)': round(float(np.mean(np.abs(ok.speed - ok.v_des))), 3), 'decisions': len(D)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol', choices=['jump300', 'random300'])
    ap.add_argument('--solver', default='trust-constr')
    a = ap.parse_args()
    M, starts = load_matlab(a.protocol)
    Py = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, 'results', '%s_*_%s.csv' % (a.protocol, a.solver)))])
    OM, OP = outcomes(M, kind_matlab), outcomes(Py, kind_python)
    cols, lines = {}, []
    for method in ('naive', 'proposed'):
        if method not in OP.index.get_level_values(0): continue
        cols['%s MATLAB' % method] = table(OM.loc[method], M[M.method == method])
        cols['%s Python' % method] = table(OP.loc[method], Py[Py.method == method])
        both = OM.loc[method].merge(OP.loc[method], left_index=True, right_index=True, suffixes=('_m', '_p'))
        both = both[(both.outcome_m != 'warm-up failed') & (both.outcome_p != 'warm-up failed')]
        fm, fp = both.outcome_m == 'fell', both.outcome_p == 'fell'
        lines.append('%s: same outcome on %d/%d trials | fell in both %d, MATLAB only %d, Python only %d | same fall decision on %d of %d'
                     % (method, (both.outcome_m == both.outcome_p).sum(), len(both), (fm & fp).sum(), (fm & ~fp).sum(),
                        (~fm & fp).sum(), (both[fm & fp].k_m == both[fm & fp].k_p).sum(), (fm & fp).sum()))
        k1 = M[(M.method == method) & (M.k == 1)].merge(Py[(Py.method == method) & (Py.k == 1)], on='trial', suffixes=('_m', '_p'))
        lines.append('   decision 1 (same start state to ~1e-3): same gait (to 1e-3) on %d/%d trials'
                     % (((k1.p1_m - k1.p1_p).abs().lt(1e-3) & (k1.p2_m - k1.p2_p).abs().lt(1e-3)).sum(), len(k1)))
    T = pd.DataFrame(cols)
    print(T.to_string()); print('\n'.join(lines))
    if starts is not None:
        rec = Py[Py.k == 1].drop_duplicates('trial').merge(starts, on='trial')
        print('start record: same as MATLAB on %d/%d trials' % ((rec.start_record == rec.record).sum(), len(rec)))
    T.to_csv(os.path.join(ROOT, 'results', 'compare_%s_%s.csv' % (a.protocol, a.solver)))
