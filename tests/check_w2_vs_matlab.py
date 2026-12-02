"""Check the Python plant W2 (sim/plant.py) against Liu's released MATLAB simulator, using the MATLAB results
saved in reference/matlab/ (made by ece563-rabbit/liu_matlab: replay_liu_data.m and run_trials.m).

  replay   900 of Liu's recorded mid-stance states (Step3.Dynamics_Bounds/Sim_results.mat): one step each with the
           recorded gait; compare fall/no-fall, error code and y1..y4 with MATLAB on the same inputs.
  jump300  the 300 single-jump trials: the gaits MATLAB's fmincon chose (naive and Liu's method) are replayed in
           order from the same start (no MPC in Python); compare falls and per-step y1, y2.

Usage:  uv run python tests/check_w2_vs_matlab.py [replay|jump300|all] [--procs N]
Writes results/check_w2_<test>.csv and prints a summary."""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim'))
from plant import W2
from rabbit_core import REPO

REF = os.path.join(ROOT, 'reference', 'matlab')
OUT = os.path.join(ROOT, 'results')
# Liu's own initial state (Step6.MPC/run_Example_proposed.m), used by trial 0
Q0 = [0, 0.693374218246076, 0.323279209010822, 2.36287849262207, 1.03743346468823, 2.79486680505606, 1.07713719714608]
DQ0 = [1.43439702458653, 0.114754525860054, -0.0994226913800137, 2.66689445269301, -1.03494098801163, -4.03811062635543, 3.03124194921512]

_w = None
def walker():
    global _w
    if _w is None: _w = W2()
    return _w

def fell(err):
    """Liu's loop stops on any error code other than 0 (ok), 1 or 2 (step length flags); negative = not simulated."""
    return (err >= 3) | (err < 0)


def replay_one(job):
    rec, y_minus, P = job
    w = walker(); w.reset_from_liu(y_minus[:7], y_minus[7:])
    try:
        o = w.step(tuple(P))
    except Exception:
        return dict(rec=rec, err_py=-9)
    return dict(rec=rec, err_py=o['err'], y1n_py=o['y1'], y2_py=o['y2'], y3_py=o['y3'], y4_py=o['y4'])


def trial_one(job):
    method, trial, liu_start, P0, gaits = job
    w = walker()
    if liu_start:
        w.reset_from_liu(Q0, DQ0)
    else:                                   # Liu's no-argument start for gait P0, then 2 warm-up steps (run_trials.m)
        w.reset_gait(tuple(P0))
        for _ in range(2):
            if w.step(tuple(P0)).get('fell'):
                return [dict(method=method, trial=trial, k=0, err_py=-10)]
    rows = []
    for k, P in gaits:
        o = w.step(tuple(P))
        rows.append(dict(method=method, trial=trial, k=k, err_py=o['err'], y1n_py=o['y1'], y2_py=o['y2'],
                         y3_py=o['y3'], y4_py=o['y4']))
        if o.get('fell'): break
    return rows


def diff_line(name, d):
    d = d.abs()
    return '  %-4s |Python - MATLAB|: median %.1e   95%% %.1e   max %.1e' % (name, d.median(), d.quantile(.95), d.max())


def check_replay(procs):
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REF, 'replay', 'part_*.csv')))])
    S = sio.loadmat(os.path.join(REPO, 'Step3.Dynamics_Bounds', 'Sim_results.mat'), squeeze_me=True, struct_as_record=False)['result']
    jobs = []
    for rec, p1, p2 in M[['rec', 'p1', 'p2']].itertuples(index=False):
        y_minus = np.atleast_1d(S[int(rec) - 1].y_minus).astype(float)
        if y_minus.size == 14: jobs.append((int(rec), y_minus, (p1, p2)))
    with Pool(procs) as pool: out = pool.map(replay_one, jobs, chunksize=4)
    D = pd.DataFrame(out).merge(M, on='rec')          # MATLAB columns: err_ours, y1n_ours, ... (released simulator)
    D.to_csv(os.path.join(OUT, 'check_w2_replay.csv'), index=False)
    fm, fp = fell(D.err_ours), fell(D.err_py)
    both = fm & fp
    print('replay: %d recorded steps, one step each' % len(D))
    print('  same fall/no-fall: %d/%d   (MATLAB falls %d, Python falls %d)' % ((fm == fp).sum(), len(D), fm.sum(), fp.sum()))
    print('  same error code on steps both call a fall: %d/%d' % ((D.err_ours[both] == D.err_py[both]).sum(), both.sum()))
    ok = ~fm & ~fp
    for y in ['y1n', 'y2', 'y3', 'y4']:
        print(diff_line(y, D.loc[ok, y + '_py'] - D.loc[ok, y + '_ours']))


def check_jump300(procs):
    spec = pd.read_csv(os.path.join(REF, 'jump300', 'specs_jump300.csv')).set_index('trial')
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REF, 'jump300', 'jump300_*_part*.csv')))])
    M = M[M.err >= 0]                                 # rows MATLAB actually simulated
    jobs = []
    for (method, trial), g in M.groupby(['method', 'trial']):
        g = g.sort_values('k'); s = spec.loc[trial]
        jobs.append((method, trial, int(s.liu_example), (s.p1_0, s.p2_0), list(zip(g.k, zip(g.p1, g.p2)))))
    with Pool(procs) as pool: out = pool.map(trial_one, jobs, chunksize=2)
    D = pd.DataFrame([r for rows in out for r in rows]).merge(M, on=['method', 'trial', 'k'], how='left')
    D.to_csv(os.path.join(OUT, 'check_w2_jump300.csv'), index=False)
    print('jump300: MATLAB\'s chosen gaits replayed in Python (no MPC in Python)')
    for method, g in D.groupby('method'):
        tm = g.groupby('trial').err.apply(lambda e: fell(e.fillna(0)).any())
        tp = g.groupby('trial').err_py.apply(lambda e: fell(e).any())
        print('  %-8s trials %d | MATLAB falls %d | Python falls %d | same outcome %d/%d'
              % (method, len(tm), tm.sum(), tp.sum(), (tm == tp).sum(), len(tm)))
        s = g[~fell(g.err_py) & ~fell(g.err.fillna(0))].dropna(subset=['y1n'])
        print(diff_line('y1n', s.y1n_py - s.y1n)); print(diff_line('y2', s.y2_py - s.y2))
        f = g[fell(g.err.fillna(0))]
        if len(f):
            print('    on the step MATLAB fell: MATLAB err %s, Python err %s, y2 median %.4f (MATLAB) vs %.4f (Python)'
                  % (f.err.astype(int).value_counts().to_dict(), f.err_py.value_counts().to_dict(), f.y2.median(), f.y2_py.median()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('test', nargs='?', default='all', choices=['replay', 'jump300', 'all'])
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [('replay', check_replay), ('jump300', check_jump300)]:
        if a.test in (name, 'all'):
            t0 = time.time(); fn(a.procs); print('  (%s: %.0f s)\n' % (name, time.time() - t0))
