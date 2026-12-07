"""Plan step R4: offline acceptance vs safety on the test split, for every reach set (Liu released, and Liu's Steps 4-6 rebuilt
  with the restricted start domain on each bound set) and every stall level (none, and g <= tau at each alpha of stall_check.py).
  A test step is certified when its own (y1, P(i), P(i-1)) passes the stall check and the current step's constraints of Liu's MPC
  (mpc/liu_mpc.py constraints_proposed rows 0-1, 4-8: P(i) in the gait domain, outside exclude, ell >= 0, y2-y4 limits). The
  future gaits' rows (P(i+1), P(i+2) in K, ell_y2/y3/y4) are left out: they bind only for step lengths below the gait box.
  Scuffs are left out, as in the calibration. Prints, per reach set and stall level, the share of test steps certified and,
  among those, the share that failed, stalled, or failed some other way. Saves results/fig_check_offline.png: for a few
  (y1, P(i-1)), the gaits P(i) that the stall check (first alpha) and the reach set PLOT_SET accept, with the data steps nearby.
  Usage:  uv run python experiments/check_offline.py"""

import os, sys
import numpy as np, pandas as pd, scipy.io as sio
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mpc.polys import load_para, scale_y1, scale_P, PARA_FILE
from mpc.liu_mpc import polygon, LB, UB
from stall_check import features

SETS = [('Liu released', PARA_FILE)] + [(t, os.path.join(ROOT, 'results', 'liu_%s_dom' % t, 'online_para.mat'))
                                        for t in ('w2', 'confout_a10', 'confout_a05', 'confout_a01')]
PLOT_SET = 'confout_a05'
PLOT_Y1, PLOT_PM = (0.6, 1.2, 1.7), ((0.6, 0.3), (1.1, 0.45), (1.7, 0.6))          # rows: y1 (rad/s); columns: P(i-1)


def ev(poly, X):
    """A polynomial of online_para.mat at each row of X (Poly.__call__ for many points)."""
    return (np.prod(X[:, None, :] ** poly.p[None], axis=2) @ poly.M.T)[:, 0]


def reach_ok(L, ys, Ps, p2m):
    """Rows 0-1 and 4-8 of constraints_proposed, c <= 0, at the steps' own gaits."""
    X = np.c_[ys, Ps]
    up, lo = polygon(Ps[:, 0], Ps[:, 1])[0]
    return ((up <= 0) & (lo <= 0) & np.all((Ps >= LB[:2]) & (Ps <= UB[:2]), axis=1)
            & (ev(L['exclude'], X) <= 1) & (ev(L['ell'], X) >= 0)
            & (ev(L['yhat2'], X) + ev(L['B2_upp'], np.c_[p2m, ys, Ps[:, 1]]) <= 0)
            & (-ev(L['yhat3'], X) - ev(L['B3_low'], X) - 1.5708 + 1e-4 <= 0)
            & (ev(L['yhat4'], X) + ev(L['B4_upp'], X) - 1.5708 + 1e-4 <= 0))


def plot_slices(D, stall, S, L, out):
    a, b = np.meshgrid(np.linspace(0.2, 2.0, 181), np.linspace(0.1, 0.7, 121))
    Ps = scale_P(np.c_[a.ravel(), b.ravel()])
    up, lo = polygon(Ps[:, 0], Ps[:, 1])[0]
    inpoly = ((up <= 0) & (lo <= 0)).reshape(a.shape)
    fig, ax = plt.subplots(len(PLOT_Y1), len(PLOT_PM), figsize=(12, 10), sharex=True, sharey=True)
    for i, y1 in enumerate(PLOT_Y1):
        for j, pm in enumerate(PLOT_PM):
            G = pd.DataFrame({'y1': y1, 'p1': a.ravel(), 'p2': b.ravel(), 'p1m': pm[0], 'p2m': pm[1]})
            g = (np.prod(features(G)[:, None, :] ** S['p'][None], axis=2) @ S['M']).reshape(a.shape)
            r = reach_ok(L, np.full(len(Ps), scale_y1(y1)), Ps, np.full(len(Ps), scale_P(pm)[1])).reshape(a.shape)
            A = ax[i, j]
            A.contourf(a, b, np.where(inpoly, (g <= S['tau'][0]).astype(float), np.nan), levels=[-0.5, 0.5, 1.5], colors=['#f3d0c8', '#cfe6cf'])
            A.contourf(a, b, np.where(inpoly & ~r, 1.0, np.nan), levels=[0.5, 1.5], colors='none', hatches=['///'])
            A.contour(a, b, inpoly.astype(float), levels=[0.5], colors='k', linewidths=0.8)
            near = ((abs(D.y1 - y1) < 0.2) & (abs(D.p1m - pm[0]) < 0.15) & (abs(D.p2m - pm[1]) < 0.05)).values
            A.scatter(D.p1[near & ~stall], D.p2[near & ~stall], s=6, c='#555555', label='completed')
            A.scatter(D.p1[near & stall], D.p2[near & stall], s=14, c='#d03b3b', marker='x', label='stalled')
            A.plot(*pm, marker='*', ms=12, c='#2a78d6', ls='none', label='P(i-1)')
            A.set_title('y1 %.1f rad/s, P(i-1) = (%.1f, %.2f): %d steps' % (y1, pm[0], pm[1], near.sum()), fontsize=9)
            if i == len(PLOT_Y1) - 1: A.set_xlabel('P(i) speed p1 (m/s)')
            if j == 0: A.set_ylabel('P(i) step length p2 (m)')
    ax[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle('Stall check at alpha %.2f: green accepted, red rejected. Hatched: rejected by reach set %s. Black: gait polygon'
                % (S['alphas'][0], PLOT_SET), fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == '__main__':
    Dall = pd.read_csv(os.path.join(ROOT, 'results', 'steps_w2.csv'))
    Dall = Dall[Dall.why != 'seg2_swing_retouch']
    stall_all = Dall.why.fillna('').str.contains('stall|back_through_pi|timeout').values
    test = (Dall.split == 'test').values
    D, stall = Dall[test], stall_all[test]
    ys, Ps, p2m = scale_y1(D.y1.values), scale_P(D[['p1', 'p2']].values), scale_P(D[['p1m', 'p2m']].values)[:, 1]
    fail = ~D.err.isin([0, 1, 2]).values
    S = sio.loadmat(os.path.join(ROOT, 'results', 'stall_g_w2.mat'), squeeze_me=True)
    g = np.prod(features(D)[:, None, :] ** S['p'][None], axis=2) @ S['M']
    levels = [('none', np.ones(len(D), bool))] + [('a %.2f' % a, g <= t) for a, t in zip(S['alphas'], S['tau'])]
    print('%d test steps: %.1f%% fail, %.1f%% stall' % (len(D), 100 * fail.mean(), 100 * stall.mean()))
    print('%-13s %-7s %9s | among certified: %6s %6s %6s' % ('reach set', 'stall', 'certified', 'fail', 'stall', 'other'))
    for name, f in SETS:
        if not os.path.exists(f):
            print('%-13s missing' % name)
            continue
        r = reach_ok(load_para(f), ys, Ps, p2m)
        for lv, s in levels:
            c = r & s
            print('%-13s %-7s %8.1f%% |                  %5.1f%% %5.1f%% %5.1f%%'
                % (name, lv, 100 * c.mean(), 100 * fail[c].mean(), 100 * stall[c].mean(), 100 * (fail & ~stall)[c].mean()))
    plot_slices(Dall, stall_all, S, load_para(dict(SETS)[PLOT_SET]), os.path.join(ROOT, 'results', 'fig_check_offline.png'))