"""Plan step R3: the stall check. A polynomial stall score g on (y1, P(i), P(i) - P(i-1)), fitted on the fit split, with a
threshold tau per alpha calibrated on the cal split by split conformal, so that P(stall and g <= tau) <= alpha per step.
  stall = a backward failure (stall after mid-stance, back through pi, timeout); scuffs are left out: swing-foot re-touches,
  and a toe still below the ground when the scuff window ends (seg2_scuff_stuck)
   g = least-squares fit to the 0/1 stall label on all monomials up to DEGREE of x = (y1, p1, p2, dp1, dp2), in Liu's scaled
     coordinates (mpc/polys.py), dp = (P(i) - P(i-1)) / 2 so that it stays in [-1, 1]; high g = stall-prone
Writes results/stall_g_<tag>.mat: M (1 x K) and p (K x 5) in Liu's online_para form, g(x) = M * prod(x.^p, 2), with the
variable order, alphas and tau; prints acceptance, the stall rate among accepted steps and the miss rate on the test split.
Usage:  uv run python experiments/stall_check.py [--tag w2] [--alphas 0.01 0.02 0.05]"""
import argparse, itertools, os, sys
import numpy as np, pandas as pd, scipy.io as sio
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mpc.polys import scale_y1, scale_P

DEGREE=4          
   
VARS = ('y1', 'p1', 'p2', 'dp1', 'dp2')


def exponents(n, d):
    """Exponent rows of all monomials of n variables up to total degree d, the constant first."""
    return np.array([e for k in range(d + 1) for e in itertools.product(range(k + 1), repeat=n) if sum(e) == k])


def features(D):
    Ps, Pms = scale_P(D[['p1', 'p2']].values), scale_P(D[['p1m', 'p2m']].values)
    return np.c_[scale_y1(D.y1.values), Ps, (Ps - Pms) / 2]





def threshold(g, stall, alpha):
    """Largest tau with (#{stall and g <= tau} + 1) / (n + 1) <= alpha on the calibration steps (split conformal)."""
    s, k = np.sort(g[stall]), int(np.floor(alpha * (len(g) + 1))) - 1
    return -np.inf if k < 0 else (np.inf if k >= len(s) else s[k] - 1e-9)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='w2')
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.01, 0.02, 0.05])
    a = ap.parse_args()
    D = pd.read_csv(os.path.join(ROOT, 'results', 'steps_%s.csv' % a.tag))
    D = D[~D.why.isin(['seg2_swing_retouch', 'seg2_scuff_stuck'])]
    stall = D.why.fillna('').str.contains('stall|back_through_pi|timeout').values
    E = exponents(len(VARS), DEGREE)
    F = np.prod(features(D)[:, None, :] ** E[None, :, :], axis=2)
    fit, cal, test = [(D.split == s).values for s in ('fit', 'cal', 'test')]
    M = np.linalg.lstsq(F[fit],stall[fit].astype(float),rcond=None)[0]
    g = F @ M
    tau = [threshold(g[cal], stall[cal], al) for al in a.alphas]
    print('%d monomials of degree <= %d in %s; base stall rate on test %.1f%%' % (len(E), DEGREE, ', '.join(VARS), 100 * stall[test].mean()))
    for al, t in zip(a.alphas, tau):
        acc = test & (g <= t)
        print('alpha %.3f: tau %+.3f | test: accepted %5.1f%%, stall among accepted %4.1f%%, miss (stall and accepted) %.2f%%'
              % (al, t, 100 * acc.sum() / test.sum(), 100 * stall[acc].mean(), 100 * (acc & stall).sum() / test.sum()))
    sio.savemat(os.path.join(ROOT, 'results', 'stall_g_%s.mat' % a.tag),
                {'M': M[None, :], 'p': E.astype(float), 'vars': np.array(VARS, dtype=object), 'alphas': np.array(a.alphas), 'tau': np.array(tau), 'degree': DEGREE})