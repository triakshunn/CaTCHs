"""Check the Python MPC functions (mpc/liu_mpc.py: cost, Liu's 15 constraints, naive's 7, and their gradients) against
Liu's own MATLAB functions at the random points in reference/matlab/mpc_values.csv (tests/write_mpc_reference.m).
Usage:  uv run python tests/check_mpc_vs_matlab.py"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mpc.liu_mpc import cost, constraints_proposed, constraints_naive
from mpc.polys import load_para

R = pd.read_csv(os.path.join(ROOT, 'reference', 'matlab', 'mpc_values.csv'))
L = load_para()
col = lambda prefix, n: ['%s%d' % (prefix, k) for k in range(1, n + 1)]
jac = lambda prefix, n: ['%s%d_%d' % (prefix, k, j) for k in range(1, n + 1) for j in range(1, 7)]
err = {name: [] for name in ('cost', 'cost gradient', 'proposed c', 'proposed Jacobian', 'naive c', 'naive Jacobian')}
for r in R.itertuples(index=False):
    r = r._asdict(); p = np.array([r['p%d' % k] for k in range(1, 7)]); d = [r['d1'], r['d2'], r['d3']]
    f, g = cost(p, d, L)
    c, J = constraints_proposed(p, r['y1s'], r['prep2s'], L)
    cn, Jn = constraints_naive(p, r['y1s'], L)
    for name, py, prefix, n in (('cost gradient', g, 'g', 6), ('proposed c', c, 'c', 15), ('naive c', cn, 'cn', 7)):
        m = np.array([r[k] for k in col(prefix, n)]); err[name].append(np.max(np.abs(py - m) / np.maximum(1, np.abs(m))))
    for name, py, prefix, n in (('proposed Jacobian', J, 'dc', 15), ('naive Jacobian', Jn, 'dcn', 7)):
        m = np.array([r[k] for k in jac(prefix, n)]).reshape(n, 6); err[name].append(np.max(np.abs(py - m) / np.maximum(1, np.abs(m))))
    err['cost'].append(abs(f - r['f']) / max(1, abs(r['f'])))
print('%d random points; largest relative difference, Python vs Liu\'s MATLAB:' % len(R))
for name, e in err.items():
    print('  %-18s %.1e' % (name, max(e)))
worst = max(max(e) for e in err.values())
print('PASS' if worst < 1e-9 else 'FAIL', '(tolerance 1e-9)')
