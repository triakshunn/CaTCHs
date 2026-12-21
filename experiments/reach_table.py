"""Dec 17: the offline tables of the exact 3-step reach rows (mpc/liu_mpc.py Reach3, trials.py --reach3).

For one bound set, on a grid of start speeds y in [0, 4.41] rad/s (scaled [Y1_ZERO, 1], the top of Liu's y1 scale):
  L(y) = min over gaits P' in Liu's disc K of yhat1(y, P') + B1_low(y, P')   the slowest next y1
  U(y) = max over K of yhat1(y, P') + B1_upp(y, P')                           the fastest next y1
K = {0.1^2 - (p1 - 0.6)^2 - (p2 - 0.3)^2 >= 0} (scaled), the set of Liu's Step4 FRS (hK) and of his online P' (Pprime).
Hull where B1's band crosses (B1_upp < B1_low): its two edges are swapped, so L takes min(lo, hi) and U max(lo, hi).
The min and max over K are taken on a grid of K, so a margin is subtracted from L and added to U: the largest gradient in
P' of either edge on the grid times the grid's covering radius of K, plus the largest slope in y times half the y
spacing (the tables are interpolated linearly online). Writes reach3_K.mat (y, L, U, scaled; the margins) beside the set's online_para.mat.
Usage:  uv run python experiments/reach_table.py TAG [TAG ...]     (results/liu_<TAG>_dom/ with B1_low.mat, B1_upp.mat)"""
import os, sys
import numpy as np, scipy.io as sio
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mpc.polys import load_para, load_b1, DTH_MID, DTH_SCALE
from mpc.liu_mpc import Y1_ZERO, Y1_MAX

DY, HK = 0.001, 0.004                         # spacing of the y grid and of the K grid, scaled
CK, RK = np.array([0.6, 0.3]), 0.1            # Liu's disc K, scaled


def values(poly, X):
    """A Poly at many points X (n x 3: scaled y1, p1, p2)."""
    return (np.prod(X[:, None, :] ** poly.p[None], axis=2) @ poly.M.T).ravel()


def grads(poly, X):
    """Its stored gradient in (p1, p2) at many points (n x 2)."""
    return np.prod(X[:, None, :] ** poly.dp[None], axis=2) @ poly.dM.T


def k_grid():
    """Grid of K (square grid inside, plus 720 points on the circle) and its covering radius (from 200,000 samples)."""
    g = np.arange(-RK, RK + 1e-12, HK)
    a, b = np.meshgrid(g, g)
    inside = a ** 2 + b ** 2 <= RK ** 2
    th = np.linspace(0, 2 * np.pi, 721)[:-1]
    K = CK + np.r_[np.c_[a[inside], b[inside]], RK * np.c_[np.cos(th), np.sin(th)]]
    rng = np.random.default_rng(0)
    r, t = RK * np.sqrt(rng.random(200000)), 2 * np.pi * rng.random(200000)
    cover = cKDTree(K).query(CK + np.c_[r * np.cos(t), r * np.sin(t)])[0].max()
    return K, cover


if __name__ == '__main__':
    K, cover = k_grid()
    y = np.linspace(Y1_ZERO, 1.0, int(np.ceil((1.0 - Y1_ZERO) / DY)) + 1)
    rad = lambda s: s / 2 * DTH_SCALE + DTH_MID                     # scaled y1 -> rad/s
    print('K grid: %d gaits, covering radius %.4f (scaled); y grid: %d speeds' % (len(K), cover, len(y)))
    for tag in sys.argv[1:]:
        para = os.path.join(ROOT, 'results', 'liu_%s_dom' % tag, 'online_para.mat')
        f1, lo, up = load_para(para)['yhat1'], load_b1(para), load_b1(para, 'upp')
        FL, FU = np.zeros((len(y), len(K))), np.zeros((len(y), len(K)))
        gl, gu = 0.0, 0.0
        for i, s in enumerate(y):
            X = np.c_[np.full(len(K), s), K]
            f = values(f1, X)
            a, b = f + values(lo, X), f + values(up, X)
            FL[i], FU[i] = np.minimum(a, b), np.maximum(a, b)                # hull where crossed
            g = grads(f1, X)
            gl = max(gl, np.linalg.norm(g + grads(lo, X), axis=1).max())
            gu = max(gu, np.linalg.norm(g + grads(up, X), axis=1).max())
        ml = mu = max(gl, gu) * cover + max(np.abs(np.diff(FL, axis=0)).max(), np.abs(np.diff(FU, axis=0)).max()) / 2
        L, U = FL.min(axis=1) - ml, FU.max(axis=1) + mu               # |dF/dy| * DY / 2 = |diff| / 2
        assert np.all(L <= U), tag
        out = os.path.join(os.path.dirname(para), 'reach3_K.mat')
        sio.savemat(out, dict(y=y, L=L, U=U, margin_low=ml, margin_upp=mu, K=K, cover=cover,
                              info='experiments/reach_table.py: L, U = min/max over Liu disc K of yhat1 + B1_low/B1_upp, scaled, '
                                   'with margins; hull where B1 crosses'))
        on = y <= Y1_MAX                                              # starts in [0, 3.63] rad/s
        print('%-22s margin %.4f rad/s | one K step from [0, 3.63]: next y1 in [%.2f, %.2f] rad/s (lowest from %.2f) -> %s'
              % (tag, ml * DTH_SCALE / 2, rad(L[on].min()), rad(U[on].max()), rad(y[on][np.argmin(L[on])]), out))
