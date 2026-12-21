"""Liu's MPC polynomials (Step6.MPC/online_para.mat) and scaling constants (Step3.Dynamics_Bounds/my_bnd.mat).

online_para.mat is written by Liu's gen_online_parameter.m and holds every polynomial his online MPC uses. Each entry has
  f   value:    M (1 x K) coefficients, p (K x nvars) exponents  ->  f(x)  = M @ prod(x ** p, axis=1)
  df  gradient: M (nd x K), p (K' x nvars)                       ->  df(x) = one row per differentiated variable
evaluated exactly as online_opt_speedtracker.m / online_opt_naive.m do (prod(temp.^p, 2)). The exponent matrices are stored
sparse and are made dense here. df covers only the variables the optimizer moves (GRAD_VARS).
All arguments are in Liu's scaled coordinates: scale_y1, scale_P below."""
import os
from functools import lru_cache
import numpy as np, scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('TA_REPO', os.path.join(ROOT, 'third_party', 'TA_GaitDesign'))
PARA_FILE = os.path.join(REPO, 'Step6.MPC', 'online_para.mat')

_b = sio.loadmat(os.path.join(REPO, 'Step3.Dynamics_Bounds', 'my_bnd.mat'), squeeze_me=True)
DTH_MID, DTH_SCALE = float(_b['dth_mid']), float(_b['dth_scale'])
P_MID, P_SCALE = np.asarray(_b['p_mid'], float), np.asarray(_b['p_scale'], float)


def scale_y1(y1): return (y1 - DTH_MID) * 2 / DTH_SCALE                       # same operation order as Liu's code
def scale_P(P): return (np.asarray(P, float) - P_MID) * 2 / P_SCALE
def unscale_P(Ps): return np.asarray(Ps, float) / 2 * P_SCALE + P_MID


# variables of each polynomial, in order, and which of them the stored gradient differentiates (gen_online_parameter.m)
VARS = {'speed': ('p1', 'p2'), 'yhat1': ('y1', 'p1', 'p2'), 'yhat2': ('y1', 'p1', 'p2'), 'yhat3': ('y1', 'p1', 'p2'),
        'yhat4': ('y1', 'p1', 'p2'), 'B2_upp': ('p2_prev', 'y1', 'p2'), 'B3_low': ('y1', 'p1', 'p2'),
        'B4_upp': ('y1', 'p1', 'p2'), 'ell': ('y1', 'p1', 'p2'), 'ell_y2': ('p2', 'p2_next'), 'ell_y3': ('p1', 'p2'),
        'ell_y4': ('p1', 'p2'), 'exclude': ('y1', 'p1', 'p2'), 'Pprime': ('p1', 'p2'), 'B1_low': ('y1', 'p1', 'p2'),
        'ell_y1': ('p1', 'p2'), 'B1_upp': ('y1', 'p1', 'p2')}
GRAD_VARS = {'speed': (0, 1), 'B2_upp': (0, 2), 'ell_y2': (0, 1), 'ell_y3': (0, 1), 'ell_y4': (0, 1), 'Pprime': (0, 1),
             'ell_y1': (0, 1)}
for _n in VARS: GRAD_VARS.setdefault(_n, (1, 2))                                # y1 is never a decision variable


def _dense(a):
    return np.atleast_2d(a.toarray() if hasattr(a, 'toarray') else np.asarray(a, float)).astype(float)


class Poly:
    """One polynomial of online_para.mat: value and stored gradient at a scaled point."""
    def __init__(self, name, entry):
        self.name, self.vars = name, VARS[name]
        self.p, self.M = _dense(entry.f.p), _dense(entry.f.M)
        self.dp, self.dM = _dense(entry.df.p), _dense(entry.df.M)

    def __call__(self, *x):
        x = np.asarray(x, float)
        return float((self.M @ np.prod(x ** self.p, axis=1))[0])

    def grad(self, *x):
        """Gradient w.r.t. the variables GRAD_VARS[name] (e.g. p1, p2), as Liu's para.<name>.df."""
        x = np.asarray(x, float)
        return self.dM @ np.prod(x ** self.dp, axis=1)


@lru_cache(maxsize=None)
def load_para(path=PARA_FILE):
    """All polynomials of an online_para.mat as {name: Poly}; Liu's f_yihat(1..4) become yhat1..yhat4."""
    para = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['para']
    out = {}
    for name in para._fieldnames:
        entry = getattr(para, name)
        if name == 'f_yihat':
            for i, e in enumerate(entry, 1): out['yhat%d' % i] = Poly('yhat%d' % i, e)
        else:
            out[name] = Poly(name, entry)
    return out


@lru_cache(maxsize=None)
def load_b1(path=PARA_FILE, edge='low'):
    """Liu's B1_low (edge 'upp': B1_upp) beside an online_para.mat (B1_low.mat / B1_upp.mat, from
    matlab/liu_matlab/export_b1.m), as a Poly."""
    B = sio.loadmat(os.path.join(os.path.dirname(path), 'B1_%s.mat' % edge), squeeze_me=True, struct_as_record=False)['B1']
    return Poly('B1_' + edge, B)


@lru_cache(maxsize=None)
def load_ell_y1(path=PARA_FILE):
    """ell_y1 beside an online_para.mat (ell_y1_online.mat, from matlab/liu_matlab/gen_ell_y1.m), as a Poly."""
    E = sio.loadmat(os.path.join(os.path.dirname(path), 'ell_y1_online.mat'), squeeze_me=True, struct_as_record=False)['L1']
    return Poly('ell_y1', E)
