"""The DR RL gait policy's interface, shared by training (experiments/rl_train.py) and the trials, so the two can't drift.
  obs    = (y1, P(i-1), d(i), d(i+1), d(i+2), k/15), scaled as exp02's rl_ppo.py
  action = 2-D, clipped to [-1, 1]^2, an ABSOLUTE gait: mapped linearly onto the box [LO, HI], then snapped to the nearest
           candidate gait (scaled distance) that passes Liu's domain check at y1; the candidates are the gaits the MPC can
           choose (library-valid, inside Liu's polygon and box) on exp02's grid, p1 step 0.02 m/s, p2 step 0.01 m
  actor  = 64 x 64 tanh MLP (numpy here; trained with torch in rl_train.py), saved as rl_<name>.npz
No rate limit and no relative change: the policy can pick any gait the MPC can, at every step."""
import numpy as np
from .polys import scale_y1, scale_P
from .liu_mpc import polygon, LB, UB

NSTEP = 15
LO, HI = np.array([0.25, 0.15]), np.array([2.0, 0.7])


def obs_vec(y1, Pm, d, k):
    return np.array([y1 / 2.0, Pm[0] / 2.0, Pm[1] / 0.7, d[0] / 2.0, d[1] / 2.0, d[2] / 2.0, k / NSTEP], np.float32)


def actor_np(prm, o):
    h = np.tanh(prm['W0'] @ o + prm['b0']); h = np.tanh(prm['W1'] @ h + prm['b1'])
    return prm['W2'] @ h + prm['b2']


def load(path):
    z = np.load(path)
    return {k: z[k] for k in ('W0', 'b0', 'W1', 'b1', 'W2', 'b2')}


def candidates(lib):
    """The gait grid: (C unscaled, Cs scaled), library-valid (lib = sim GaitLib) and inside Liu's polygon and box."""
    p1 = np.round(np.arange(0.25, 2.0001, 0.02), 3); p2 = np.round(np.arange(0.15, 0.7001, 0.01), 3)
    C = np.array([(a, b) for a in p1 for b in p2 if lib.valid(a, b)])
    Cs = scale_P(C); up, lo = polygon(Cs[:, 0], Cs[:, 1])[0]
    keep = (up <= 0) & (lo <= 0) & np.all((Cs >= LB[:2]) & (Cs <= UB[:2]), axis=1)
    return C[keep], Cs[keep]


def peval(poly, *x):
    """A mpc.polys.Poly at many points: x broadcast to n points -> n values."""
    X = np.stack(np.broadcast_arrays(*[np.asarray(v, float) for v in x]), -1).reshape(-1, len(x))
    return np.prod(X[:, None, :] ** poly.p[None], axis=2) @ poly.M[0]


def act(a, y1, C, Cs, L):
    """Action -> the applied gait (p1, p2), or None if no candidate passes Liu's domain check at y1 (L = load_para())."""
    P = LO + (np.clip(a, -1, 1) + 1) / 2 * (HI - LO)
    dom = peval(L['exclude'], scale_y1(y1), Cs[:, 0], Cs[:, 1]) <= 1
    if not dom.any(): return None
    j = np.argmin(np.where(dom, np.sum((Cs - scale_P(P)) ** 2, 1), np.inf))
    return float(C[j, 0]), float(C[j, 1])
