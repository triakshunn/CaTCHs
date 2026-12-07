"""Reach-avoid (safety value) filter, online part: the numpy forward pass of experiments/vf_train.py's Q network and the
least-restrictive gait choice of exp02 (rabbit_mujoco/exp02/closed02.py vf_decide), on CaTCHs' Liu polynomials.
  Q(y1, P(i-1), P(i)) in (-1, 1), inputs in Liu's scaled coordinates (mpc/polys.py); -1 = the step falls.
  decide: among the candidate gaits allowed by Liu's domain check at y1, the cheapest with Q >= tau, else the highest Q;
  cost NW (speed(P) - d0)^2 + EPS |P - P(i-1)|^2 (scaled), NW and EPS as exp02 (speed = Liu's speed model, the MPC's
  first-step term; EPS only breaks ties).
Candidates: the RL policy's grid (mpc/rl_policy.py candidates: the gaits the MPC can choose, on exp02's grid), so both
baselines choose from the same set."""
import numpy as np
from .polys import scale_y1, scale_P
from .rl_policy import candidates, peval

NW, EPS = 100.0, 1e-3


def load(path):
    return dict(np.load(path))


def q(prm, y1s, Pms, Cs):
    """Q at the state (scaled y1, scaled P(i-1)) for every candidate in Cs (scaled)."""
    Z = np.column_stack([np.full(len(Cs), y1s), np.tile(Pms, (len(Cs), 1)), Cs])
    h = np.tanh(Z @ prm['W0'].T + prm['b0']); h = np.tanh(h @ prm['W1'].T + prm['b1'])
    return np.tanh(h @ prm['W2'].T + prm['b2'])[:, 0]


def decide(prm, tau, y1, Pm, d0, C, Cs, L):
    """The filter's gait (p1, p2) and its Q, or (None, nan) when Liu's domain check allows no candidate at y1."""
    y1s, Pms = float(scale_y1(y1)), scale_P(Pm)
    dom = peval(L['exclude'], np.full(len(Cs), y1s), Cs[:, 0], Cs[:, 1]) <= 1
    if not dom.any(): return None, np.nan
    Q = q(prm, y1s, Pms, Cs)
    cost = NW * (peval(L['speed'], Cs[:, 0], Cs[:, 1]) - d0) ** 2 + EPS * np.sum((Cs - Pms) ** 2, axis=1)
    ok = dom & (Q >= tau)
    j = int(np.argmin(np.where(ok, cost, np.inf))) if ok.any() else int(np.argmax(np.where(dom, Q, -np.inf)))
    return (float(C[j, 0]), float(C[j, 1])), float(Q[j])
