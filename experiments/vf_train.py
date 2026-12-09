"""Reach-avoid (safety value) filter, offline: fitted Q-iteration of the discounted safety Bellman equation (Fisac et al.
2019) on the step data of experiments/gen_steps.py, ported from rabbit_mujoco/exp02/vf_train.py.
  state x = (y1, P(i-1)), action a = P(i), outcome: fell, or next state x' = (y1(i+1), P(i))
  a fall is terminal with value -1, a completed step has margin +1:
      Q(x, a) = -1                                                      if the step fell
      Q(x, a) = (1 - gamma) + gamma * min(1, max_{a' in A(x')} Q(x', a'))   otherwise
  fell = every failure (err not in 0, 1, 2: stalls, forward falls, scuffs, toe stuck); err 1 and 2 end a run in the data
  but are completed steps. A(x') = the candidate gaits of mpc/value_filter.py allowed by Liu's domain check at y1(i+1)
  (every other one, for speed, as exp02). Inputs in Liu's scaled coordinates (mpc/polys.py). Pushes are not observed: Q is
  the safety value under the data's push distribution.
Trains on the fit and cal splits (the filter has no calibration step, so it gets all the data our bounds and g use);
reports the AUC of -Q for a fall on the test split.
--fit-only: trains on the fit split only and calibrates tau per alpha on the cal split as experiments/stall_check.py does
  for g (split conformal, P(fail and Q >= tau) <= alpha per step), on the failures our bounds and g cover: scuff steps
  (seg2_swing_retouch, seg2_scuff_stuck) left out, every other failure counted. Saves alphas and tau in the npz.
Writes results/vf/vf_<tag>[fit].npz (numpy weights for mpc/value_filter.py) and results/vf/vf_<tag>[fit].log.
Usage:  uv run --with torch python experiments/vf_train.py --tag push150 [--gamma 0.9] [--iters 40]
                                                           [--fit-only [--alphas 0.01 0.05 0.10 0.20]]"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'sim')); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from rabbit_core import GaitLib
from stall_check import threshold
from mpc.polys import load_para, scale_y1, scale_P
from mpc.value_filter import candidates, peval


class QNet(torch.nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(5, h), torch.nn.Tanh(), torch.nn.Linear(h, h), torch.nn.Tanh(), torch.nn.Linear(h, 1))

    def forward(self, z):
        return torch.tanh(self.f(z)).squeeze(-1)      # Q in (-1, 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='push150')
    ap.add_argument('--gamma', type=float, default=0.9)
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--fit-only', action='store_true')
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.01, 0.05, 0.10, 0.20])
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))
    out = os.path.join(ROOT, 'results', 'vf'); os.makedirs(out, exist_ok=True)
    name = a.tag + 'fit' * a.fit_only
    logf = open(os.path.join(out, 'vf_%s.log' % name), 'w')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time()
    L = load_para(); _, Cs = candidates(GaitLib())
    Cm = Cs[np.arange(0, len(Cs), 2)].astype(np.float32)
    D = pd.read_csv(os.path.join(ROOT, 'results', 'steps_%s.csv' % a.tag))
    D = D[D.err != -9]                                   # simulator exceptions: no outcome
    test = (D.split == 'test').values; D, Dt = D[~test], D[test]
    if a.fit_only: Dc, D = D[D.split == 'cal'], D[D.split == 'fit']
    def prep(d):
        X = np.column_stack([scale_y1(d.y1.values), scale_P(d[['p1m', 'p2m']].values), scale_P(d[['p1', 'p2']].values)]).astype(np.float32)
        return X, ~d.err.isin([0, 1, 2]).values
    X, fell = prep(D); Xt, fell_t = prep(Dt)
    nxt = ~fell & np.isfinite(D.y1n.values)
    ysn = scale_y1(np.where(nxt, D.y1n.values, 1.0)).astype(np.float32)
    p = X[:, 3:5]
    dom = np.zeros((len(D), len(Cm)), bool)               # Liu's domain check at the next states
    ii = np.where(nxt)[0]
    for c0 in range(0, len(ii), 100):
        jj = ii[c0:c0 + 100]
        Y = np.repeat(ysn[jj], len(Cm)); A = np.tile(Cm, (len(jj), 1))
        dom[jj] = (peval(L['exclude'], Y, A[:, 0], A[:, 1]) <= 1).reshape(len(jj), len(Cm))
    log('vf %s: %d train steps (%s), falls %d, next states %d, candidates %d (of %d), test %d steps (%d falls), '
        'gamma %.2f, prep %.0f s' % (name, len(D), 'fit' if a.fit_only else 'fit + cal', fell.sum(), nxt.sum(), len(Cm), len(Cs),
                                      len(Dt), fell_t.sum(), a.gamma, time.time() - t0))
    net = QNet(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xg = torch.tensor(X)
    for it in range(a.iters):
        with torch.no_grad():                            # targets from the current Q
            vmax = np.full(len(D), -1.0, np.float32)
            for c0 in range(0, len(ii), 512):
                jj = ii[c0:c0 + 512]
                Z = np.empty((len(jj), len(Cm), 5), np.float32)
                Z[:, :, 0] = ysn[jj, None]; Z[:, :, 1:3] = p[jj, None, :]; Z[:, :, 3:5] = Cm[None, :, :]
                Qn = net(torch.tensor(Z.reshape(-1, 5))).numpy().reshape(len(jj), len(Cm))
                Qn = np.where(dom[jj], Qn, -np.inf)
                m = Qn.max(1); vmax[jj] = np.where(np.isfinite(m), m, -1.0)
        y = np.where(fell, -1.0, (1 - a.gamma) + a.gamma * np.minimum(1.0, vmax)).astype(np.float32)
        yt = torch.tensor(y)
        for ep in range(20):
            perm = torch.randperm(len(D))
            for b in range(0, len(D), 512):
                j = perm[b:b + 512]
                loss = torch.mean((net(Xg[j]) - yt[j]) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            q = net(Xg).numpy()
        log('iter %2d  loss %.4f  Q on falls %+.3f  on non-falls %+.3f  target mean %+.3f  %.0f s'
            % (it, loss.item(), q[fell].mean(), q[~fell].mean(), y.mean(), time.time() - t0))
    scuff = lambda d: d.why.isin(['seg2_swing_retouch', 'seg2_scuff_stuck']).values
    cal = {}
    if a.fit_only:                                       # tau per alpha on the cal split: accept Q >= tau, so g = -Q
        Xc, fail_c = prep(Dc[~scuff(Dc)])
        with torch.no_grad():
            qc = net(torch.tensor(Xc)).numpy()
        cal = dict(alphas=np.array(a.alphas), tau=np.array([-threshold(-qc, fail_c, al) for al in a.alphas]))
    W = [m for m in net.f if isinstance(m, torch.nn.Linear)]
    np.savez(os.path.join(out, 'vf_%s.npz' % name), W0=W[0].weight.detach().numpy(), b0=W[0].bias.detach().numpy(),
             W1=W[1].weight.detach().numpy(), b1=W[1].bias.detach().numpy(), W2=W[2].weight.detach().numpy(),
             b2=W[2].bias.detach().numpy(), gamma=a.gamma, **cal)
    from scipy.stats import mannwhitneyu
    with torch.no_grad():
        qt = net(torch.tensor(Xt)).numpy()
    auc = lambda f, s: mannwhitneyu(-s[f], -s[~f]).statistic / (f.sum() * (~f).sum()) if 0 < f.sum() < len(f) else np.nan
    log('AUC of -Q for a fall: train %.3f, test %.3f' % (auc(fell, q), auc(fell_t, qt)))
    for tau in (0.5, 0.8, 0.9, 0.95, 0.97):
        acc = qt >= tau
        log('tau %.2f (test): accepts %.1f%% of steps, fall rate among accepted %.2f%%, among rejected %.2f%%'
            % (tau, 100 * acc.mean(), 100 * fell_t[acc].mean() if acc.any() else np.nan, 100 * fell_t[~acc].mean() if (~acc).any() else np.nan))
    if a.fit_only:
        keep = ~scuff(Dt)
        for al, tau in zip(cal['alphas'], cal['tau']):
            acc = keep & (qt >= tau)
            log('alpha %.3f: tau %+.4f (cal) | test: accepted %5.1f%%, fail among accepted %4.1f%%, miss (fail and accepted) %.2f%%'
                % (al, tau, 100 * acc.sum() / keep.sum(), 100 * fell_t[acc].mean() if acc.any() else np.nan,
                   100 * (acc & fell_t).sum() / keep.sum()))
    log('wrote %s' % os.path.join(out, 'vf_%s.npz' % name))
