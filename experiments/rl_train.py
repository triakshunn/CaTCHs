"""Domain-randomised RL baseline (CaTCh push comparison): a gait policy trained with PPO on W2, pushes in training.
Port of rabbit_mujoco/exp02/rl_ppo.py (same PPO, networks and no-early-fall guard) with the CaTCHs task and action space:
  obs, action  mpc/rl_policy.py: ABSOLUTE gait, any candidate the MPC can choose (no rate limit); none allowed -> hold P(i-1)
  task   = random300's: v1 for decisions 1-4, v2 after, both U[0.2, 2] (from the training RNG, never random300's seed 563);
           start gait = library gait nearest v1, start state from Liu's records + 2 warm-up steps (experiments/trials.py)
  sim    = warm-up on Liu's event logic, then W2's scuff window (--scuff); pushes from sim/pushes.py, mode 'id', F ~ U[-FMAX,
           FMAX], drawn once per decision from an RNG of its own, none in warm-up
  reward = -(v - d)^2 per step: the MPC's cost form (its first-step weight n = 100 only scales it, so W = 1 here, which
           keeps the critic's targets small), v = hip x over the step / step time (trials.py's speed); any failure (fell, or
           err not 0 / 2 as trials.py ends a trial) ends the episode with -(C_FALL + W * 1.5^2 * steps left), 1.5 m/s being
           about the worst error, so falling never beats walking badly
Usage:  uv run --with torch python experiments/rl_train.py NAME C_FALL [--fmax 150] [--scuff 0.03] [--workers 18]
                                                      [--minutes 150] [--ep-per-worker 4]
Writes results/rl/rl_NAME.npz (actor, numpy), rl_NAME_critic.pt and rl_NAME.log (one line per PPO iteration)."""
import argparse, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'sim')); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import pushes, trials
from mpc import rl_policy as RP
from mpc.polys import load_para

W, VMAX_ERR = 1.0, 1.5


# ---------------- rollout workers ----------------
def w_init(fmax, c_fall, scuff):
    global WK, L, C, Cs, PL, SL, FMAX, C_FALL, SCUFF
    WK = trials.walker(); L = load_para(); C, Cs = RP.candidates(WK.lib); PL, SL = trials.library_speeds()
    FMAX, C_FALL, SCUFF = fmax, c_fall, scuff


def start_gait(v1):
    """random300's start gait for desired speed v1 (experiments/trials.py specs)."""
    d = np.abs(PL[:, 0] - v1); c = np.flatnonzero(d <= d.min() + 1e-9)
    return tuple(float(x) for x in PL[c[np.argmin(np.abs(SL[c] - v1))]])


def episode(rng, prm, logstd):
    v1, v2 = rng.uniform(0.2, 2.0, 2); ref = np.r_[[v1] * 4, [v2] * (RP.NSTEP - 2)]
    P = start_gait(v1); w = WK
    w.scuff_window = 0.0; w.push = None
    if trials.start(w, dict(start='record', P0=P)) is None: return None
    w.scuff_window = SCUFF
    prng = np.random.default_rng(rng.integers(1 << 62))
    _, dqL = w.liu_state(); y1 = dqL[2] + dqL[3] + dqL[4] / 2
    O, A, LP, R, info = [], [], [], [], dict(fell=0, err_post=[], steps=0)
    for k in range(RP.NSTEP):
        d = ref[k:k + 3]; ob = RP.obs_vec(y1, P, d, k); mu = RP.actor_np(prm, ob)
        a = mu + np.exp(logstd) * rng.standard_normal(2)
        lp = float(-0.5 * np.sum(((a - mu) / np.exp(logstd)) ** 2) - np.sum(logstd) - np.log(2 * np.pi))
        Pn = RP.act(a, y1, C, Cs, L) or P
        w.push = pushes.draw(prng, Pn, FMAX, 'id'); x0 = w.d.qpos[0]
        o = w.step(Pn); w.push = None
        O.append(ob); A.append(a.astype(np.float32)); LP.append(lp); info['steps'] += 1
        if o.get('fell') or o['err'] not in (0, 2):
            R.append(-(C_FALL + W * VMAX_ERR ** 2 * (RP.NSTEP - 1 - k))); info['fell'] = 1; break
        v = (w.d.qpos[0] - x0) / o['t']
        R.append(-W * (v - d[0]) ** 2)
        if k >= 4: info['err_post'].append(abs(v - d[0]))
        P = Pn; y1 = o['y1']
    return np.array(O), np.array(A), np.array(LP, np.float32), np.array(R, np.float32), info


def rollout(job):
    seed, prm, logstd, n_ep = job
    rng = np.random.default_rng(seed); out = []
    while len(out) < n_ep:
        e = episode(rng, prm, logstd)
        if e is not None: out.append(e)
    return out


# ---------------- PPO (exp02's) ----------------
class Actor(torch.nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.l0, self.l1, self.l2 = torch.nn.Linear(7, h), torch.nn.Linear(h, h), torch.nn.Linear(h, 2)
        self.logstd = torch.nn.Parameter(torch.full((2,), np.log(0.3), dtype=torch.float32))
        torch.nn.init.zeros_(self.l2.bias); self.l2.weight.data *= 0.01

    def forward(self, o):
        return self.l2(torch.tanh(self.l1(torch.tanh(self.l0(o)))))

    def np_params(self):
        return dict(W0=self.l0.weight.detach().numpy().copy(), b0=self.l0.bias.detach().numpy().copy(),
                    W1=self.l1.weight.detach().numpy().copy(), b1=self.l1.bias.detach().numpy().copy(),
                    W2=self.l2.weight.detach().numpy().copy(), b2=self.l2.bias.detach().numpy().copy())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('c_fall', type=float)
    ap.add_argument('--fmax', type=float, default=150.0)
    ap.add_argument('--scuff', type=float, default=0.03)
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--minutes', type=float, default=150.0)
    ap.add_argument('--ep-per-worker', type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(ROOT, 'results', 'rl'); os.makedirs(out, exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(1)
    actor = Actor(); critic = torch.nn.Sequential(torch.nn.Linear(7, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    GAM, LAM, CLIP, EPOCHS, MB = 0.99, 0.95, 0.2, 10, 256
    logf = open(os.path.join(out, 'rl_%s.log' % a.name), 'w')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    log('rl %s: C_FALL %g, FMAX %g, scuff %g s, workers %d x %d episodes/iter, budget %g min'
        % (a.name, a.c_fall, a.fmax, a.scuff, a.workers, a.ep_per_worker, a.minutes))
    t0 = time.time(); it = 0
    with Pool(a.workers, initializer=w_init, initargs=(a.fmax, a.c_fall, a.scuff)) as pool:
        while (time.time() - t0) / 60 < a.minutes:
            prm = actor.np_params(); ls = actor.logstd.detach().numpy().copy()
            jobs = [([31, zlib.crc32(a.name.encode()), it, j], prm, ls, a.ep_per_worker) for j in range(a.workers)]
            eps = [e for o in pool.map(rollout, jobs) for e in o]
            O = torch.tensor(np.concatenate([e[0] for e in eps])); A = torch.tensor(np.concatenate([e[1] for e in eps]))
            LP0 = torch.tensor(np.concatenate([e[2] for e in eps]))
            with torch.no_grad():
                V = critic(O).squeeze(-1).numpy()
            adv, ret, i0 = [], [], 0
            for e in eps:
                r = e[3]; n = len(r); v = V[i0:i0 + n]; i0 += n
                g = np.zeros(n, np.float32); last = 0.0
                for t in reversed(range(n)):
                    vn = v[t + 1] if t + 1 < n else 0.0         # fall or end of task: terminal
                    delta = r[t] + GAM * vn - v[t]; last = delta + GAM * LAM * last; g[t] = last
                adv.append(g); ret.append(g + v)
            ADV = torch.tensor(np.concatenate(adv)); RET = torch.tensor(np.concatenate(ret))
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            for _ in range(EPOCHS):
                perm = torch.randperm(len(O))
                for b in range(0, len(O), MB):
                    j = perm[b:b + MB]
                    mu = actor(O[j]); std = torch.exp(actor.logstd)
                    lp = (-0.5 * ((A[j] - mu) / std) ** 2 - actor.logstd - 0.5 * np.log(2 * np.pi)).sum(-1)
                    ratio = torch.exp(lp - LP0[j])
                    pl = -torch.min(ratio * ADV[j], torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADV[j]).mean()
                    vl = ((critic(O[j]).squeeze(-1) - RET[j]) ** 2).mean()
                    loss = pl + 0.5 * vl
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5); opt.step()
            fr = np.mean([e[4]['fell'] for e in eps]); ep_ret = np.mean([e[3].sum() for e in eps])
            ep = [x for e in eps for x in e[4]['err_post']]
            log('it %3d  steps %5d  return %8.2f  falls %5.1f%%  |v-d| after switch %.3f  std %s  %.1f min'
                % (it, len(O), ep_ret, 100 * fr, np.mean(ep) if ep else np.nan, np.exp(actor.logstd.detach().numpy()).round(3),
                   (time.time() - t0) / 60))
            np.savez(os.path.join(out, 'rl_%s.npz' % a.name), **actor.np_params(), c_fall=a.c_fall, fmax=a.fmax, scuff=a.scuff, it=it)
            torch.save(critic.state_dict(), os.path.join(out, 'rl_%s_critic.pt' % a.name))
            it += 1
    log('done')
