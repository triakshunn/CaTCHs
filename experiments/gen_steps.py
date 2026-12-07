"""Step data from the Python plant W2 in the format of Liu's Step3.Dynamics_Bounds/Sim_results.mat (plan step 1a).

The generator, reconstructed from Liu's file (7957 steps in 1899 runs):
 - start: Liu's default state for a gait k0 (Walker.reset_gait) with every velocity scaled by c ~ U[0.14, 1.06];
   each of his run starts is exactly that (residual 4e-15) with c in [0.141, 1.064]
 - gaits: k0 and every next gait uniform over the library gaits with p1 in [0.2, 2.0], p2 in [0.1, 0.7], independent
   of the current gait (his gaits: total-variation distance 0.03 to this distribution)
 - up to 5 gait switches per run; a run stops at the first err != 0 (in his file every err 1 or 2 ends its run)
Each run goes whole into one split (fit / cal / test = 50 / 25 / 25 %), so no run is shared between splits.
Writes results/
 steps_<tag>.csv          one row per step, all splits, W2's outputs as returned (y-values kept on failed steps)
 Sim_results_<tag>.mat    the fit split as Liu's struct array `result`, his empty fields kept: dth_plus only for err 0-2,
                          phi for err 0-3, y3 and y4 for err 0; his safe_dth and safe_err (unused by Step 3) left out
--scuff SEC: W2's scuff window (sim/plant.py scuff_window): a swing-toe re-touch within SEC of touchdown is let through;
scuff_depth (m) on each step.
--push FMAX: pushes as in sim/pushes.py (mode 'id', F ~ U[-FMAX, FMAX]), from their own RNG stream so the gait
sequence is the same as without pushes; push_t (s) and push_F (N) on each step, NaN and 0 when not pushed.
Usage:  uv run python experiments/gen_steps.py [--runs 4500] [--seed 0] [--tag w2] [--scuff SEC] [--push FMAX] [--procs N]"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim'))
from plant import W2
import pushes

NSWITCH = 5                                          # gait switches per run
C_RANGE = (0.14, 1.06)                               # start velocity scale
BOX = ((0.2, 2.0), (0.1, 0.7))                       # p1, p2 ranges of Liu's gaits
SPLITS = (('fit', 0.5), ('cal', 0.25), ('test', 0.25))
LIU_FIELDS = ('err', 'k_minus', 'k_plus', 'dth_minus', 'y_minus', 'dth_plus', 'phi', 'y3', 'y4')

_w = None
def walker():
   global _w
   if _w is None: _w = W2()
   return _w


def gait(w, rng):
   """A library gait, uniform over BOX (rejection)."""
   while True:
       P = (rng.uniform(*BOX[0]), rng.uniform(*BOX[1]))
       if w.lib.valid(*P): return P


def run_one(job):
   seed, run, scuff, fmax = job
   w, rng = walker(), np.random.default_rng([seed, run])
   prng = np.random.default_rng([seed, run, 1])
   w.scuff_window = scuff
   Pm = gait(w, rng)
   w.reset_gait(Pm); qL, dqL = w.liu_state()
   w.reset_from_liu(qL, rng.uniform(*C_RANGE) * dqL)
   rows = []
   for k in range(NSWITCH):
       qL, dqL = w.liu_state(); P = gait(w, rng)
       w.push = pushes.draw(prng, P, fmax)
       try:
           o = w.step(P)
       except Exception:
           o = dict(err=-9, why='exception')
       pu, w.push = w.push, None
       rows.append(dict(run=run, k=k, p1m=Pm[0], p2m=Pm[1], p1=P[0], p2=P[1], y1=dqL[2] + dqL[3] + dqL[4]/2,
                        err=o['err'], why=o.get('why', ''), y1n=o.get('y1', np.nan), y2=o.get('y2', np.nan),
                        y3=o.get('y3', np.nan), y4=o.get('y4', np.nan), **{'x%d' % i: v for i, v in enumerate(np.r_[qL, dqL])}, scuff_depth=o.get('scuff_depth', 0.0),
                        push_t=pu[0] if pu else np.nan, push_F=pu[2] if pu else 0.0))
       if o['err'] != 0: break
       Pm = P
   return rows


def to_liu(D):
   """Liu's 1 x n struct array `result` from step rows; [] where his file has an empty field."""
   E = np.empty((0, 0))
   S = np.empty((1, len(D)), dtype=[(f, object) for f in LIU_FIELDS])
   for j, r in enumerate(D.itertuples()):
       S[0, j] = (float(r.err), np.array([r.p1m, r.p2m]), np.array([r.p1, r.p2]), r.y1,
                  np.array([getattr(r, 'x%d' % i) for i in range(14)]).reshape(14, 1),
                  r.y1n if r.err in (0, 1, 2) else E, r.y2 if r.err in (0, 1, 2, 3) else E,
                  r.y3 if r.err == 0 else E, r.y4 if r.err == 0 else E)
   return S


if __name__ == '__main__':
   ap = argparse.ArgumentParser()
   ap.add_argument('--runs', type=int, default=4500)
   ap.add_argument('--seed', type=int, default=0)
   ap.add_argument('--tag', default='w2')
   ap.add_argument('--scuff', type=float, default=0.0, help='let a swing-toe re-touch within SEC of touchdown through (0 = off)')
   ap.add_argument('--push', type=float, default=0.0, help='push size FMAX (N), F ~ U[-FMAX, FMAX] on a share of steps (0 = off)')
   ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
   a = ap.parse_args()
   out = os.path.join(ROOT, 'results'); os.makedirs(out, exist_ok=True)
   t0 = time.time()
   with Pool(a.procs) as pool: rows = pool.map(run_one, [(a.seed, r, a.scuff, a.push) for r in range(a.runs)], chunksize=4)
   D = pd.DataFrame([r for rs in rows for r in rs])
   order = np.random.default_rng(a.seed).permutation(a.runs)
   split = np.empty(a.runs, object)
   for (name, _), ids in zip(SPLITS, np.split(order, np.cumsum([int(f * a.runs) for _, f in SPLITS])[:-1])): split[ids] = name
   D.insert(0, 'split', split[D.run])
   D.to_csv(os.path.join(out, 'steps_%s.csv' % a.tag), index=False)
   sio.savemat(os.path.join(out, 'Sim_results_%s.mat' % a.tag), {'result': to_liu(D[D.split == 'fit'])})
   print('%d runs, %d steps in %.0f s' % (a.runs, len(D), time.time() - t0))
   print('steps per split:', D.split.value_counts().to_dict())
   print('err codes (%% of steps):', (100 * D.err.value_counts(normalize=True)).round(2).to_dict(),
         '  Liu: {0: 91.53, 8: 6.1, 3: 1.71, 1: 0.35, 2: 0.31}')