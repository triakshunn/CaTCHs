"""Plan step 1b: Liu's Step 3 (Step3.Dynamics_Bounds/SBM_bounding_error.m, unmodified) on W2 data -> his bounds B1-B4.

Work folder results/liu_<tag>/ (his repo is not touched); his script runs there, so files in it come before his on the path:
 Sim_results.mat       our results/Sim_results_<tag>.mat (experiments/gen_steps.py, fit split)
 Sim_results_supp.mat  his 6 supplementary B2 points re-simulated on W2. His file (no script released) holds 6 forward
                       falls from a ~0.5 m step into a 0.16-0.19 m step, each recorded at y1 = pi; here the same 6 gait
                       pairs, started at y1 = pi (Liu's default state for P(i-1), velocities scaled), y2 and err from W2
His my_bnd.mat, SBM_model_unscaled.mat and exclusion region (exclude_aux.mat) are used as released.
Writes results/liu_<tag>/dynamics_error_bound.mat (+ SBM_model_scaled.mat, step3.log).
Usage:  uv run python experiments/liu_step3.py [--tag w2]
Env: MATLAB (default: `matlab` on PATH, else /Applications/MATLAB_R2026a.app/bin/matlab),
    MOSEK_TOOLBOX (default: ~/mosek/11.2/toolbox/r2022b)"""
import argparse, os, shutil, subprocess, sys, time
from math import pi
import numpy as np, scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim'))
from plant import W2
from rabbit_core import REPO

STEP3 = os.path.join(REPO, 'Step3.Dynamics_Bounds')


def supp():
   """Liu's 6 supplementary gait pairs on W2 from y1 = pi, as his struct array res_supp."""
   L = sio.loadmat(os.path.join(STEP3, 'Sim_results_supp.mat'), squeeze_me=True, struct_as_record=False)['res_supp']
   w = W2()
   S = np.empty((1, len(L)), dtype=[(f, object) for f in ('err', 'k_minus', 'k_plus', 'dth_minus', 'y2')])
   for j, x in enumerate(L):
       w.reset_gait(tuple(x.k_minus)); qL, dqL = w.liu_state()
       w.reset_from_liu(qL, dqL * pi / (dqL[2] + dqL[3] + dqL[4]/2))
       o = w.step(tuple(x.k_plus))
       S[0, j] = (float(o['err']), np.array(x.k_minus, float), np.array(x.k_plus, float), pi, o['y2'])
       print('supp %d: W2 err %d, y2 %.4f   (Liu: err %d, y2 %.4f)' % (j + 1, o['err'], o['y2'], x.err, x.y2))
   return S


if __name__ == '__main__':
   ap = argparse.ArgumentParser()
   ap.add_argument('--tag', default='w2')
   a = ap.parse_args()
   work = os.path.join(ROOT, 'results', 'liu_' + a.tag); os.makedirs(work, exist_ok=True)
   shutil.copy(os.path.join(ROOT, 'results', 'Sim_results_%s.mat' % a.tag), os.path.join(work, 'Sim_results.mat'))
   sio.savemat(os.path.join(work, 'Sim_results_supp.mat'), {'res_supp': supp()})
   matlab = os.environ.get('MATLAB') or shutil.which('matlab') or '/Applications/MATLAB_R2026a.app/bin/matlab'
   mosek = os.environ.get('MOSEK_TOOLBOX', os.path.expanduser('~/mosek/11.2/toolbox/r2022b'))
   cmd = "addpath('%s'); setup_liu; addpath('%s'); cd('%s'); SBM_bounding_error" % (os.path.join(ROOT, 'matlab', 'liu_matlab'), mosek, work)
   t0 = time.time()
   with open(os.path.join(work, 'step3.log'), 'w') as log:
       subprocess.run([matlab, '-batch', cmd], stdout=log, stderr=subprocess.STDOUT, check=True)
   print('Step 3: %.0f s -> %s' % (time.time() - t0, os.path.join(work, 'dynamics_error_bound.mat')))