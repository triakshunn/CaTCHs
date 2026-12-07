"""Plan step 1c: Liu's Steps 4-6 (unmodified) on the bounds from experiments/liu_step3.py -> our online_para.mat.

Runs in the same work folder results/liu_<tag>/ (files there come before his on the path), one MATLAB process per script:
 Step 4  run_FRS_fun(3, 8)         reachable set of y1 over 3 steps, from B1           -> FRS_result_T3deg8.mat
 Step 5  gen_ell                   y1 >= 0 over those steps, from the reachable set     -> ell_fun_deg14.mat
         gen_ell_y2, gen_ell_y3y4  y2 <= pi, pi/2 < y3, y4 < 3 pi/2 for the next 2 gaits, from B2-B4
                                                                      -> ell_y2_fun_deg12.mat, ell_y3y4_fun_deg12.mat
 Step 6  gen_online_parameter      packs these with his speed model and exclusion region -> online_para.mat
His ind_Pspace.mat, speed_fun.mat and exclude_aux.mat are used as released. A failed script stops the run, so a later
step never falls back to his released file of the same name.
--dom: Step 4 as matlab/liu_matlab/run_FRS_fun_dom.m instead, starts restricted to y1(i) in [0 rad/s, 0.8 scaled] (the
start range of his gen_ell.m) and K-step starts y1 >= 0; runs in results/liu_<tag>_dom/ on the bounds of results/liu_<tag>/.
Usage:  uv run python experiments/liu_steps4to6.py [--tag w2] [--dom]     (Mac: Step 4 alone took 66 min on Dec 2)
Env: MATLAB, MOSEK_TOOLBOX as for experiments/liu_step3.py"""
import argparse, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mpc.polys import scale_y1

STEPS = (('Step 4', 'run_FRS_fun(3, 8)'), ('Step 5', 'gen_ell'), ('Step 5', 'gen_ell_y2'), ('Step 5', 'gen_ell_y3y4'),
        ('Step 6', 'gen_online_parameter'))


if __name__ == '__main__':
   ap = argparse.ArgumentParser()
   ap.add_argument('--tag', default='w2')
   ap.add_argument('--dom', action='store_true')
   a = ap.parse_args()
   work = os.path.join(ROOT, 'results', 'liu_' + a.tag)
   if a.dom:
       src, work = work, work + '_dom'
       os.makedirs(work, exist_ok=True)
       for f in ('dynamics_error_bound.mat', 'SBM_model_scaled.mat'): shutil.copy(os.path.join(src, f), work)
       z = scale_y1(0.0)
       STEPS = (('Step 4', 'run_FRS_fun_dom(3, 8, %.10f, 0.8, %.10f)' % (z, z)),) + STEPS[1:]
   matlab = os.environ.get('MATLAB') or shutil.which('matlab') or '/Applications/MATLAB_R2026a.app/bin/matlab'
   mosek = os.environ.get('MOSEK_TOOLBOX', os.path.expanduser('~/mosek/11.2/toolbox/r2022b'))
   setup = "addpath('%s'); setup_liu; addpath('%s'); cd('%s'); " % (os.path.join(ROOT, 'matlab', 'liu_matlab'), mosek, work)
   for step, call in STEPS:
       name, t0 = call.split('(')[0], time.time()
       with open(os.path.join(work, name + '.log'), 'w') as log:
           subprocess.run([matlab, '-batch', setup + call], stdout=log, stderr=subprocess.STDOUT, check=True)
       print('%s %-22s %6.1f min' % (step, name, (time.time() - t0) / 60), flush=True)
   print('->', os.path.join(work, 'online_para.mat'))