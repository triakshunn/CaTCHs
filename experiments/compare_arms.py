"""CaTCh push comparison: ours vs DR RL vs the reach-avoid filter on random300, over the push conditions of
experiments/sweep_push.sh (results/<file>.csv from experiments/trials.py; missing runs are skipped).
Per arm and condition, over trials whose warm-up succeeded:
  failures   trials ending in a fall (err 3-8): real falls (forward, backward, other) + toe stuck (seg2_scuff_stuck, a scuff the
             30 ms window could not clear); Wilson 95% interval; Clopper-Pearson one-sided 95% upper bound (the binomial
             certificate a DR policy would state; valid for any arm, the trials being independent draws)
  per step   failures / decisions applied, against the stated per-step rate (ours: alpha_band + alpha_stall = 11%)
  tracking   mean |speed - v_des| over completed decisions after the switch (k >= 5)
  no gait    trials stopped with no gait (err -2); fallback / held: share of decisions on the stored plan / the previous gait
Writes results/compare_push.csv and results/compare_push.png (failures and tracking against the push condition).
Usage:  uv run python experiments/compare_arms.py"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from compare import outcomes, kind_python, wilson

ARMS = [('Ours (10% + threshold 1%)', 'random300_proposed_push150_confout_a10_g01_push150_exact_fallback_scuff30{c}_fmincon'),
        ('DR RL, C = 0', 'random300_rl-c0_scuff30{c}'), ('DR RL, C = 5', 'random300_rl-c5_scuff30{c}'),
        ('DR RL, C = 50', 'random300_rl-c50_scuff30{c}'),
        ('Reach-avoid, tau 0.9', 'random300_vf-push150-0.9_scuff30{c}'), ('Reach-avoid, tau 0.97', 'random300_vf-push150-0.97_scuff30{c}')]
CONDS = [('0 N', ''), ('ID', '_push150'), ('150 N', '_push150fixed'), ('200 N', '_push200fixed'), ('250 N', '_push250fixed'),
         ('300 N', '_push300fixed')]
STATED = {'Ours (10% + threshold 1%)': 0.11}


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound on a rate, k of n."""
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def summary(D):
    D = D.copy(); D['method'] = 'arm'
    O = outcomes(D, kind_python); O = O[O.outcome != 'warm-up failed']
    stuck = O.why.eq('seg2_scuff_stuck') & O.outcome.eq('fell')
    fell = O.outcome.eq('fell'); n, f = len(O), int(fell.sum())
    applied = D[D.err.notna() & ~D.err.isin([-10, -2, -1])]
    done = applied[applied.err.isin([0, 2]) & np.isfinite(applied.speed) & (applied.k >= 5)]
    lo, hi = wilson(f, n)
    return dict(trials=n, completed=int(O.outcome.eq('completed').sum()), failures=f, fail_pct=100 * f / n, ci_lo=lo, ci_hi=hi,
                cp95=100 * cp_upper(f, n), real=int((fell & ~stuck).sum()), stuck=int(stuck.sum()),
                no_gait=int(O.outcome.eq('no feasible solution').sum()), per_step=100 * f / max(len(applied), 1),
                tracking=float(np.mean(np.abs(done.speed - done.v_des))) if len(done) else np.nan,
                fallback=100 * float((D.fallback > 0).mean()), held=100 * float(D.opt_status.eq('held').mean()))


if __name__ == '__main__':
    rows = []
    for arm, stem in ARMS:
        for cond, c in CONDS:
            f = os.path.join(ROOT, 'results', stem.format(c=c) + '.csv')
            if os.path.exists(f): rows.append(dict(arm=arm, cond=cond, **summary(pd.read_csv(f))))
    if not rows: sys.exit('no runs found')
    R = pd.DataFrame(rows); R.to_csv(os.path.join(ROOT, 'results', 'compare_push.csv'), index=False)
    pd.set_option('display.width', 200)
    show = R.assign(failures=R.apply(lambda r: '%d (%.1f%%, %.1f-%.1f)' % (r.failures, r.fail_pct, r.ci_lo, r.ci_hi), axis=1))
    print(show[['arm', 'cond', 'trials', 'completed', 'failures', 'real', 'stuck', 'no_gait', 'cp95', 'per_step', 'tracking',
                'fallback', 'held']].round(2).to_string(index=False))
    for arm, s in STATED.items():
        for r in R[R.arm == arm].itertuples():
            print('%s, %s: per-step failures %.2f%% vs stated <= %.0f%%' % (arm, r.cond, r.per_step, 100 * s))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    order = [c for c, _ in CONDS if c in set(R.cond)]; x = {c: i for i, c in enumerate(order)}
    for arm, _ in ARMS:
        S = R[R.arm == arm]
        if not len(S): continue
        xs = [x[c] for c in S.cond]
        ax[0].errorbar(xs, S.fail_pct, yerr=[S.fail_pct - S.ci_lo, S.ci_hi - S.fail_pct], marker='o', capsize=3, label=arm)
        ax[1].plot(xs, S.tracking, marker='o', label=arm)
    for a, t in zip(ax, ('trials ending in a failure (%, Wilson 95%)', 'speed error after the switch (m/s)')):
        a.set_xticks(range(len(order))); a.set_xticklabels(order); a.set_xlabel('push condition'); a.set_title(t); a.grid(alpha=0.3)
    ax[0].legend(fontsize=9)
    fig.savefig(os.path.join(ROOT, 'results', 'compare_push.png'), dpi=150)
    print('wrote results/compare_push.csv, results/compare_push.png')
