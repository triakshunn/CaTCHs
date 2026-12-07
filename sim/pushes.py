"""Push model shared by the data generator, the RL training and the trials (CaTCh push experiments, Dec 7, 2026).
A step is pushed with probability P_PUSH: a horizontal force F on the hip for DUR s, starting at a random fraction of the
step's nominal duration p2/p1 (step length / average speed), so a push lands anywhere in the step it is drawn for.
  mode 'id':     F ~ U[-fmax, fmax]       (training and calibration, fmax = 150 N)
  mode 'fixed':  F = +-fmax, random sign  (the out-of-distribution sweep)
Every call draws three numbers whether or not the step is pushed, so runs that share an RNG see the same pushes step by
step, whatever gaits they choose. W2.push takes (t0, dur, F) in step-local time; W2 turns it off in its segment-3 check."""
P_PUSH, DUR = 0.3, 0.1


def draw(rng, P, fmax, mode='id'):
    """The push for one step on gait P = (p1, p2): (t0, DUR, F), or None (no push this step, or fmax = 0)."""
    hit, u, s = rng.random(3)
    if fmax <= 0 or hit >= P_PUSH: return None
    F = fmax * (2 * s - 1) if mode == 'id' else fmax * (1.0 if s < 0.5 else -1.0)
    return (u * P[1] / P[0], DUR, F)
