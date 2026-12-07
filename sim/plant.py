"""Fixed rigid RABBIT port (Dec 1, 2026) so it follows Liu's released Sim_RABBIT_walking.m event logic.
Differences from rabbit_core.Walker.step (the old port):
  - controller evaluated inside every RK4 stage (MATLAB evaluates PD_controller inside the ODE), not held for h
  - MATLAB's 5 event functions with their directions and guards (all off for t_seg < 1 ms; dth = 0 off for t_seg < 10 ms
    or theta < pi), per segment, located by regula falsi to the crossing (ode45 stops on the event)
    old port: touchdown ignored for the first 50 ms and detected by level (toe_z <= 0), no localisation
  - MATLAB error codes per segment, incl. err 8 for a swing-toe re-touch after impact and for a stall right after mid-stance
  - pushes (Walker.push, step-local time) act in segments 1-2 only, never in the segment-3 check
  - optional segment 3 (mid-stance -> next touchdown on the same gait), which MATLAB simulates and fails with err 8;
    the returned state is still the mid-stance state; a segment-3 failure is returned with fell=True (Liu's loop stops)
  - a backward stall after touchdown (dth -> 0 before mid-stance) sets y1 to Liu's deficit on the failure, as the old
    port did for its err 4, so the fitting code (fit01.prep) sees the same representable backward falls
  - scuff_window (s, default 0 = off; Dec 6 scuff test): a swing-toe re-touch that early after touchdown is let through,
    so the trailing toe may dip below the ground instead of ending the step; scuff_depth = deepest dip inside the window
    (m, 0 when nothing was let through); a let-through toe still below the ground when the window ends fails the step
    (err 8, seg2_scuff_stuck)
"""
import os, sys, numpy as np, mujoco
from math import pi, sqrt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rabbit_core import Walker, G

NAN = float('nan')


class W2(Walker):
    def __init__(self, *a, h=5e-4, seg3=True, scuff_window=0.0, **k):
        super().__init__('rigid', *a, **k)
        self.h = h; self.seg3 = seg3
        self.scuff_window = scuff_window; self._seg2 = False; self._scuffed = False; self._dip = 0.0; self._scuff_end = None

    # ---- continuous-control dynamics ----
    def _acc_cl(self, q, dq):
        qL, dqL = self.to_liu(q), self.to_liu(dq)
        tau = self.ctl.torque(qL, dqL, self.nominal_F(qL, dqL))
        return self._rigid_acc(q, dq, tau)

    def _rk4(self, h):
        q, dq = self.d.qpos.copy(), self.d.qvel.copy()
        k1v = self._acc_cl(q, dq); k1q = dq
        fx, fz = self._lam                      # stance-toe contact force at the stage-1 state (as Walker.advance)
        self.fz_min = min(self.fz_min, fz)
        self.mu_req = max(self.mu_req, abs(fx)/fz) if fz > 1e-6 else np.inf
        k2v = self._acc_cl(q + h/2*k1q, dq + h/2*k1v); k2q = dq + h/2*k1v
        k3v = self._acc_cl(q + h/2*k2q, dq + h/2*k2v); k3q = dq + h/2*k2v
        k4v = self._acc_cl(q + h*k3q, dq + h*k3v); k4q = dq + h*k3v
        self.d.qpos[:] = q + h/6*(k1q + 2*k2q + 2*k3q + k4q)
        self.d.qvel[:] = dq + h/6*(k1v + 2*k2v + 2*k3v + k4v)
        mujoco.mj_forward(self.m, self.d)
        self.t += h; self.tseg += h

    def _save(self):
        return self.d.qpos.copy(), self.d.qvel.copy(), self.t, self.tseg

    def _load(self, s):
        self.d.qpos[:], self.d.qvel[:], self.t, self.tseg = s[0].copy(), s[1].copy(), s[2], s[3]
        mujoco.mj_forward(self.m, self.d)

    # ---- MATLAB EvtFunc ----
    DIR = np.array([-1, 1, -1, -1, 1])

    def _events(self):
        qL, dqL = self.liu_state()
        th = qL[2] + qL[3] + qL[4]/2; dth = dqL[2] + dqL[3] + dqL[4]/2
        v = np.array([self.toe_z(1 - self.stance), th - pi, th - pi, dth, th - 1.5*pi])
        if self._seg2 and self.scuff_window > 0:         # scuff test: deepest toe dip inside the window, toe height at its end
            if self.tseg < self.scuff_window: self._dip = max(self._dip, -v[0])
            elif self._scuff_end is None: self._scuff_end = v[0]
        if self.tseg < 1e-3: v[:] = NAN
        if self.tseg < 1e-2 or th < pi: v[3] = NAN
        return v

    def _crossed(self, va, vb):
        hit = []
        for j in range(5):
            a, b = va[j], vb[j]
            if np.isnan(a) or np.isnan(b): continue
            if self.DIR[j] < 0 and a > 0 >= b: hit.append(j)
            if self.DIR[j] > 0 and a < 0 <= b: hit.append(j)
        if 0 in hit and self._seg2 and self.tseg < self.scuff_window:   # scuff test: let the trailing toe through
            hit.remove(0); self._scuffed = True
        return hit

    def _locate(self, s0, j, va, vb):
        """Regula falsi (Illinois) on event j inside the last step, from saved state s0; returns the time offset."""
        lo, hi, flo, fhi = 0.0, self.h, va[j], vb[j]; side = 0
        x = hi
        for _ in range(30):
            x = lo + (hi - lo) * flo / (flo - fhi)
            self._load(s0); self._rk4(x)
            f = self._events()[j]
            if np.isnan(f) or abs(f) < 1e-10 or hi - lo < 1e-9: break
            if (f > 0) == (flo > 0):
                lo, flo = x, f
                if side == -1: fhi /= 2
                side = -1
            else:
                hi, fhi = x, f
                if side == 1: flo /= 2
                side = 1
        return x

    def _segment(self, tleft):
        """Integrate until the first MATLAB event; returns (event index or None, theta history)."""
        self.tseg = 0.0
        ths = []
        v = self._events()
        while self.t < tleft:
            s0 = self._save()
            self._rk4(self.h)
            vb = self._events()
            hit = self._crossed(v, vb)
            if hit:
                best = None
                for j in hit:
                    x = self._locate(s0, j, v, vb)
                    if best is None or x < best[0]: best = (x, j)
                self._load(s0); self._rk4(best[0])
                qL, _ = self.liu_state(); ths.append(qL[2] + qL[3] + qL[4]/2)
                return best[1], ths
            qL, dqL = self.liu_state(); th = qL[2] + qL[3] + qL[4]/2; ths.append(th)
            if self._stall_watch and self._deficit is None:
                dth = dqL[2] + dqL[3] + dqL[4]/2
                if th < pi and self._dth_prev > 0 >= dth:
                    self._deficit = self._y1_deficit()
                self._dth_prev = dth
            v = vb
        return None, ths

    def _y1_deficit(self):
        """Liu's y1 for a backward fall, -sqrt(2 g (l_st - z_hip))/l_st at the stall (as rabbit_core.Walker.step)."""
        toe = self.d.site_xpos[self.toe[self.stance]]; hip = self.d.site_xpos[self.m.site('hip').id]
        lst = np.hypot(hip[0] - toe[0], hip[2] - toe[2]); zv = hip[2] - toe[2]
        return -sqrt(max(2*G*(lst - zv), 0))/lst

    def step(self, P, tmax=5.0, record=False):
        qL, dqL = self.liu_state()
        self.ctl.switch(P, qL)
        self.t = 0.0; self.fz_min, self.mu_req = np.inf, 0.0
        self._stall_watch = False; self._deficit = None; self._dth_prev = 0.0
        self._scuffed = False; self._dip = 0.0; self._scuff_end = None
        th0 = qL[2] + qL[3] + qL[4]/2
        ths = [th0]; y2 = NAN; err = 0; flag = 0
        # segment 1: mid-stance -> touchdown
        ie, th1 = self._segment(tmax); ths += th1
        while ie == 1:   # MSFW first (IC was just before pi): MATLAB restarts the step with a new s0
            qL, _ = self.liu_state(); th = qL[2] + qL[3] + qL[4]/2
            self.ctl.s0 = (th - self.ctl.th0)/self.ctl.thl*1.05
            ths = [th]; ie, th1 = self._segment(tmax); ths += th1
        if ie is None: return self._fail(8, y2, ths, 'seg1_timeout')
        if ie == 2: return self._fail(6, y2, ths, 'seg1_back_through_pi')
        if ie != 0: return self._fail(8, y2, ths, 'seg1_stall' if ie == 3 else 'seg1_overrun')
        sw = 1 - self.stance
        step_len = self.d.site_xpos[self.toe[sw]][0] - self.d.site_xpos[self.toe[self.stance]][0]
        if step_len < 0: return self._fail(4, y2, ths, 'td_foot_behind')
        qLm, _ = self.liu_state()
        y2 = qLm[2] + qLm[5] + qLm[6]/2          # swing-leg angle before the reset map (step_outputs.m)
        self.impact_rigid(); self.ctl.touchdown()
        if y2 > pi: return self._fail(3, y2, ths, 'td_forward')
        if step_len > P[1] + 0.05: flag = 1
        elif step_len < P[1] - 0.05: flag = 2
        # segment 2: touchdown -> next mid-stance (watch for a backward stall, for Liu's y1 deficit on a fall)
        _, dqL = self.liu_state(); self._dth_prev = dqL[2] + dqL[3] + dqL[4]/2; self._stall_watch = True
        self._seg2 = True
        ie, th2 = self._segment(tmax); ths += th2
        self._stall_watch = False; self._seg2 = False
        if self._scuffed and self._scuff_end is not None and self._scuff_end < 0: return self._fail(8, y2, ths, 'seg2_scuff_stuck')
        if ie is None or ie in (0, 2): return self._fail(8, y2, ths, {None: 'seg2_timeout', 0: 'seg2_swing_retouch', 2: 'seg2_back_through_pi'}[ie])
        if ie == 3: return self._fail(4, y2, ths, 'seg2_stall')
        if ie == 4: return self._fail(5, y2, ths, 'seg2_overrun')
        qL, dqL = self.liu_state()
        y1n = dqL[2] + dqL[3] + dqL[4]/2
        out = dict(err=flag, y1=y1n, y2=y2, y3=min(ths), y4=max(ths), t=self.t, fz_min=self.fz_min, mu_req=self.mu_req,
                   scuff_depth=self._dip if self._scuffed else 0.0)
        # segment 3 (MATLAB's check of the next half step on the same gait); state restored to mid-stance
        if self.seg3:
            s_mid = self._save(); st = self.stance; push = self.push; self.push = None   # no push in the check
            ie, _ = self._segment(tmax)
            self._load(s_mid); self.stance = st; self.push = push
            if ie != 0:
                out.update(err=8, seg3_fail=True, fell=True, why='seg3')
        return out

    def _fail(self, err, y2, ths, why=''):
        y1 = self._deficit if (self._deficit is not None) else NAN
        return dict(err=err, why=why, y1=y1, backward=self._deficit is not None, y2=y2, y3=min(ths), y4=max(ths), t=self.t, fell=True, fz_min=self.fz_min, mu_req=self.mu_req,
                    scuff_depth=self._dip if self._scuffed else 0.0)


# Validation (scratchpad portfix/, Dec 1, 2026), against Liu's released MATLAB simulator:
#   900 recorded steps (ece563-rabbit replay): fall/no-fall agreement 898/900 (one miss each way; every
#     agreeing fall has MATLAB's err code; the old port caught 10 of MATLAB's 145 falls), y2 |diff| 95% 1.7e-4 rad, y1 |diff| 95% 2.5e-3 rad/s.
#   jump300 gait sequences chosen by Liu's fmincon: naive 300/300 falls (err 3, same step as MATLAB), Liu 0/300 (MATLAB 300/300,
#     0/300). Per-step y1 |diff| 95% 3.5e-3.
