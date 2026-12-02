"""Planar RABBIT in MuJoCo + Liu et al. 2019 walking controller (ported from pczhao/TA_GaitDesign MATLAB, not executed).

Ported pieces (file in the repo -> function here):
  Utils/BezierTools/FindBezTraj.m      -> GaitLib.find (bilinear interpolation on the 0.02 grid, None if a corner is missing)
  Utils/BezierTools/EvalBezier.m       -> bez
  Step1.../th0_fit.m, th_len_fit.m     -> th0_fit, th_len_fit
  Utils/BezierTools/Midstance_y2traj.m -> GaitLib.midstance_guess (nearest y_mid row on q)
  Step2.../Sim_RABBIT_walking.m        -> Controller (FindRefTraj + PD_controller incl. smooth blend, offset, saturation)
                                          and the step logic / error codes in Walker.step
Liu coordinates: qL = [x_hip, z_hip, torso, st_hip, st_knee, sw_hip, sw_knee]; stance angle th = qL2+qL3+qL4/2 (pi = mid-stance).

Two plants share the controller:
  mode='mujoco' : native MuJoCo soft contact (point-foot spheres, mu=1), physical legs, stance relabelled at touchdown.
  mode='rigid'  : Liu's rigid hybrid model: stance toe pinned (x,z), M(q) and bias from MuJoCo, plastic impact map + leg swap.
"""
import numpy as np, mujoco, os, scipy.io as sio
from math import comb, pi, sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('TA_REPO', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'third_party', 'TA_GaitDesign'))
L_FEM = L_TIB = 0.4
G = 9.8
PERM_L = np.array([0, 1, 2, 5, 6, 3, 4])   # MuJoCo order <-> Liu order when the LEFT leg is stance (self-inverse)


def th0_fit(k1, k2):
    t2, t3 = k1**2, k2**2
    return (k1*3.421451707994953e-1 - k2*1.219938617945115 + t2*1.038250278012076e-1 + t3*2.567670747132634
            - k1*k2*1.240232578074834 - k1*t2*1.407039770136385e-1 - k1*t3*6.355769764081026e-1
            + k2*t2*7.052348092634425e-1 - k2*t3*1.115536307776091 + 3.079520270375932)


def th_len_fit(k1, k2):
    t2, t3 = k1**2, k2**2
    return (k1*1.749146293824398e-1 + k2*1.557552710853198 - t2*2.410468959254218e-1 - t3*1.077702524894385
            + k1*k2*1.368411408995902e-1 + k1*t2*1.328370129318179e-1 + k1*t3*8.722821167017645e-1
            - k2*t2*3.805122970495259e-1 + k2*t3*4.179659754229099e-1 - 6.045609844013482e-2)


_C5 = np.array([comb(5, i) for i in range(6)], float); _C4 = np.array([comb(4, i) for i in range(5)], float)
_I6 = np.arange(6); _I5 = np.arange(5)
def bez(B, s):
    """EvalBezier for degree-5 Bezier: B (6, n) control points; returns x, dx/ds."""
    b = _C5 * s**_I6 * (1-s)**(5-_I6)
    db = 5 * _C4 * s**_I5 * (1-s)**(4-_I5)
    return b @ B, db @ np.diff(B, axis=0)


class GaitLib:
    def __init__(self):
        d = sio.loadmat(os.path.join(REPO, 'Step1.Gait_Library/GeneratedData/Bez_fit_res_all.mat'), squeeze_me=True)
        P, B = d['P_map'], d['Bez_map_theta']
        _, ia = np.unique(P, axis=0, return_index=True)          # MATLAB unique(...,'rows') keeps first occurrence
        self.P, self.B = P[ia], B[ia]
        self.idx = {(int(round(p[0]/0.02)), int(round(p[1]/0.02))): i for i, p in enumerate(self.P)}
        y = sio.loadmat(os.path.join(REPO, 'Utils/BezierTools/y_mid.mat'), squeeze_me=True)
        self.y_mid, self.K_map = y['y_mid'], y['K_map']
        self._cache = {}

    def find(self, p1, p2):
        key = (round(p1, 6), round(p2, 6))
        if key in self._cache: return self._cache[key]
        if abs(p1 % 0.02) < 1e-12: p1 += 1e-4
        if abs(p2 % 0.02) < 1e-12: p2 += 1e-4
        i1, i2 = int(np.floor(p1/0.02 + 1e-9)), int(np.floor(p2/0.02 + 1e-9))
        corners = [(i1, i2), (i1+1, i2), (i1, i2+1), (i1+1, i2+1)]
        if any(c not in self.idx for c in corners):
            self._cache[key] = None; return None
        a = p1/0.02 - i1; b = p2/0.02 - i2
        w = [(1-a)*(1-b), a*(1-b), (1-a)*b, a*b]
        ii = [self.idx[c] for c in corners]
        Bz = sum(wk * self.B[k] for wk, k in zip(w, ii))
        ptime = sum(wk * self.P[k, 2] for wk, k in zip(w, ii))
        thl = sum(wk * self.P[k, 3] for wk, k in zip(w, ii))
        out = (Bz, ptime, thl); self._cache[key] = out
        return out

    def valid(self, p1, p2):
        return self.find(p1, p2) is not None

    def midstance_guess(self, q5):
        order = np.argsort(np.abs(self.y_mid[:, :5] - q5).sum(1), kind='stable')
        for j in order:
            k = self.K_map[j, :2]
            g = self.find(k[0], k[1])
            if g is not None: return g, k
        raise RuntimeError('no gait')


KP = 500*np.array([10., 1, 10, 1]); KD = 0.5*np.array([100., 10, 100, 10])


class Controller:
    """FindRefTraj + PD_controller of Sim_RABBIT_walking.m (motor units, gear 50, |u|<=30)."""
    def __init__(self, lib, kp_scale=1.0, kd_scale=1.0, umax=30.0):
        self.lib = lib; self.umax = umax
        self.kp, self.kd = KP*kp_scale, KD*kd_scale

    def switch(self, P, qL, first=True):
        """Called at mid-stance with the new gait parameter P (as at the start of Sim_RABBIT_walking)."""
        g = self.lib.find(*P)
        if g is None: raise ValueError('P outside gait library')
        self.Bz, self.ptime, _ = g
        self.th0, self.thl = th0_fit(*P), th_len_fit(*P)
        (self.Bm, _, _), km = self.lib.midstance_guess(qL[2:7])
        self.th0_m, self.thl_m = th0_fit(*km), th_len_fit(*km)
        th = qL[2] + qL[3] + qL[4]/2
        self.s0 = (th - self.th0)/self.thl*1.05
        self.smooth = True
        self.P = P

    def touchdown(self):
        self.smooth = False

    def torque(self, qL, dqL, F):
        th = qL[2] + qL[3] + qL[4]/2
        s = min(max((th - self.th0)/self.thl*1.1, 0.0), 1.0)
        qd, dqd = bez(self.Bz, s); dqd = dqd/self.ptime
        if s == 1.0 or s == 0.0: dqd = 0*dqd
        if self.smooth and th >= pi:
            sm = min(max((th - self.th0_m)/self.thl_m*1.1, 0.0), 1.0)
            qdm, _ = bez(self.Bm, sm)
            beta = 2*(sm - 0.5) if self.thl > self.thl_m else (s - self.s0)/(1 - self.s0)
            beta = min(max(beta, 0.0), 1.0)
            qd = qd*beta + (1-beta)*qdm
        u = -self.kp*(qL[3:] - qd[1:]) - self.kd*(dqL[3:] - dqd[1:]) + F[3:]/100.0
        return 50.0*np.clip(u, -self.umax, self.umax)


class Walker:
    """One walking robot. step(P) runs mid-stance i -> mid-stance i+1 (or a fall) and returns Liu's outputs."""
    # Liu's PD gains are kept exactly in 'rigid' mode. With unilateral soft contact they make the stance toe pull on the
    # ground (the rigid model needs Fz<0 on 2-13% of samples), so 'mujoco' mode uses Kp x0.1, Kd x0.3 and |tau| <= 200 Nm (documented change).
    GAINS = {'rigid': (1.0, 1.0, 30.0), 'mujoco': (0.1, 0.3, 4.0)}

    def __init__(self, mode='mujoco', torso_mass_scale=1.0, lib=None, dt_rigid=5e-4):
        self.mode = mode
        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, 'rabbit.xml'))
        self.m0 = mujoco.MjModel.from_xml_path(os.path.join(HERE, 'rabbit.xml'))   # nominal model for the controller
        bt = self.m.body('torso').id
        self.m.body_mass[bt] *= torso_mass_scale; self.m.body_inertia[bt] *= torso_mass_scale
        self.d = mujoco.MjData(self.m); self.d0 = mujoco.MjData(self.m0)
        self.lib = lib or GaitLib(); self.ctl = Controller(self.lib, *self.GAINS[mode])
        self.toe = [self.m.site('right_toe').id, self.m.site('left_toe').id]
        self.torso = bt
        self.stance = 0          # 0 = right (MuJoCo-order == Liu-order), 1 = left
        self.dt_rigid = dt_rigid
        self.push = None         # (t_start, duration, Fx) in step-local time
        self.t = 0.0

    # ---------- coordinate maps ----------
    def to_liu(self, v):
        return v if self.stance == 0 else v[PERM_L]

    def from_liu(self, v):
        return v if self.stance == 0 else v[PERM_L]

    def liu_state(self):
        return self.to_liu(self.d.qpos.copy()), self.to_liu(self.d.qvel.copy())

    def nominal_F(self, q, dq):
        self.d0.qpos[:] = q; self.d0.qvel[:] = dq
        mujoco.mj_forward(self.m0, self.d0)
        return -self.d0.qfrc_bias.copy()

    def reset_from_liu(self, qL, dqL, stance=0, toe_xz=(0.0, 0.0)):
        """Place the robot with Liu state; base is the hip, rigid stance toe at toe_xz."""
        self.stance = stance
        q = self.from_liu(np.array(qL, float)); dq = self.from_liu(np.array(dqL, float))
        self.d.qpos[:] = q; self.d.qvel[:] = dq; self.d.time = 0
        mujoco.mj_forward(self.m, self.d)
        st = self.d.site_xpos[self.toe[stance]]
        self.d.qpos[0] += toe_xz[0] - st[0]; self.d.qpos[1] += toe_xz[1] - st[2]
        if self.mode == 'mujoco':
            self.d.qpos[1] += 0.004    # sphere radius 5 mm, start barely in contact
        mujoco.mj_forward(self.m, self.d)

    def reset_gait(self, P):
        """Liu's default IC: Bezier of gait P at s=0.5, hip from Joint2Hip."""
        Bz, ptime, _ = self.lib.find(*P)
        q5, dq5 = bez(Bz, 0.5); dq5 = dq5/ptime
        t2, t3 = q5[0] + q5[1], q5[0] + q5[1] + q5[2]
        p_hip = np.array([-L_FEM*np.sin(t2) - L_TIB*np.sin(t3), -L_FEM*np.cos(t2) - L_TIB*np.cos(t3)])
        v_hip = np.array([-dq5[0]*(L_FEM*np.cos(t2) + L_TIB*np.cos(t3)) - dq5[1]*(L_FEM*np.cos(t2) + L_TIB*np.cos(t3)) - L_TIB*dq5[2]*np.cos(t3),
                          dq5[0]*(L_FEM*np.sin(t2) + L_TIB*np.sin(t3)) + dq5[1]*(L_FEM*np.sin(t2) + L_TIB*np.sin(t3)) + L_TIB*dq5[2]*np.sin(t3)])
        self.reset_from_liu(np.r_[p_hip, q5], np.r_[v_hip, dq5])

    # ---------- plant integration ----------
    def toe_z(self, leg):
        return self.d.site_xpos[self.toe[leg]][2]

    def _rigid_acc(self, q, dq, tauL):
        d = self.d
        d.qpos[:] = q; d.qvel[:] = dq
        mujoco.mj_forward(self.m, d)
        M = np.zeros((7, 7)); mujoco.mj_fullM(self.m, M, d.qM)
        J = np.zeros((3, 7)); mujoco.mj_jacSite(self.m, d, J, None, self.toe[self.stance])
        J = J[[0, 2]]
        Jd = np.zeros((3, 7))
        mujoco.mj_jacDot(self.m, d, Jd, None, d.site_xpos[self.toe[self.stance]], self.m.site_bodyid[self.toe[self.stance]])
        Jd = Jd[[0, 2]]
        f = -d.qfrc_bias + np.r_[np.zeros(3), self.from_liu(np.r_[0, 0, 0, tauL])[3:]] + self.ext_force(q)
        K = np.block([[M, -J.T], [J, np.zeros((2, 2))]])
        sol = np.linalg.solve(K, np.r_[f, -Jd @ dq])
        self._lam = sol[7:]
        return sol[:7]

    def ext_force(self, q):
        if self.push is None: return np.zeros(7)
        t0, dur, Fx = self.push
        if not (t0 <= self.t < t0 + dur): return np.zeros(7)
        g = np.zeros(7); g[0] = Fx          # horizontal force at the hip (= base x)
        return g

    def impact_rigid(self):
        """Plastic impact at the swing toe, then swap legs (Liu's ResetMap)."""
        d = self.d; new = 1 - self.stance
        mujoco.mj_forward(self.m, d)
        M = np.zeros((7, 7)); mujoco.mj_fullM(self.m, M, d.qM)
        J = np.zeros((3, 7)); mujoco.mj_jacSite(self.m, d, J, None, self.toe[new]); J = J[[0, 2]]
        K = np.block([[M, -J.T], [J, np.zeros((2, 2))]])
        sol = np.linalg.solve(K, np.r_[M @ d.qvel, 0, 0])
        d.qvel[:] = sol[:7]
        self.stance = new

    def advance(self, tauL, h):
        """Advance the plant by h seconds with Liu-order joint torques tauL (4,) held."""
        if self.mode == 'mujoco':
            d = self.d
            n = max(1, int(round(h/self.m.opt.timestep)))
            for _ in range(n):
                d.ctrl[:] = self.from_liu(np.r_[0, 0, 0, tauL])[3:]
                d.xfrc_applied[self.torso] = 0
                if self.push is not None:
                    t0, dur, Fx = self.push
                    if t0 <= self.t < t0 + dur: d.xfrc_applied[self.torso, 0] = Fx
                mujoco.mj_step(self.m, d)
                self.t += self.m.opt.timestep
        else:   # RK4 on the pinned-stance dynamics
            q, dq = self.d.qpos.copy(), self.d.qvel.copy()
            k1v = self._rigid_acc(q, dq, tauL); k1q = dq
            fx, fz = self._lam
            self.fz_min = min(self.fz_min, fz)
            if fz > 1e-6: self.mu_req = max(self.mu_req, abs(fx)/fz)
            else: self.mu_req = np.inf
            k2v = self._rigid_acc(q + h/2*k1q, dq + h/2*k1v, tauL); k2q = dq + h/2*k1v
            k3v = self._rigid_acc(q + h/2*k2q, dq + h/2*k2v, tauL); k3q = dq + h/2*k2v
            k4v = self._rigid_acc(q + h*k3q, dq + h*k3v, tauL); k4q = dq + h*k3v
            self.d.qpos[:] = q + h/6*(k1q + 2*k2q + 2*k3q + k4q)
            self.d.qvel[:] = dq + h/6*(k1v + 2*k2v + 2*k3v + k4v)
            mujoco.mj_forward(self.m, self.d)
            self.t += h

    # ---------- one step: mid-stance i -> mid-stance i+1 ----------
    def step(self, P, tmax=3.0, record=False):
        """Returns dict with Liu's outputs y1(i+1), y2(i), y3(i), y4(i), err code, and traj if record.
        err: 0 ok, 1/2 step length off by >5 cm (flag only, as Liu), 3 new stance past vertical at TD (fall fwd),
             4 fall backward (y1 deficit) or swing foot behind at TD, 5 fall forward (th>3pi/2 or hip low), 7 timeout."""
        qL, dqL = self.liu_state()
        self.ctl.switch(P, qL)
        self.t = 0.0
        self.fz_min, self.mu_req = np.inf, 0.0
        h = self.m.opt.timestep if self.mode == 'mujoco' else self.dt_rigid   # control every physics step
        th_prev = qL[2] + qL[3] + qL[4]/2
        dth_prev = dqL[2] + dqL[3] + dqL[4]/2
        td = False; y2 = 2*pi; ths = [th_prev]; err = 0; traj = []
        hipz_min = 1e9
        while self.t < tmax:
            qL, dqL = self.liu_state()
            F = self.nominal_F(qL, dqL)
            tau = self.ctl.torque(qL, dqL, F)
            self.advance(tau, h)
            qL, dqL = self.liu_state()
            th = qL[2] + qL[3] + qL[4]/2; dth = dqL[2] + dqL[3] + dqL[4]/2
            if record: traj.append((self.t, self.d.qpos.copy(), self.stance, td))
            hipz = self.d.qpos[1]; hipz_min = min(hipz_min, hipz)
            sw = 1 - self.stance
            # touchdown: swing toe crosses ground going down (after 50 ms, like Liu's t<1e-3/1e-2 guards)
            if not td and self.t > 0.05 and self.toe_z(sw) <= (0.005 if self.mode == 'mujoco' else 0.0) and self.d.qvel is not None:
                toe_sw = self.d.site_xpos[self.toe[sw]].copy(); toe_st = self.d.site_xpos[self.toe[self.stance]].copy()
                step_len = toe_sw[0] - toe_st[0]
                if step_len < 0:
                    err = 4; break
                if self.mode == 'rigid': self.impact_rigid()
                else: self.stance = sw
                self.ctl.touchdown(); td = True
                qL, dqL = self.liu_state()
                th = qL[2] + qL[3] + qL[4]/2; dth = dqL[2] + dqL[3] + dqL[4]/2
                y2 = th                         # phi(tau^-) = theta(tau^+)
                if th > pi: err = 3; break
                if step_len > P[1] + 0.05: err = 1
                elif step_len < P[1] - 0.05: err = 2
                ths.append(th); th_prev, dth_prev = th, dth
                continue
            ths.append(th)
            if hipz < 0.35 or th > 1.5*pi or th < 0.5*pi:
                err = 5; break
            if td and th < pi and dth_prev > 0 >= dth:      # stopped before mid-stance: falls backward
                err = 4; break
            if td and th_prev < pi <= th:                    # next mid-stance reached
                a = (pi - th_prev)/(th - th_prev) if th != th_prev else 1.0
                y1n = (dth_prev + a*(dth - dth_prev))
                return dict(err=err, y1=y1n, y2=y2, y3=min(ths), y4=max(ths), t=self.t, traj=traj, fz_min=self.fz_min, mu_req=self.mu_req)
            th_prev, dth_prev = th, dth
        else:
            err = 7
        # failure: Liu's y1 deficit -sqrt(2 g (l_st - z_hip))/l_st at the stop, else large negative
        if err == 4:
            toe = self.d.site_xpos[self.toe[self.stance]]; hip = self.d.site_xpos[self.m.site('hip').id]
            lst = np.hypot(hip[0]-toe[0], hip[2]-toe[2]); zv = hip[2]-toe[2]
            y1n = -sqrt(max(2*G*(lst - zv), 0))/lst
        else:
            y1n = np.nan
        return dict(err=err if err else 7, y1=y1n, y2=y2, y3=min(ths), y4=max(ths), t=self.t, traj=traj, fell=True, fz_min=self.fz_min, mu_req=self.mu_req)

    def to_midstance(self, P, tmax=2.0):
        """From the default IC, walk with gait P until the first mid-stance after a touchdown (warm-up)."""
        out = self.step(P, tmax=tmax)
        return out
