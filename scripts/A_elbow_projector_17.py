# A_elbow_projector_17.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v17 — v16 + acceleration continuity
# + global trajectory smoothing  (with J5-J7 drift fixes)
#
# Combines:
#   v16  — Soechting Cartesian elbow + link7 soft constraint
#           + J5-preferring link7 gradient mask
#   v15  — Per-frame acceleration continuity gradient (w_accel)
#           + smooth_trajectory() global post-processing
#           (SG filter + min-jerk QP + TCP IK fix)
#
# Includes all four J5-J7 drift fixes from v13/v15:
#   1. w_posture_wrist — stronger posture pull on J5-J7
#   2. per-joint correction clamp (max_corr_deg) in null-space
#   3. w_accel only applies to J1-J4 (mask out J5-J7)
#   4. smooth_trajectory smooths q_human directly (no demo ref)
#
# Key differences from v15:
#   • J5-preferring link7 gradient mask (from v16)
#   • During switch-turning etc., the optimizer prefers J5
#     adjustments → elbow stays closer to Soechting → better EEA/SOAx
# ──────────────────────────────────────────────────────────────

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Optional

import numpy as np
import mujoco


# ═══════════════════════════════════════════════════════════════
#  Soechting regression model
# ═══════════════════════════════════════════════════════════════

@dataclass
class SoechtingMap:
    a0: float = -4.0
    a1: float = 1.10
    a2: float = 0.90
    c0: float = 13.2
    c1: float = 0.86
    c2: float = 0.11

    def __call__(self, r_cm, phi_deg, chi_deg):
        q_eu = self.a0 + self.a1 * r_cm + self.a2 * phi_deg
        q_yu = self.c0 + self.c1 * chi_deg + self.c2 * phi_deg
        return q_eu, q_yu


# ═══════════════════════════════════════════════════════════════
#  Human joint limits
# ═══════════════════════════════════════════════════════════════

HUMAN_LIMITS_DEG = [
    (-50,  130),    # J1
    (  0,  101),    # J2
    (  0,  180),    # J3
    (-150,   0),    # J4
    ( 10,  170),    # J5
    (100,  250),    # J6
]
HUMAN_LIMITS_RAD = [
    (np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG
]


# ═══════════════════════════════════════════════════════════════
#  Arm-length constants
# ═══════════════════════════════════════════════════════════════

L_UPPER = 0.316
L_FORE  = 0.384
L_TOTAL = L_UPPER + L_FORE


# ═══════════════════════════════════════════════════════════════
#  Coordinate helpers
# ═══════════════════════════════════════════════════════════════

def _muj2med(v):
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)

def _med2muj(v):
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Savitzky-Golay helpers
# ═══════════════════════════════════════════════════════════════

def _savgol_coeffs(window_length: int, polyorder: int) -> np.ndarray:
    half = window_length // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(x, polyorder + 1, increasing=True)
    ATA_inv = np.linalg.inv(A.T @ A)
    return (ATA_inv @ A.T)[0]


def _savgol_filter_2d(signal: np.ndarray, window_length: int = 11,
                      polyorder: int = 3) -> np.ndarray:
    T, D = signal.shape
    half = window_length // 2
    coeffs = _savgol_coeffs(window_length, polyorder)
    result = signal.copy()
    for t in range(half, T - half):
        result[t] = coeffs @ signal[t - half : t + half + 1]
    return result


# ═══════════════════════════════════════════════════════════════
#  Min-jerk quadratic solver helpers
# ═══════════════════════════════════════════════════════════════

def _build_jerk_matrix(T: int) -> np.ndarray:
    c = np.array([-1.0, 3.0, -3.0, 1.0])
    block = np.outer(c, c)
    DtD = np.zeros((T, T))
    for i in range(T - 3):
        DtD[i:i+4, i:i+4] += block
    return DtD


# ═══════════════════════════════════════════════════════════════
#  Main class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body: str   = "robot0_link2",
        elbow_body: str      = "robot0_link4",
        wrist_body: str      = "robot0_link6",
        link7_body: str      = "robot0_link7",
        tcp_body: str        = "gripper0_eef",
        upper_arm_len_m: float = 0.316,
        forearm_len_m: float   = 0.384,
        map_fn: Optional[SoechtingMap] = None,
        # ── optimisation ──
        max_iters: int     = 500,
        fine_iters: int    = 300,
        damping: float     = 1e-6,
        step_clip: float   = 0.05,
        # ── weights ──
        w_elbow: float     = 8.0,
        w_link7: float     = 6.0,
        w_limit: float     = 20.0,
        w_table: float     = 15.0,
        w_posture: float   = 0.05,
        w_posture_wrist: float = 2.0,    # FIX1
        w_accel: float     = 3.0,
        max_corr_deg: float = 30.0,      # FIX2
        # ── v16/v17: per-joint preference for link7 gradient ──
        link7_j5_boost: float  = 2.5,
        link7_j14_damp: float  = 0.3,
        link7_j67_scale: float = 1.0,
        # ── constraints ──
        min_elbow_z: Optional[float] = None,
        tcp_tol: float     = 1e-6,
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body    = elbow_body
        self.wrist_body    = wrist_body
        self.link7_body    = link7_body
        self.tcp_body      = tcp_body

        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m
        self.map_fn = map_fn or SoechtingMap()

        self.max_iters  = max_iters
        self.fine_iters = fine_iters
        self.damping    = damping
        self.step_clip  = step_clip

        self.w_elbow   = w_elbow
        self.w_link7   = w_link7
        self.w_limit   = w_limit
        self.w_table   = w_table
        self.w_posture       = w_posture
        self.w_posture_wrist = w_posture_wrist
        self.w_accel         = w_accel
        self.max_corr_rad    = np.deg2rad(max_corr_deg)

        # v16/v17: per-joint weight mask for link7 gradient
        self.link7_joint_pref = np.array([
            link7_j14_damp,
            link7_j14_damp,
            link7_j14_damp,
            link7_j14_damp,
            link7_j5_boost,     # J5 ← prefer wrist-bend
            link7_j67_scale,
            link7_j67_scale,
        ])

        self.min_elbow_z = min_elbow_z
        self.tcp_tol     = tcp_tol

        self._prev_q   = None
        self._prev_ref = None
        self._prev_q2  = None

    # ──────────────────────────────────────────────────────
    #  bind
    # ──────────────────────────────────────────────────────

    def bind(self, sim):
        model = sim.model
        data  = sim.data
        if hasattr(model, "_model"):
            model = model._model
        if hasattr(data, "_data"):
            data = data._data
        self.model = model
        self.data  = data

        self.qpos_adrs = []
        self.dof_adrs  = []
        self.robot_lo  = []
        self.robot_hi  = []

        for jn in self.arm_joint_names:
            jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.qpos_adrs.append(model.jnt_qposadr[jid])
            self.dof_adrs.append(model.jnt_dofadr[jid])
            self.robot_lo.append(float(model.jnt_range[jid, 0]))
            self.robot_hi.append(float(model.jnt_range[jid, 1]))

        self.qpos_adrs = np.array(self.qpos_adrs)
        self.dof_adrs  = np.array(self.dof_adrs)
        self.robot_lo  = np.array(self.robot_lo)
        self.robot_hi  = np.array(self.robot_hi)

        self.shoulder_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.shoulder_body)
        self.elbow_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.elbow_body)
        self.wrist_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.wrist_body)
        self.link7_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.link7_body)
        self.tcp_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.tcp_body)

        n = len(self.arm_joint_names)
        self.eff_lo = np.empty(n)
        self.eff_hi = np.empty(n)
        for i in range(min(6, n)):
            h_lo, h_hi = HUMAN_LIMITS_RAD[i]
            self.eff_lo[i] = max(h_lo, self.robot_lo[i])
            self.eff_hi[i] = min(h_hi, self.robot_hi[i])
        if n > 6:
            self.eff_lo[6] = self.robot_lo[6]
            self.eff_hi[6] = self.robot_hi[6]

        if self.min_elbow_z is None:
            self._detect_table_height(model, data)

        self._prev_q   = None
        self._prev_ref = None
        self._prev_q2  = None

    # ──────────────────────────────────────────────────────

    def _detect_table_height(self, model, data):
        mujoco.mj_forward(model, data)
        for name in ["table", "table_visual", "counter", "main_table"]:
            bid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self.min_elbow_z = float(data.xpos[bid][2]) + 0.05
                return
        self.min_elbow_z = 0.85

    # ══════════════════════════════════════════════════════
    #  Soechting model
    # ══════════════════════════════════════════════════════

    def _soechting_elbow(self, S, W):
        v_muj = W - S
        v_med = _muj2med(v_muj)

        r_actual = np.linalg.norm(v_med)
        if r_actual < 1e-8:
            return None

        r_cm = r_actual * (60.0 / L_TOTAL)

        phi = np.arctan2(v_med[1], -v_med[2]) * 180.0 / np.pi
        chi = np.arcsin(
            np.clip(v_med[0] / r_actual, -1, 1)) * 180.0 / np.pi

        q_eu_d, q_yu_d = self.map_fn(r_cm, phi, chi)
        q_eu = np.deg2rad(q_eu_d)
        q_yu = np.deg2rad(q_yu_d)

        lu_med = np.array([
            np.sin(q_eu) * np.sin(q_yu),
            np.sin(q_eu) * np.cos(q_yu),
            -np.cos(q_eu),
        ])
        lu_muj = _med2muj(lu_med)
        E_pred = S + L_UPPER * lu_muj

        return E_pred

    # ══════════════════════════════════════════════════════
    #  Jacobian helper
    # ══════════════════════════════════════════════════════

    def _jac_pos(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, self.dof_adrs]

    # ══════════════════════════════════════════════════════
    #  Limit barrier gradient
    # ══════════════════════════════════════════════════════

    def _limit_grad(self, q_arm):
        n = len(q_arm)
        g = np.zeros(n)
        margin = np.deg2rad(5.0)

        for i in range(min(6, n)):
            lo = self.eff_lo[i]
            hi = self.eff_hi[i]

            if q_arm[i] < lo:
                d = lo - q_arm[i]
                g[i] = d + 3.0 * d * d
            elif q_arm[i] > hi:
                d = q_arm[i] - hi
                g[i] = -(d + 3.0 * d * d)
            elif q_arm[i] < lo + margin:
                g[i] = (lo + margin - q_arm[i]) * 0.5
            elif q_arm[i] > hi - margin:
                g[i] = -(q_arm[i] - (hi - margin)) * 0.5

        return g

    # ══════════════════════════════════════════════════════
    #  project  —  main entry point
    # ══════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True):
        """
        v17 = v16 (J5-preferring link7) + accel continuity + drift fixes.
        """

        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model = sim_or_model.model
            data  = sim_or_model.data
        if hasattr(model, "_model"):
            model = model._model
        if hasattr(data, "_data"):
            data = data._data

        n = len(self.arm_joint_names)
        I_n = np.eye(n)
        I_3 = np.eye(3)

        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in

        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        tcp_target  = data.xpos[self.tcp_id].copy()
        W7_demo     = data.xpos[self.link7_id].copy()
        W6_demo     = data.xpos[self.wrist_id].copy()
        E_demo      = data.xpos[self.elbow_id].copy()

        q_ref = q[self.qpos_adrs].copy()

        # ─── starting point: delta-tracking warm-start ───
        if self._prev_q is not None and self._prev_ref is not None:
            delta_demo = q_ref - self._prev_ref
            qa = self._prev_q + delta_demo
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        # ─── Velocity prediction for acceleration continuity ───
        has_accel = (self._prev_q is not None and self._prev_q2 is not None)
        if has_accel:
            q_vel_pred = 2.0 * self._prev_q - self._prev_q2

        E_soech_last = None

        # ═════════ Phase 1: Null-space optimisation ═════════
        for it in range(self.max_iters):

            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_forward(model, data)

            tcp_pos = data.xpos[self.tcp_id].copy()
            S       = data.xpos[self.shoulder_id].copy()
            E       = data.xpos[self.elbow_id].copy()
            W6      = data.xpos[self.wrist_id].copy()
            W7      = data.xpos[self.link7_id].copy()

            e_tcp = tcp_target - tcp_pos

            E_soech = self._soechting_elbow(S, W6)

            grad = np.zeros(n)

            if E_soech is not None:
                E_soech_last = E_soech.copy()

                if self.min_elbow_z is not None:
                    E_soech[2] = max(E_soech[2], self.min_elbow_z)

                J_elbow = self._jac_pos(model, data, self.elbow_id)
                e_elbow = E_soech - E
                grad += self.w_elbow * (J_elbow.T @ e_elbow)

            # ── v16/v17: link7 soft constraint with J5-preferring mask ──
            J_link7 = self._jac_pos(model, data, self.link7_id)
            e_link7 = W7_demo - W7
            raw_link7_grad = J_link7.T @ e_link7
            grad += self.w_link7 * (self.link7_joint_pref * raw_link7_grad)

            # ── Elbow above table ──
            if self.min_elbow_z is not None and E[2] < self.min_elbow_z:
                J_elb = self._jac_pos(model, data, self.elbow_id)
                e_z   = np.array([0.0, 0.0,
                                  self.min_elbow_z - E[2]])
                grad += self.w_table * (J_elb.T @ e_z)

            # ── HJL ──
            grad += self.w_limit * self._limit_grad(qa)

            # ── posture prior (FIX1: strong J5-J7) ──
            posture_err = q_ref - qa
            posture_w = np.full(n, self.w_posture)
            posture_w[4:] = self.w_posture_wrist
            grad += posture_w * posture_err

            # ── acceleration continuity (J1-J4 only, FIX3) ──
            if has_accel:
                accel_grad = self.w_accel * (q_vel_pred - qa)
                accel_grad[4:] = 0.0
                grad += accel_grad

            # ── TCP null-space projection ──
            J_tcp = self._jac_pos(model, data, self.tcp_id)

            JJT    = J_tcp @ J_tcp.T + self.damping * I_3
            J_pinv = J_tcp.T @ np.linalg.solve(JJT, I_3)
            N      = I_n - J_pinv @ J_tcp

            dq = J_pinv @ e_tcp + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)

            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

            # FIX2: per-joint correction clamp
            qa = np.clip(qa,
                         q_ref - self.max_corr_rad,
                         q_ref + self.max_corr_rad)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Phase 2: Ultra-precise TCP correction ═════════
        for it in range(self.fine_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_forward(model, data)

            e = tcp_target - data.xpos[self.tcp_id]
            if np.linalg.norm(e) < self.tcp_tol:
                break

            J   = self._jac_pos(model, data, self.tcp_id)
            JJT = J @ J.T + self.damping * I_3
            dq  = J.T @ np.linalg.solve(JJT, e)
            dq  = np.clip(dq, -0.005, 0.005)

            qa += dq
            qa  = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ finalise ═════════
        q[self.qpos_adrs] = qa
        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        final_tcp   = data.xpos[self.tcp_id].copy()
        tcp_err     = float(np.linalg.norm(tcp_target - final_tcp))

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP err = {tcp_err:.6f} m  (frame residual)")

        # ─── update history ───
        self._prev_q2  = self._prev_q.copy() if self._prev_q is not None else None
        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        # ─── debug dictionary ───
        dbg = {}
        if return_debug:
            E_final  = data.xpos[self.elbow_id].copy()
            W6_final = data.xpos[self.wrist_id].copy()
            W7_final = data.xpos[self.link7_id].copy()

            dbg["tcp_err"]    = tcp_err
            dbg["link7_err"]  = float(np.linalg.norm(W7_demo - W7_final))
            dbg["wrist_err"]  = float(np.linalg.norm(W6_demo - W6_final))

            if E_soech_last is not None:
                dbg["elbow_err"] = float(
                    np.linalg.norm(E_soech_last - E_final))
            else:
                dbg["elbow_err"] = 0.0

        return q, dbg

    # ══════════════════════════════════════════════════════
    #  smooth_trajectory  —  global jerk minimisation
    # ══════════════════════════════════════════════════════

    def smooth_trajectory(
        self,
        q_human: np.ndarray,
        q_demo:  np.ndarray,        # unused, kept for API compat
        tcp_targets: np.ndarray,
        *,
        sg_window: int   = 11,
        sg_order:  int   = 3,
        lam: float       = 5.0,
        n_rounds: int    = 2,
        settle_frames: int = 5,
        tcp_fix_iters: int = 200,
        tcp_fix_tol: float = 1e-6,
    ) -> np.ndarray:
        """
        Global trajectory smoothing — smooths q_human directly.
        No reference to q_demo.
        """
        T = min(len(q_human), len(q_demo), len(tcp_targets))
        n = q_human.shape[1]

        # ─── Step 1: Savitzky-Golay directly on q_human ───
        q_smooth = _savgol_filter_2d(q_human[:T].copy(), sg_window, sg_order)
        q_smooth = np.clip(q_smooth, self.robot_lo, self.robot_hi)

        lock = min(settle_frames + 3, T)
        q_smooth[:lock] = q_human[:lock]

        # ─── Step 2: Min-jerk QP solve per joint ───
        DtD = _build_jerk_matrix(T)

        for rnd in range(n_rounds):
            big = 1e4 * max(lam, 1.0)
            A = DtD + lam * np.eye(T)

            for s in range(lock):
                A[s, s] += big

            q_opt = np.zeros((T, n))
            for j in range(n):
                b = lam * q_smooth[:, j].copy()
                for s in range(lock):
                    b[s] += big * q_smooth[s, j]
                q_opt[:, j] = np.linalg.solve(A, b)

            q_opt = np.clip(q_opt, self.robot_lo, self.robot_hi)

            for t in range(T):
                q_opt[t] = self._fix_tcp_one(
                    q_opt[t], tcp_targets[t],
                    max_iters=tcp_fix_iters, tol=tcp_fix_tol)

            q_smooth = q_opt.copy()

        return q_opt

    # ══════════════════════════════════════════════════════
    #  _fix_tcp_one
    # ══════════════════════════════════════════════════════

    def _fix_tcp_one(self, q_arm, tcp_target, max_iters=200, tol=1e-6):
        model, data = self.model, self.data
        qa = q_arm.copy()
        I3 = np.eye(3)

        for _ in range(max_iters):
            data.qpos[:] = 0.0
            data.qpos[:7] = qa[:7]
            mujoco.mj_forward(model, data)

            e = tcp_target - data.xpos[self.tcp_id]
            if np.linalg.norm(e) < tol:
                break

            J = self._jac_pos(model, data, self.tcp_id)
            JJT = J @ J.T + self.damping * I3
            dq = J.T @ np.linalg.solve(JJT, e)
            dq = np.clip(dq, -0.005, 0.005)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        return qa
