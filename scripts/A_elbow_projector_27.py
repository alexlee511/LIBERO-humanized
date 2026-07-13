# A_elbow_projector_27.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v27 — SLSQP with tolerance-based
# orientation hardening
#
# Based on v25 design but replaces the orientation equality switch
# with a nonlinear inequality constraint:
#     ||epsilon_R(q)|| <= delta_t
# where delta_t shrinks with approach_blend.
#
# Key design:
#   Objective: minimize Soechting elbow error + human joint limit
#              penalty + temporal continuity + posture prior
#   Constraints:
#     - EEF position = demo EEF position (3 equality eqs, always)
#     - EEF orientation error norm <= delta_t(blend) (1 inequality)
#       with alpha_t = hill(beta_t; beta0, p)
#       and delta_t = delta_max * (1 - alpha_t)
#   Bounds: robot joint limits
#   Warm-start: previous frame solution + delta
#
# When approach_blend=0: orientation tolerance is wide (delta_max)
# When approach_blend=1: the tolerance collapses to zero, yielding a
#                         hard orientation constraint through the same
#                         inequality formula
# ──────────────────────────────────────────────────────────────

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
import mujoco
from scipy.optimize import minimize as scipy_minimize


# ═══════════════════════════════════════════════════════════════
#  Soechting regression model
# ═══════════════════════════════════════════════════════════════

@dataclass
class SoechtingMap:
    a0: float = -4.0;  a1: float = 1.10;  a2: float = 0.90
    c0: float = 13.2;  c1: float = 0.86;  c2: float = 0.11

    def __call__(self, r_cm, phi_deg, chi_deg):
        q_eu = self.a0 + self.a1 * r_cm + self.a2 * phi_deg
        q_yu = self.c0 + self.c1 * chi_deg + self.c2 * phi_deg
        return q_eu, q_yu


L_UPPER = np.sqrt(0.316**2 + 0.0825**2)
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)
L_TOTAL = L_UPPER + L_FORE


HUMAN_LIMITS_DEG = [
    (-50,  130),
    (  0,   98),
    (  0,  163),
    (-150,  -7),
    ( 10,  163),
    (100,  212),
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]


def _muj2med(v):  return np.array([-v[1],  v[0], v[2]], dtype=np.float64)
def _med2muj(v):  return np.array([ v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Main projector class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:
    """
    Per-frame SLSQP projector with blend-dependent orientation tolerance.

    At blend=0: position-only constraint plus a moderate orientation bound.
    At blend=1: the orientation tolerance collapses to zero.

    Orientation is enforced through a nonlinear inequality:
        ||epsilon_R(q)|| <= delta_t
    with alpha_t given by a Hill activation over approach_blend so tolerance
    stays wide in early free motion and then shrinks sharply through the
    mid-to-late approach phase.
    """

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body: str = "robot0_link2",
        elbow_body: str    = "robot0_link4",
        wrist_body: str    = "robot0_link6",
        link7_body: str    = "robot0_link7",
        tcp_body: str      = "gripper0_eef",
        upper_arm_len_m: float = L_UPPER,
        forearm_len_m: float   = L_FORE,
        map_fn: Optional[SoechtingMap] = None,
        slsqp_maxiter: int = 100,
        slsqp_ftol: float  = 1e-9,
        w_elbow: float   = 1.0,
        w_limit: float   = 1.0,
        w_posture: float = 0.001,
        w_temporal: float = 0.1,
        ori_tol_max_rad: float = np.deg2rad(180.0),
        ori_tol_hill_beta0: float = 0.55,
        ori_tol_hill_p: float = 8.0,
        ori_tol_release_alpha: float = 0.0,
        w_link7: float   = 0.0,
        w_ori: float = 0.0,
        approach_ori_boost: float = 0.0,
        approach_elbow_damp: float = 1.0,
        approach_link7_boost: float = 0.0,
        approach_j14_restore: float = 0.0,
        approach_posture_boost: float = 0.0,
        link7_j5_boost: float = 0.0,
        link7_j14_damp: float = 0.0,
        link7_j67_scale: float = 0.0,
        temporal_j5_scale: float = 1.0,
        max_iters: int = 50, fine_iters: int = 30, damping: float = 1e-6,
        step_clip: float = 0.05, tcp_tol: float = 1e-6,
        n_warm_starts: int = 0, warm_iters: int = 0,
        warm_perturb_std: float = 0.0,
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

        self.slsqp_maxiter = slsqp_maxiter
        self.slsqp_ftol    = slsqp_ftol

        self.w_elbow   = w_elbow
        self.w_limit   = w_limit
        self.w_posture = w_posture
        self.w_temporal = w_temporal
        self.ori_tol_max_rad = float(ori_tol_max_rad)
        self.ori_tol_hill_beta0 = float(np.clip(ori_tol_hill_beta0, 1e-6, 1.0))
        self.ori_tol_hill_p = float(max(1e-6, ori_tol_hill_p))
        self.ori_tol_release_alpha = float(np.clip(ori_tol_release_alpha, 0.0, 1.0))

        self._prev_q   = None
        self._prev_ref = None

    def bind(self, sim):
        model = sim.model
        data  = sim.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data,  "_data"):  data  = data._data
        self.model = model
        self.data  = data

        self.qpos_adrs = []
        self.dof_adrs  = []
        self.robot_lo  = []
        self.robot_hi  = []
        for jn in self.arm_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.qpos_adrs.append(model.jnt_qposadr[jid])
            self.dof_adrs.append(model.jnt_dofadr[jid])
            self.robot_lo.append(float(model.jnt_range[jid, 0]))
            self.robot_hi.append(float(model.jnt_range[jid, 1]))
        self.qpos_adrs = np.array(self.qpos_adrs)
        self.dof_adrs  = np.array(self.dof_adrs)
        self.robot_lo  = np.array(self.robot_lo)
        self.robot_hi  = np.array(self.robot_hi)

        self.shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.shoulder_body)
        self.elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.elbow_body)
        self.wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.wrist_body)
        self.link7_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.link7_body)
        self.tcp_id      = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.tcp_body)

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

        self._prev_q   = None
        self._prev_ref = None

    def _soechting_elbow(self, S, W):
        v_muj = W - S
        v_med = _muj2med(v_muj)
        r_actual = np.linalg.norm(v_med)
        if r_actual < 1e-8:
            return None
        r_cm = r_actual * (60.0 / L_TOTAL)
        phi = np.arctan2(v_med[1], -v_med[2]) * 180.0 / np.pi
        chi = np.arcsin(np.clip(v_med[0] / r_actual, -1, 1)) * 180.0 / np.pi
        q_eu_d, q_yu_d = self.map_fn(r_cm, phi, chi)
        q_eu = np.deg2rad(q_eu_d)
        q_yu = np.deg2rad(q_yu_d)
        lu_med = np.array([
            np.sin(q_eu) * np.sin(q_yu),
            np.sin(q_eu) * np.cos(q_yu),
            -np.cos(q_eu),
        ])
        return S + L_UPPER * _med2muj(lu_med)

    @staticmethod
    def _ori_error(R_target, R_current):
        R_err = R_target @ R_current.T
        trace = np.clip(R_err.trace(), -1.0, 3.0)
        angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        if angle < 1e-8:
            return np.zeros(3)
        w = np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        w_norm = np.linalg.norm(w)
        if w_norm < 1e-10:
            return np.zeros(3)
        return (angle / w_norm) * w

    def _compute_ori_scale(self, blend):
        b = float(np.clip(blend, 0.0, 1.0))
        beta0 = self.ori_tol_hill_beta0
        power = self.ori_tol_hill_p
        if b <= 0.0:
            return 0.0
        if b >= 1.0:
            return 1.0
        numerator = b ** power
        denominator = numerator + (beta0 ** power)
        if denominator <= 1e-12:
            return 0.0
        return float(numerator / denominator)

    def _compute_ori_tolerance(self, alpha):
        a = float(np.clip(alpha, 0.0, 1.0))
        return self.ori_tol_max_rad * (1.0 - a)

    def _smooth_ori_tolerance(self, raw_tol, alpha):
        return raw_tol

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model, data = sim_or_model.model, sim_or_model.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data,  "_data"):  data  = data._data

        n = len(self.arm_joint_names)
        alpha = self._compute_ori_scale(approach_blend)
        raw_ori_tol = self._compute_ori_tolerance(alpha)
        ori_tol = self._smooth_ori_tolerance(raw_ori_tol, alpha)
        ori_tol_sq = ori_tol * ori_tol

        q_full = data.qpos.copy()
        if qpos_in is not None:
            q_full[self.qpos_adrs] = qpos_in
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        tcp_target = data.xpos[self.tcp_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref      = q_full[self.qpos_adrs].copy()

        if self._prev_q is not None and self._prev_ref is not None:
            q0 = self._prev_q + (q_ref - self._prev_ref)
            q0 = np.clip(q0, self.robot_lo, self.robot_hi)
        else:
            q0 = q_ref.copy()

        def _fk(qa):
            q_full[self.qpos_adrs] = qa
            data.qpos[:] = q_full
            mujoco.mj_fwdPosition(model, data)
            return (data.xpos[self.shoulder_id].copy(),
                    data.xpos[self.elbow_id].copy(),
                    data.xpos[self.wrist_id].copy(),
                    data.xpos[self.tcp_id].copy(),
                    data.xmat[self.tcp_id].reshape(3, 3).copy())

        def _objective(qa):
            S, E, W, TCP, R_tcp = _fk(qa)
            cost = 0.0

            E_soech = self._soechting_elbow(S, W)
            if E_soech is not None:
                cost += self.w_elbow * np.sum((E - E_soech)**2)

            for i in range(min(6, n)):
                lo, hi = self.eff_lo[i], self.eff_hi[i]
                if qa[i] < lo:
                    cost += self.w_limit * (lo - qa[i])**2
                elif qa[i] > hi:
                    cost += self.w_limit * (qa[i] - hi)**2

            if self.w_temporal > 0 and self._prev_q is not None:
                cost += self.w_temporal * np.sum((qa - self._prev_q)**2)

            cost += self.w_posture * np.sum((qa - q_ref)**2)
            return cost

        def _eef_pos_constraint(qa):
            _, _, _, TCP, _ = _fk(qa)
            return TCP - tcp_target

        def _eef_ori_tolerance_constraint(qa):
            _, _, _, _, R_tcp = _fk(qa)
            e_ori = self._ori_error(R_tcp_demo, R_tcp)
            return ori_tol_sq - float(np.dot(e_ori, e_ori))

        constraints = [
            {'type': 'eq', 'fun': _eef_pos_constraint},
            {'type': 'ineq', 'fun': _eef_ori_tolerance_constraint},
        ]

        bounds = list(zip(self.robot_lo, self.robot_hi))

        result = scipy_minimize(
            _objective, q0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': self.slsqp_maxiter, 'ftol': self.slsqp_ftol},
        )

        qa = result.x.copy()

        S_f, E_f, W_f, TCP_f, R_tcp_f = _fk(qa)

        tcp_err = float(np.linalg.norm(tcp_target - TCP_f))
        e_ori_final = self._ori_error(R_tcp_demo, R_tcp_f)
        ori_err = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)
        ori_tol_deg = float(ori_tol * 180.0 / np.pi)

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP pos err = {tcp_err:.6f} m")

        q_full[self.qpos_adrs] = qa
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        E_soech_final = self._soechting_elbow(S_f, W_f)

        dbg = {}
        if return_debug:
            dbg["tcp_err"] = tcp_err
            dbg["ori_err_deg"] = ori_err
            dbg["ori_scale"] = float(alpha)
            dbg["ori_tol_raw_deg"] = float(raw_ori_tol * 180.0 / np.pi)
            dbg["ori_tol_deg"] = ori_tol_deg
            dbg["approach_blend"] = float(approach_blend)
            dbg["elbow_err"] = float(np.linalg.norm(E_soech_final - E_f)) if E_soech_final is not None else 0.0
            dbg["ori_constraint_margin_deg"] = float(max(0.0, ori_tol_deg - ori_err))
            dbg["ori_constraint_mode"] = "tolerance_ineq"
            dbg["ori_tol_hill_beta0"] = float(self.ori_tol_hill_beta0)
            dbg["ori_tol_hill_p"] = float(self.ori_tol_hill_p)
            dbg["ori_tol_release_alpha"] = float(self.ori_tol_release_alpha)

        return q_full, dbg