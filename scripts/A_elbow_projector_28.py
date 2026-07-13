# A_elbow_projector_28.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v28 — Jacobian pseudo-inverse IK with
# tolerance-based orientation hardening
#
# Based on v27 design but replaces the per-frame SLSQP solve with an
# iterative damped pseudo-inverse Jacobian IK update plus null-space
# secondary optimization.
#
# Key design:
#   Secondary objective: minimize Soechting elbow error + human joint
#                        limit penalty + temporal continuity + posture prior
#   Primary task:
#     - EEF position = demo EEF position (always)
#     - EEF orientation is only activated when the current orientation
#       error exceeds the blend-dependent tolerance delta_t
#   Bounds: robot joint limits (hard clip)
#   Warm-start: previous frame solution + delta
#
# When approach_blend=0: orientation tolerance is wide (delta_max)
# When approach_blend=1: the tolerance collapses to zero, so the
#                        primary task becomes full pose tracking.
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


L_UPPER = np.sqrt(0.316**2 + 0.0825**2)
L_FORE = np.sqrt(0.384**2 + 0.0825**2)
L_TOTAL = L_UPPER + L_FORE


HUMAN_LIMITS_DEG = [
    (-50, 130),
    (0, 98),
    (0, 163),
    (-150, -7),
    (10, 163),
    (100, 212),
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]


def _muj2med(v):
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)


def _med2muj(v):
    return np.array([v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Main projector class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:
    """
    Per-frame projector with Jacobian pseudo-inverse IK and a blend-dependent
    orientation tolerance.

    At blend=0: position-only tracking plus a wide orientation dead-zone.
    At blend=1: the orientation tolerance collapses to zero.

    Orientation is enforced through an active-set style rule:
        ||epsilon_R(q)|| <= delta_t
    If the current orientation error is already within tolerance, the primary
    task is position-only. If it exceeds tolerance, the excess orientation
    error is added to the Jacobian IK primary task.
    """

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body: str = "robot0_link2",
        elbow_body: str = "robot0_link4",
        wrist_body: str = "robot0_link6",
        link7_body: str = "robot0_link7",
        tcp_body: str = "gripper0_eef",
        upper_arm_len_m: float = L_UPPER,
        forearm_len_m: float = L_FORE,
        map_fn: Optional[SoechtingMap] = None,
        slsqp_maxiter: int = 100,
        slsqp_ftol: float = 1e-9,
        w_elbow: float = 1.0,
        w_limit: float = 1.0,
        w_posture: float = 0.001,
        w_temporal: float = 0.1,
        ori_tol_max_rad: float = np.deg2rad(180.0),
        ori_tol_hill_beta0: float = 0.55,
        ori_tol_hill_p: float = 8.0,
        ori_tol_release_alpha: float = 0.0,
        w_link7: float = 0.0,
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
        max_iters: int = 50,
        fine_iters: int = 30,
        damping: float = 1e-6,
        step_clip: float = 0.05,
        tcp_tol: float = 1e-6,
        n_warm_starts: int = 0,
        warm_iters: int = 0,
        warm_perturb_std: float = 0.0,
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body = elbow_body
        self.wrist_body = wrist_body
        self.link7_body = link7_body
        self.tcp_body = tcp_body
        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m
        self.map_fn = map_fn or SoechtingMap()

        self.slsqp_maxiter = slsqp_maxiter
        self.slsqp_ftol = slsqp_ftol

        self.w_elbow = w_elbow
        self.w_limit = w_limit
        self.w_posture = w_posture
        self.w_temporal = w_temporal
        self.ori_tol_max_rad = float(ori_tol_max_rad)
        self.ori_tol_hill_beta0 = float(np.clip(ori_tol_hill_beta0, 1e-6, 1.0))
        self.ori_tol_hill_p = float(max(1e-6, ori_tol_hill_p))
        self.ori_tol_release_alpha = float(np.clip(ori_tol_release_alpha, 0.0, 1.0))

        self.max_iters = max_iters if max_iters is not None else slsqp_maxiter
        self.fine_iters = fine_iters
        self.damping = damping
        self.step_clip = step_clip
        self.tcp_tol = tcp_tol

        self._prev_q = None
        self._prev_ref = None

    def bind(self, sim):
        model = sim.model
        data = sim.data
        if hasattr(model, "_model"):
            model = model._model
        if hasattr(data, "_data"):
            data = data._data
        self.model = model
        self.data = data

        self.qpos_adrs = []
        self.dof_adrs = []
        self.robot_lo = []
        self.robot_hi = []
        for jn in self.arm_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.qpos_adrs.append(model.jnt_qposadr[jid])
            self.dof_adrs.append(model.jnt_dofadr[jid])
            self.robot_lo.append(float(model.jnt_range[jid, 0]))
            self.robot_hi.append(float(model.jnt_range[jid, 1]))
        self.qpos_adrs = np.array(self.qpos_adrs)
        self.dof_adrs = np.array(self.dof_adrs)
        self.robot_lo = np.array(self.robot_lo)
        self.robot_hi = np.array(self.robot_hi)

        self.shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.shoulder_body)
        self.elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.elbow_body)
        self.wrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.wrist_body)
        self.link7_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.link7_body)
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.tcp_body)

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

        self._prev_q = None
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

    def _jac_pos(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, self.dof_adrs]

    def _jac_rot(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jr[:, self.dof_adrs]

    def _set_arm_q(self, model, data, q_full, q_arm):
        q_full[self.qpos_adrs] = q_arm
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

    def _secondary_cost(self, model, data, q_full, q_arm, q_ref):
        self._set_arm_q(model, data, q_full, q_arm)

        S = data.xpos[self.shoulder_id].copy()
        E = data.xpos[self.elbow_id].copy()
        W = data.xpos[self.wrist_id].copy()

        cost = 0.0
        E_soech = self._soechting_elbow(S, W)
        if E_soech is not None:
            cost += self.w_elbow * np.sum((E - E_soech) ** 2)

        for i in range(min(6, len(q_arm))):
            lo, hi = self.eff_lo[i], self.eff_hi[i]
            if q_arm[i] < lo:
                cost += self.w_limit * (lo - q_arm[i]) ** 2
            elif q_arm[i] > hi:
                cost += self.w_limit * (q_arm[i] - hi) ** 2

        if self.w_temporal > 0 and self._prev_q is not None:
            cost += self.w_temporal * np.sum((q_arm - self._prev_q) ** 2)

        cost += self.w_posture * np.sum((q_arm - q_ref) ** 2)
        return float(cost)

    def _secondary_grad_fd(self, model, data, q_full, q_arm, q_ref):
        grad = np.zeros_like(q_arm)
        eps = 1e-4
        base = self._secondary_cost(model, data, q_full, q_arm, q_ref)

        for i in range(len(q_arm)):
            step = min(eps, 0.5 * max(self.robot_hi[i] - self.robot_lo[i], eps))

            q_plus = q_arm.copy()
            q_plus[i] = min(q_plus[i] + step, self.robot_hi[i])
            if q_plus[i] != q_arm[i]:
                c_plus = self._secondary_cost(model, data, q_full, q_plus, q_ref)
            else:
                c_plus = base

            q_minus = q_arm.copy()
            q_minus[i] = max(q_minus[i] - step, self.robot_lo[i])
            if q_minus[i] != q_arm[i]:
                c_minus = self._secondary_cost(model, data, q_full, q_minus, q_ref)
            else:
                c_minus = base

            if q_plus[i] != q_arm[i] and q_minus[i] != q_arm[i]:
                grad[i] = (c_plus - c_minus) / (q_plus[i] - q_minus[i])
            elif q_plus[i] != q_arm[i]:
                grad[i] = (c_plus - base) / (q_plus[i] - q_arm[i])
            elif q_minus[i] != q_arm[i]:
                grad[i] = (base - c_minus) / (q_arm[i] - q_minus[i])

        self._set_arm_q(model, data, q_full, q_arm)
        return grad

    def _primary_task_update(self, model, data, q_full, q_arm, tcp_target,
                             R_tcp_demo, ori_tol):
        self._set_arm_q(model, data, q_full, q_arm)

        e_pos = tcp_target - data.xpos[self.tcp_id].copy()
        R_tcp = data.xmat[self.tcp_id].reshape(3, 3).copy()
        e_ori = self._ori_error(R_tcp_demo, R_tcp)
        ori_norm = float(np.linalg.norm(e_ori))

        Jp = self._jac_pos(model, data, self.tcp_id)
        active_ori = ori_norm > max(ori_tol, 1e-12)

        if active_ori:
            Jr = self._jac_rot(model, data, self.tcp_id)
            ori_excess = (1.0 - ori_tol / max(ori_norm, 1e-12)) * e_ori
            J_task = np.vstack([Jp, Jr])
            e_task = np.concatenate([e_pos, ori_excess])
            I_task = np.eye(6)
        else:
            J_task = Jp
            e_task = e_pos
            I_task = np.eye(3)

        JJT = J_task @ J_task.T + self.damping * I_task
        J_pinv = J_task.T @ np.linalg.solve(JJT, I_task)
        dq_primary = J_pinv @ e_task
        dq_primary = np.clip(dq_primary, -self.step_clip, self.step_clip)

        return dq_primary, J_task, J_pinv, e_pos, e_ori, active_ori

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model, data = sim_or_model.model, sim_or_model.data
        if hasattr(model, "_model"):
            model = model._model
        if hasattr(data, "_data"):
            data = data._data

        n = len(self.arm_joint_names)
        I_n = np.eye(n)

        alpha = self._compute_ori_scale(approach_blend)
        raw_ori_tol = self._compute_ori_tolerance(alpha)
        ori_tol = self._smooth_ori_tolerance(raw_ori_tol, alpha)

        q_full = data.qpos.copy()
        if qpos_in is not None:
            q_full[self.qpos_adrs] = qpos_in
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        tcp_target = data.xpos[self.tcp_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref = q_full[self.qpos_adrs].copy()

        if self._prev_q is not None and self._prev_ref is not None:
            qa = self._prev_q + (q_ref - self._prev_ref)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        last_active_ori = False
        last_e_ori = np.zeros(3)
        last_e_pos = np.zeros(3)

        for _ in range(self.max_iters):
            dq_primary, J_task, J_pinv, e_pos, e_ori, active_ori = self._primary_task_update(
                model, data, q_full, qa, tcp_target, R_tcp_demo, ori_tol
            )
            qa_primary = np.clip(qa + dq_primary, self.robot_lo, self.robot_hi)

            self._set_arm_q(model, data, q_full, qa_primary)
            J_task_refined = J_task
            if active_ori:
                Jp = self._jac_pos(model, data, self.tcp_id)
                Jr = self._jac_rot(model, data, self.tcp_id)
                J_task_refined = np.vstack([Jp, Jr])
            else:
                J_task_refined = self._jac_pos(model, data, self.tcp_id)
            JJT = J_task_refined @ J_task_refined.T + self.damping * np.eye(J_task_refined.shape[0])
            J_pinv_refined = J_task_refined.T @ np.linalg.solve(JJT, np.eye(J_task_refined.shape[0]))
            N = I_n - J_pinv_refined @ J_task_refined

            grad = self._secondary_grad_fd(model, data, q_full, qa_primary, q_ref)
            dq_secondary = -(N @ grad)
            dq_norm = np.linalg.norm(dq_secondary)
            if dq_norm > self.step_clip and dq_norm > 1e-12:
                dq_secondary *= self.step_clip / dq_norm

            best_qa = qa_primary
            best_cost = self._secondary_cost(model, data, q_full, qa_primary, q_ref)
            base_tcp_err = float(np.linalg.norm(data.xpos[self.tcp_id] - tcp_target))

            for alpha_ls in (1.0, 0.5, 0.25, 0.125):
                qa_try = np.clip(qa_primary + alpha_ls * dq_secondary,
                                 self.robot_lo, self.robot_hi)
                cost_try = self._secondary_cost(model, data, q_full, qa_try, q_ref)
                tcp_err_try = float(np.linalg.norm(data.xpos[self.tcp_id] - tcp_target))
                e_ori_try = self._ori_error(R_tcp_demo, data.xmat[self.tcp_id].reshape(3, 3))
                ori_err_try = float(np.linalg.norm(e_ori_try))
                if (tcp_err_try <= max(base_tcp_err + 5e-5, 2e-4)
                        and ori_err_try <= max(ori_tol + np.deg2rad(0.5), ori_tol * 1.05 + 1e-9)
                        and cost_try < best_cost):
                    best_qa = qa_try
                    best_cost = cost_try

            qa = best_qa
            last_active_ori = active_ori
            last_e_ori = e_ori
            last_e_pos = e_pos

            self._set_arm_q(model, data, q_full, qa)
            tcp_err_now = float(np.linalg.norm(tcp_target - data.xpos[self.tcp_id]))
            ori_err_now = float(np.linalg.norm(self._ori_error(R_tcp_demo, data.xmat[self.tcp_id].reshape(3, 3))))
            if tcp_err_now < self.tcp_tol and ori_err_now <= ori_tol + 1e-5:
                break

        qa_solver = qa.copy()

        for _ in range(self.fine_iters):
            dq_primary, _, _, e_pos, e_ori, active_ori = self._primary_task_update(
                model, data, q_full, qa, tcp_target, R_tcp_demo, ori_tol
            )
            if np.linalg.norm(e_pos) < self.tcp_tol and np.linalg.norm(e_ori) <= ori_tol + 1e-6:
                break
            dq_fine = np.clip(dq_primary, -0.005, 0.005)
            qa = np.clip(qa + dq_fine, self.robot_lo, self.robot_hi)
            last_active_ori = active_ori
            last_e_ori = e_ori
            last_e_pos = e_pos

        q_full[self.qpos_adrs] = qa
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        S_f = data.xpos[self.shoulder_id].copy()
        E_f = data.xpos[self.elbow_id].copy()
        W_f = data.xpos[self.wrist_id].copy()
        TCP_f = data.xpos[self.tcp_id].copy()
        R_tcp_f = data.xmat[self.tcp_id].reshape(3, 3).copy()

        tcp_err = float(np.linalg.norm(tcp_target - TCP_f))
        e_ori_final = self._ori_error(R_tcp_demo, R_tcp_f)
        ori_err = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)
        ori_tol_deg = float(ori_tol * 180.0 / np.pi)

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP pos err = {tcp_err:.6f} m")

        self._prev_q = qa.copy()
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
            dbg["ori_constraint_mode"] = "tolerance_pinv"
            dbg["ori_tol_hill_beta0"] = float(self.ori_tol_hill_beta0)
            dbg["ori_tol_hill_p"] = float(self.ori_tol_hill_p)
            dbg["ori_tol_release_alpha"] = float(self.ori_tol_release_alpha)
            dbg["ori_task_active"] = bool(last_active_ori)
            dbg["tcp_err_vec_norm"] = float(np.linalg.norm(last_e_pos))
            dbg["ori_err_vec_norm_rad"] = float(np.linalg.norm(last_e_ori))
            dbg["q_solver_arm"] = qa_solver.copy()
            dbg["q_final_arm"] = qa.copy()

        return q_full, dbg