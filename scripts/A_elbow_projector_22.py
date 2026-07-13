# A_elbow_projector_22.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v22 — Position-only null-space IK
#
# Strong TCP position constraint (must-match).
# NO TCP orientation constraint → 4 DOF available for humanization.
#
# Uses Jacobian IK + null-space redundancy resolution per frame:
#   Primary task: EEF position = demo EEF position
#   Null-space task: minimize Soechting elbow error + soft human-limit
#                    gradients + temporal continuity + posture prior
#   Bounds: robot joint limits (hard clip)
#   Warm-start: previous frame solution + delta
#
# Human joint limits are used as soft gradients.
# No blend mechanism.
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
    a0: float = -4.0;  a1: float = 1.10;  a2: float = 0.90
    c0: float = 13.2;  c1: float = 0.86;  c2: float = 0.11

    def __call__(self, r_cm, phi_deg, chi_deg):
        q_eu = self.a0 + self.a1 * r_cm + self.a2 * phi_deg
        q_yu = self.c0 + self.c1 * chi_deg + self.c2 * phi_deg
        return q_eu, q_yu


L_UPPER = np.sqrt(0.316**2 + 0.0825**2)   # true S→E dist: sqrt(d3² + a4²) ≈ 0.3266
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)   # true E→W dist: sqrt(d5² + a6²) ≈ 0.3928
L_TOTAL = L_UPPER + L_FORE


# Human joint limits (same as v20, capped to robot)
HUMAN_LIMITS_DEG = [
    (-50,  130),   # J1
    (  0,  101),   # J2
    (  0,  163),   # J3
    (-150,  -7),   # J4
    ( 10,  163),   # J5
    (100,  212),   # J6
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]


def _muj2med(v):  return np.array([-v[1],  v[0], v[2]], dtype=np.float64)
def _med2muj(v):  return np.array([ v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Main projector class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:
    """
    Per-frame projector with hard TCP position constraint only.
    Uses Jacobian IK + null-space redundancy resolution for humanization.
    Matches the p26 objective terms, but replaces SLSQP with p21-style
    Jacobian/null-space updates.
    Human joint limits are soft gradients.
    No approach_blend mechanism.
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
        # Iterative IK settings
        slsqp_maxiter: int = 200,
        slsqp_ftol: float  = 1e-10,
        # Humanization weights
        w_elbow: float   = 1.0,
        w_limit: float   = 0.1,
        w_posture: float = 0.001,
        w_temporal: float = 0.1,
        w_link7: float   = 0.0,
        w_ori: float = 0.0,
        approach_ori_boost: float = 0.0,
        approach_elbow_damp: float = 1.0,
        # Legacy / interface-compat params (ignored here)
        max_iters: int = 80, fine_iters: int = 40, damping: float = 1e-6,
        step_clip: float = 0.05, tcp_tol: float = 1e-6,
        n_warm_starts: int = 0, warm_iters: int = 0,
        warm_perturb_std: float = 0.0, n_rounds: int = 1,
        w_elbow_phase2: float = 0.0,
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

        self.max_iters = max_iters if max_iters is not None else slsqp_maxiter
        self.fine_iters = fine_iters
        self.damping = damping
        self.step_clip = step_clip
        self.tcp_tol = tcp_tol

        self.w_elbow   = w_elbow
        self.w_limit   = w_limit
        self.w_posture = w_posture
        self.w_temporal = w_temporal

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

        # Effective joint limits = intersection(human, robot)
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

    # ── Helpers ──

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

    def _jac_pos(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, self.dof_adrs]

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

    def _limit_grad(self, q_arm):
        """Gradient pushing joints toward human+robot effective limits."""
        n = len(q_arm)
        g = np.zeros(n)
        margin = np.deg2rad(5.0)
        for i in range(min(6, n)):
            lo, hi = self.eff_lo[i], self.eff_hi[i]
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

    # ══════════════════════════════════════════════════════════
    #  project — Jacobian null-space redundancy resolution
    # ══════════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        """
        Project demo config with position-only TCP constraint.

        Primary task: exact TCP position tracking via damped least-squares IK.
        Null-space task: Soechting elbow target + soft human-limit gradients
        + temporal continuity + posture prior.

        approach_blend is accepted for interface compatibility but ignored.
        """
        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model, data = sim_or_model.model, sim_or_model.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data,  "_data"):  data  = data._data

        n = len(self.arm_joint_names)
        I_n = np.eye(n)
        I_3 = np.eye(3)

        # Set demo joints and get targets
        q_full = data.qpos.copy()
        if qpos_in is not None:
            q_full[self.qpos_adrs] = qpos_in
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        tcp_target = data.xpos[self.tcp_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref      = q_full[self.qpos_adrs].copy()

        # Warm-start: previous solution + delta from demo
        if self._prev_q is not None and self._prev_ref is not None:
            qa = self._prev_q + (q_ref - self._prev_ref)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        # Phase 1: position task + projected descent on the p26-style
        # secondary objective inside the local null space.
        for _ in range(self.max_iters):
            self._set_arm_q(model, data, q_full, qa)

            tcp_cur = data.xpos[self.tcp_id].copy()
            e_pos = tcp_target - tcp_cur
            Jp = self._jac_pos(model, data, self.tcp_id)
            JJT = Jp @ Jp.T + self.damping * I_3
            J_pinv = Jp.T @ np.linalg.solve(JJT, I_3)
            dq_primary = J_pinv @ e_pos
            dq_primary = np.clip(dq_primary, -self.step_clip, self.step_clip)
            qa_primary = np.clip(qa + dq_primary, self.robot_lo, self.robot_hi)

            self._set_arm_q(model, data, q_full, qa_primary)
            Jp = self._jac_pos(model, data, self.tcp_id)
            JJT = Jp @ Jp.T + self.damping * I_3
            J_pinv = Jp.T @ np.linalg.solve(JJT, I_3)
            N = I_n - J_pinv @ Jp

            grad = self._secondary_grad_fd(model, data, q_full, qa_primary, q_ref)
            dq_secondary = -(N @ grad)
            dq_norm = np.linalg.norm(dq_secondary)
            if dq_norm > self.step_clip and dq_norm > 1e-12:
                dq_secondary *= self.step_clip / dq_norm

            best_qa = qa_primary
            best_cost = self._secondary_cost(model, data, q_full, qa_primary, q_ref)
            base_tcp_err = float(np.linalg.norm(data.xpos[self.tcp_id] - tcp_target))

            for alpha in (1.0, 0.5, 0.25, 0.125):
                qa_try = np.clip(qa_primary + alpha * dq_secondary,
                                 self.robot_lo, self.robot_hi)
                cost_try = self._secondary_cost(model, data, q_full, qa_try, q_ref)
                tcp_err_try = float(np.linalg.norm(data.xpos[self.tcp_id] - tcp_target))
                if tcp_err_try <= max(base_tcp_err + 5e-5, 2e-4) and cost_try < best_cost:
                    best_qa = qa_try
                    best_cost = cost_try

            qa = best_qa

        # Phase 2: tighten TCP position only.
        for _ in range(self.fine_iters):
            q_full[self.qpos_adrs] = qa
            data.qpos[:] = q_full
            mujoco.mj_fwdPosition(model, data)

            e_pos = tcp_target - data.xpos[self.tcp_id]
            if np.linalg.norm(e_pos) < self.tcp_tol:
                break

            Jp = self._jac_pos(model, data, self.tcp_id)
            JJT = Jp @ Jp.T + self.damping * I_3
            dq = Jp.T @ np.linalg.solve(JJT, e_pos)
            dq = np.clip(dq, -0.005, 0.005)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Finalize ═════════
        q_full[self.qpos_adrs] = qa
        data.qpos[:] = q_full
        mujoco.mj_fwdPosition(model, data)

        S_f = data.xpos[self.shoulder_id].copy()
        E_f = data.xpos[self.elbow_id].copy()
        W_f = data.xpos[self.wrist_id].copy()
        TCP_f = data.xpos[self.tcp_id].copy()

        tcp_err = float(np.linalg.norm(tcp_target - TCP_f))
        R_tcp_final = data.xmat[self.tcp_id].reshape(3, 3)
        e_ori_final = self._ori_error(R_tcp_demo, R_tcp_final)
        ori_err = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP pos err = {tcp_err:.6f} m")

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        E_soech_final = self._soechting_elbow(S_f, W_f)

        dbg = {}
        if return_debug:
            dbg["tcp_err"]     = tcp_err
            dbg["ori_err_deg"] = ori_err
            dbg["elbow_err"]   = float(np.linalg.norm(E_soech_final - E_f)) if E_soech_final is not None else 0.0
            dbg["approach_blend"] = 0.0

        return q_full, dbg
