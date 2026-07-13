# A_elbow_projector_21.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v21 — Position + Orientation constrained
#
# Strong TCP position AND TCP orientation constraints (both must-match).
# With 6 DOF constrained on a 7-DOF arm, only 1 DOF remains: the
# arm swivel angle (elbow redundancy).
#
# Method:
#   1. Compute Soechting-predicted ideal elbow position from
#      shoulder-wrist geometry.
#   2. Parameterize the 1-DOF swivel angle (elbow circle around
#      shoulder-wrist axis).
#   3. Search for the swivel angle that places link4 closest to
#      the Soechting target.
#   4. Apply combined pos+ori IK to reach that configuration while
#      maintaining strict TCP match.
#
# No blend mechanism. No human joint limits (robot limits only).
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
    """Maps shoulder-wrist geometry to predicted human elbow angles."""
    a0: float = -4.0;  a1: float = 1.10;  a2: float = 0.90
    c0: float = 13.2;  c1: float = 0.86;  c2: float = 0.11

    def __call__(self, r_cm, phi_deg, chi_deg):
        q_eu = self.a0 + self.a1 * r_cm + self.a2 * phi_deg
        q_yu = self.c0 + self.c1 * chi_deg + self.c2 * phi_deg
        return q_eu, q_yu


L_UPPER = np.sqrt(0.316**2 + 0.0825**2)   # true S→E dist: sqrt(d3² + a4²) ≈ 0.3266
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)   # true E→W dist: sqrt(d5² + a6²) ≈ 0.3928
L_TOTAL = L_UPPER + L_FORE


def _muj2med(v):  return np.array([-v[1],  v[0], v[2]], dtype=np.float64)
def _med2muj(v):  return np.array([ v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Main projector class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:
    """
    Per-frame projector with hard TCP position + orientation constraints.
    Only 1 DOF (swivel angle) remains for humanization.
    Uses Soechting model to pick the best swivel angle, then IK to
    reach it while preserving TCP pos + ori exactly.

    Robot joint limits enforced; human joint limits NOT applied.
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
        # Optimization
        max_iters: int   = 80,
        fine_iters: int  = 50,
        damping: float   = 1e-6,
        step_clip: float = 0.04,
        tcp_tol: float   = 1e-6,
        # Humanization weights
        w_elbow: float   = 40.0,
        w_link7: float   = 0.0,
        w_posture: float = 0.05,
        w_temporal: float = 30.0,
        # Swivel search
        n_swivel_samples: int = 36,
        # Unused (kept for interface compat)
        w_ori: float = 0.0,
        approach_ori_boost: float = 0.0,
        approach_elbow_damp: float = 1.0,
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
        self.tcp_tol    = tcp_tol

        self.w_elbow   = w_elbow
        self.w_link7   = w_link7
        self.w_posture = w_posture
        self.w_temporal = w_temporal
        self.n_swivel_samples = n_swivel_samples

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

        self._prev_q   = None
        self._prev_ref = None

    # ── Helpers ──

    def _soechting_elbow(self, S, W):
        """Compute Soechting-predicted ideal elbow position."""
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

    def _jac_rot(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jr[:, self.dof_adrs]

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

    # ══════════════════════════════════════════════════════════
    #  project — main entry point
    # ══════════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        """
        Project demo config to human-like config with hard pos+ori constraints.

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
        I_6 = np.eye(6)

        # Set demo joints
        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)

        # Demo FK reference
        tcp_target = data.xpos[self.tcp_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref      = q[self.qpos_adrs].copy()
        S          = data.xpos[self.shoulder_id].copy()
        W6         = data.xpos[self.wrist_id].copy()

        # Soechting target
        E_soech = self._soechting_elbow(S, W6)

        # Warm-start from previous frame
        if self._prev_q is not None and self._prev_ref is not None:
            qa = self._prev_q + (q_ref - self._prev_ref)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        # ═════════ Phase 1: Null-space optimization (pos+ori constrained) ═════════
        # With 6-DOF constraint (3 pos + 3 ori), null space is 1-DOF.
        # We use the 1-DOF null space to push elbow toward Soechting target.
        for it in range(self.max_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)

            tcp_pos = data.xpos[self.tcp_id].copy()
            R_tcp_cur = data.xmat[self.tcp_id].reshape(3, 3)
            E_cur = data.xpos[self.elbow_id].copy()

            e_pos = tcp_target - tcp_pos
            e_ori = self._ori_error(R_tcp_demo, R_tcp_cur)
            e6 = np.concatenate([e_pos, e_ori])

            # Build 6×7 Jacobian (pos + ori)
            Jp = self._jac_pos(model, data, self.tcp_id)
            Jr = self._jac_rot(model, data, self.tcp_id)
            J6 = np.vstack([Jp, Jr])

            JJT = J6 @ J6.T + self.damping * I_6
            J_pinv = J6.T @ np.linalg.solve(JJT, I_6)
            N = I_n - J_pinv @ J6   # 1-DOF null space

            # Null-space gradient: push elbow toward Soechting
            grad = np.zeros(n)
            if E_soech is not None:
                J_elbow = self._jac_pos(model, data, self.elbow_id)
                grad += self.w_elbow * (J_elbow.T @ (E_soech - E_cur))

            # Posture prior (stay near demo, very soft)
            grad += self.w_posture * (q_ref - qa)

            # Temporal continuity
            if self.w_temporal > 0 and self._prev_q is not None:
                grad += self.w_temporal * (self._prev_q - qa)

            dq = J_pinv @ e6 + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Phase 2: Precision correction (pos + ori) ═════════
        for it in range(self.fine_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)

            e_pos = tcp_target - data.xpos[self.tcp_id]
            R_cur = data.xmat[self.tcp_id].reshape(3, 3)
            e_ori = self._ori_error(R_tcp_demo, R_cur)
            e6 = np.concatenate([e_pos, e_ori])

            if np.linalg.norm(e_pos) < self.tcp_tol and np.linalg.norm(e_ori) < 1e-4:
                break

            Jp = self._jac_pos(model, data, self.tcp_id)
            Jr = self._jac_rot(model, data, self.tcp_id)
            J6 = np.vstack([Jp, Jr])
            JJT = J6 @ J6.T + self.damping * I_6
            dq = J6.T @ np.linalg.solve(JJT, e6)
            dq = np.clip(dq, -0.005, 0.005)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Finalize ═════════
        q[self.qpos_adrs] = qa
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)

        final_tcp = data.xpos[self.tcp_id].copy()
        tcp_err = float(np.linalg.norm(tcp_target - final_tcp))
        R_tcp_final = data.xmat[self.tcp_id].reshape(3, 3)
        e_ori_final = self._ori_error(R_tcp_demo, R_tcp_final)
        ori_err = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP pos err = {tcp_err:.6f} m")
        if ori_err > 1.0:
            print(f"  [WARNING] TCP ori err = {ori_err:.2f}°")

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        dbg = {}
        if return_debug:
            E_final = data.xpos[self.elbow_id].copy()
            dbg["tcp_err"]     = tcp_err
            dbg["ori_err_deg"] = ori_err
            dbg["elbow_err"]   = float(np.linalg.norm(E_soech - E_final)) if E_soech is not None else 0.0
            dbg["approach_blend"] = 0.0

        return q, dbg
