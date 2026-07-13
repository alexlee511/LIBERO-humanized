# A_elbow_projector_23.py
# ──────────────────────────────────────────────────────────────
# Baseline IK projector v23 — Position + Orientation, no humanization
#
# Strong TCP position AND TCP orientation constraints.
# NO human-likeness computation at all (no Soechting, no elbow target,
# no human joint limits).
#
# Purpose: Baseline to check whether the original teleoperation demo
# already has some human-like style, or if it's just the simplest IK
# solution. By comparing original demo joints to this pure-IK result,
# we can measure how much "human style" the teleoperator imparted.
#
# Method:
#   Phase 1 — 6-DOF IK (pos + ori) with 1-DOF null space
#     Null space used only for: temporal smoothness + posture prior
#     (stay near demo). No elbow guidance.
#
#   Phase 2 — Precision correction (pos + ori)
# ──────────────────────────────────────────────────────────────

from __future__ import annotations
from typing import Sequence
import numpy as np
import mujoco


class HumanElbowProjector:
    """
    Pure IK projector with hard TCP pos + ori constraints.
    1-DOF null space used only for temporal smoothness.
    No humanization signals whatsoever.
    """

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body: str = "robot0_link2",
        elbow_body: str    = "robot0_link4",
        wrist_body: str    = "robot0_link6",
        link7_body: str    = "robot0_link7",
        tcp_body: str      = "gripper0_eef",
        # Optimization
        max_iters: int   = 80,
        fine_iters: int  = 50,
        damping: float   = 1e-6,
        step_clip: float = 0.04,
        tcp_tol: float   = 1e-6,
        # Weights
        w_posture: float = 0.1,
        w_temporal: float = 30.0,
        # Unused (interface compat with preprocessor)
        w_elbow: float = 0.0,
        w_link7: float = 0.0,
        w_ori: float = 0.0,
        approach_ori_boost: float = 0.0,
        approach_elbow_damp: float = 1.0,
        upper_arm_len_m: float = 0.3266,  # sqrt(0.316² + 0.0825²)
        forearm_len_m: float = 0.3928,  # sqrt(0.384² + 0.0825²)
        map_fn=None,
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body    = elbow_body
        self.wrist_body    = wrist_body
        self.link7_body    = link7_body
        self.tcp_body      = tcp_body

        self.max_iters  = max_iters
        self.fine_iters = fine_iters
        self.damping    = damping
        self.step_clip  = step_clip
        self.tcp_tol    = tcp_tol

        self.w_posture  = w_posture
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

        self._prev_q   = None
        self._prev_ref = None

    # ── Helpers ──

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
    #  project
    # ══════════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        """
        Pure IK: hard pos + ori constraint, no humanization.
        approach_blend accepted for interface compat but ignored.
        """
        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model, data = sim_or_model.model, sim_or_model.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data,  "_data"):  data  = data._data

        n = len(self.arm_joint_names)
        I_n = np.eye(n)
        I_6 = np.eye(6)

        # Set demo joints
        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)

        tcp_target = data.xpos[self.tcp_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref      = q[self.qpos_adrs].copy()

        # Warm-start
        if self._prev_q is not None and self._prev_ref is not None:
            qa = self._prev_q + (q_ref - self._prev_ref)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        # ═════════ Phase 1: 6-DOF IK + 1-DOF null space ═════════
        for it in range(self.max_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)

            e_pos = tcp_target - data.xpos[self.tcp_id]
            R_cur = data.xmat[self.tcp_id].reshape(3, 3)
            e_ori = self._ori_error(R_tcp_demo, R_cur)
            e6 = np.concatenate([e_pos, e_ori])

            Jp = self._jac_pos(model, data, self.tcp_id)
            Jr = self._jac_rot(model, data, self.tcp_id)
            J6 = np.vstack([Jp, Jr])

            JJT = J6 @ J6.T + self.damping * I_6
            J_pinv = J6.T @ np.linalg.solve(JJT, I_6)
            N = I_n - J_pinv @ J6

            # Null-space: only posture + temporal (no humanization)
            grad = np.zeros(n)
            grad += self.w_posture * (q_ref - qa)
            if self.w_temporal > 0 and self._prev_q is not None:
                grad += self.w_temporal * (self._prev_q - qa)

            dq = J_pinv @ e6 + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Phase 2: Precision correction ═════════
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

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        dbg = {}
        if return_debug:
            dbg["tcp_err"]        = tcp_err
            dbg["ori_err_deg"]    = ori_err
            dbg["elbow_err"]      = 0.0
            dbg["approach_blend"] = 0.0

        return q, dbg
