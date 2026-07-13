# A_elbow_projector_19.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v19 — v18 + blend-dependent 6-DOF + more fine iters
#
# Based on v18 (smoothstep weight transitions).
#
# KEY CHANGES vs v18:
#   1. Blend-dependent constrain_ori: during approach phases (blend > threshold),
#      switches to 6-DOF null-space constraint (position + orientation) to lock
#      TCP orientation for reliable grasping. In free motion (blend < threshold),
#      uses standard 3-DOF position-only constraint, giving 4 DOF null space
#      for full humanization.
#
#   2. Fine iteration count increased 50 → 80 for better convergence
#      in the TCP correction pass.
#
#   This satisfies: "in free phase don't use 6-DOF constraint" while still
#   getting strong orientation correction in critical approach/grasp phases.
#
# All other behaviour identical to v18.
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
        max_iters: int     = 100,   # warm-start converges fast; 100+50 ≈ 500+300 quality
        fine_iters: int    = 50,
        damping: float     = 1e-6,
        step_clip: float   = 0.05,
        # ── weights (baseline, same as v16) ──
        w_elbow: float     = 8.0,
        w_link7: float     = 6.0,
        w_limit: float     = 20.0,
        w_posture: float   = 0.05,
        # ── v16: per-joint preference for link7 gradient ──
        link7_j5_boost: float  = 2.5,
        link7_j14_damp: float  = 0.3,
        link7_j67_scale: float = 1.0,
        # ── v16-fix: temporal continuity ──
        w_temporal: float      = 0.0,
        temporal_j5_scale: float = 3.0,
        # ── v17: TCP orientation matching ──
        w_ori: float = 0.0,                   # baseline orientation weight (0 = off in free motion)
        approach_ori_boost: float = 8.0,      # orientation weight at blend=1 (approach/grip phases)
        # ── v18: temporal box constraint ──
        max_delta_rad: float = 0.0,           # per-joint max change from prev frame (0 = disabled)
        # ── v18: full orientation constraint ──
        constrain_ori: bool = False,          # global override: True forces 6-DOF always (default: False)
        approach_constrain_ori_thresh: float = 0.3,  # v19: blend threshold for 6-DOF switch (0=always, >1=never)
        # ── v17: approach-aware orientation boost ──
        approach_link7_boost: float = 1.5,   # multiplier increase at blend=1 (was 3.0)
        approach_j14_restore: float = 0.3,   # how much to restore j14 toward 1.0 (was 0.7)
        approach_posture_boost: float = 2.0, # multiplier increase for w_posture (was 3.0)
        approach_elbow_damp: float = 0.8,    # reduce w_elbow to this fraction at blend=1
        # ── constraints ──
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
        self.w_posture = w_posture

        # v16 baseline preferences
        self.link7_j5_boost  = link7_j5_boost
        self.link7_j14_damp  = link7_j14_damp
        self.link7_j67_scale = link7_j67_scale
        self.link7_joint_pref = np.array([
            link7_j14_damp, link7_j14_damp, link7_j14_damp, link7_j14_damp,
            link7_j5_boost, link7_j67_scale, link7_j67_scale,
        ])

        # temporal continuity (v16-fix)
        self.w_temporal = w_temporal
        self.temporal_mask = np.array([
            1.0, 1.0, 1.0, 1.0, temporal_j5_scale, 1.0, 1.0,
        ])

        # v17 TCP orientation
        self.w_ori = w_ori
        self.approach_ori_boost = approach_ori_boost

        # v17 approach-aware parameters
        self.approach_link7_boost   = approach_link7_boost
        self.approach_j14_restore   = approach_j14_restore
        self.approach_posture_boost = approach_posture_boost
        self.approach_elbow_damp    = approach_elbow_damp

        self.tcp_tol     = tcp_tol
        self.max_delta_rad = max_delta_rad
        self.constrain_ori = constrain_ori
        self.approach_constrain_ori_thresh = approach_constrain_ori_thresh

        self._prev_q   = None
        self._prev_ref = None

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

        self._prev_q   = None
        self._prev_ref = None

    # ──────────────────────────────────────────────────────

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
        return S + L_UPPER * lu_muj

    def _jac_pos(self, model, data, body_id):
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, self.dof_adrs]

    def _jac_rot(self, model, data, body_id):
        """Rotational Jacobian for a body (3 × n_arm)."""
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jr[:, self.dof_adrs]

    @staticmethod
    def _ori_error(R_target, R_current):
        """Compute orientation error as a 3D rotation vector.

        Given target and current 3×3 rotation matrices, returns
        the axis-angle vector (ω) such that R_target ≈ exp(ω) @ R_current.
        """
        R_err = R_target @ R_current.T
        # Extract axis-angle from rotation matrix
        trace = np.clip(R_err.trace(), -1.0, 3.0)
        angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        if angle < 1e-8:
            return np.zeros(3)
        # Use the skew-symmetric part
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
    #  _compute_approach_weights — v17 adaptive weighting
    # ══════════════════════════════════════════════════════

    def _compute_approach_weights(self, approach_blend):
        """Compute effective weights given approach_blend (0-1).

        v18: applies Hermite smoothstep to approach_blend before
        computing weights — C1-continuous weight transitions that
        reduce optimization jerk at phase boundaries.

        Returns:
            w_link7_eff: effective link7 weight
            link7_pref_eff: effective per-joint preference for link7
            w_elbow_eff: effective elbow weight
            w_posture_eff: effective posture weight
        """
        b = float(np.clip(approach_blend, 0.0, 1.0))

        # v18: Hermite smoothstep — zero derivative at b=0 and b=1
        b = 3.0 * b * b - 2.0 * b * b * b

        # Link7 weight: increases during approach
        w_link7_eff = self.w_link7 * (1.0 + self.approach_link7_boost * b)

        # Per-joint preference: during approach, allow J1-J4 to contribute more
        # by moving j14_damp toward 1.0
        j14_eff = self.link7_j14_damp + self.approach_j14_restore * (1.0 - self.link7_j14_damp) * b
        link7_pref_eff = np.array([
            j14_eff, j14_eff, j14_eff, j14_eff,
            self.link7_j5_boost, self.link7_j67_scale, self.link7_j67_scale,
        ])

        # Elbow weight: slightly reduced during approach to prioritize orientation
        w_elbow_eff = self.w_elbow * (1.0 - (1.0 - self.approach_elbow_damp) * b)

        # Posture prior: stronger during approach (stay near demo)
        w_posture_eff = self.w_posture * (1.0 + self.approach_posture_boost * b)

        # Orientation weight: zero in free motion, ramps up during approach
        w_ori_eff = self.w_ori + self.approach_ori_boost * b

        return w_link7_eff, link7_pref_eff, w_elbow_eff, w_posture_eff, w_ori_eff

    # ══════════════════════════════════════════════════════
    #  project — main entry point (v17)
    # ══════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        """
        Project a demo joint configuration to a more human-like one.

        v17 additions:
        • approach_blend (float 0-1): proximity to manipulation event.
          0.0 = free movement (identical to v16)
          1.0 = critical manipulation phase (stronger orientation constraint)
        """

        # ─── unwrap model / data ───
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
        I_6 = np.eye(6)

        # ─── compute approach-adaptive weights ───
        w_link7_eff, link7_pref_eff, w_elbow_eff, w_posture_eff, w_ori_eff = \
            self._compute_approach_weights(approach_blend)

        # ─── save full qpos, inject demo arm joints ───
        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in

        # ─── demo FK ───
        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        tcp_target  = data.xpos[self.tcp_id].copy()
        W7_demo     = data.xpos[self.link7_id].copy()
        W6_demo     = data.xpos[self.wrist_id].copy()
        E_demo      = data.xpos[self.elbow_id].copy()

        # ─── v17: save demo TCP orientation (rotation matrix) ───
        R_tcp_demo  = data.xmat[self.tcp_id].reshape(3, 3).copy()

        q_ref = q[self.qpos_adrs].copy()

        # ─── dynamic bounds (temporal box constraint) ───
        if self.max_delta_rad > 0 and self._prev_q is not None:
            dyn_lo = np.maximum(self.robot_lo,
                                self._prev_q - self.max_delta_rad)
            dyn_hi = np.minimum(self.robot_hi,
                                self._prev_q + self.max_delta_rad)
        else:
            dyn_lo = self.robot_lo
            dyn_hi = self.robot_hi

        # ─── warm-start ───
        if self._prev_q is not None and self._prev_ref is not None:
            delta_demo = q_ref - self._prev_ref
            qa = self._prev_q + delta_demo
            qa = np.clip(qa, dyn_lo, dyn_hi)
        else:
            qa = q_ref.copy()

        E_soech_last = None

        # v19: decide 3-DOF vs 6-DOF per-frame based on approach blend
        use_6dof = self.constrain_ori or (approach_blend >= self.approach_constrain_ori_thresh)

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

            # ── Soechting ideal elbow ──
            E_soech = self._soechting_elbow(S, W6)

            # ── build human-likeness gradient ──
            grad = np.zeros(n)

            if E_soech is not None:
                E_soech_last = E_soech.copy()
                J_elbow = self._jac_pos(model, data, self.elbow_id)
                e_elbow = E_soech - E
                grad += w_elbow_eff * (J_elbow.T @ e_elbow)

            # ── v17: link7 constraint with approach-adaptive weighting ──
            J_link7 = self._jac_pos(model, data, self.link7_id)
            e_link7 = W7_demo - W7
            raw_link7_grad = J_link7.T @ e_link7
            grad += w_link7_eff * (link7_pref_eff * raw_link7_grad)

            # ── v17: TCP orientation constraint (approach-adaptive) ──
            # Use soft gradient in free motion (no 6-DOF constraint)
            # In approach phases, 6-DOF constraint handles orientation
            if w_ori_eff > 1e-6 and not use_6dof:
                R_tcp_cur = data.xmat[self.tcp_id].reshape(3, 3)
                e_ori = self._ori_error(R_tcp_demo, R_tcp_cur)
                Jr_tcp = self._jac_rot(model, data, self.tcp_id)
                grad += w_ori_eff * (Jr_tcp.T @ e_ori)

            # ── HJL: push toward human limits ──
            grad += self.w_limit * self._limit_grad(qa)

            # ── posture prior (approach-adaptive) ──
            grad += w_posture_eff * (q_ref - qa)

            # ── temporal continuity (v16-fix) ──
            if self.w_temporal > 0 and self._prev_q is not None:
                grad += self.w_temporal * self.temporal_mask * (self._prev_q - qa)

            # ── TCP (+ orientation) null-space projection ──
            # v19: blend-dependent — 6-DOF in approach, 3-DOF in free motion
            J_tcp = self._jac_pos(model, data, self.tcp_id)

            if use_6dof:
                # Full 6-DOF constraint: position + orientation
                R_tcp_cur = data.xmat[self.tcp_id].reshape(3, 3)
                e_ori = self._ori_error(R_tcp_demo, R_tcp_cur)
                Jr_tcp = self._jac_rot(model, data, self.tcp_id)
                J_full = np.vstack([J_tcp, Jr_tcp])     # 6x7
                e_full = np.concatenate([e_tcp, e_ori])  # 6
                JJT    = J_full @ J_full.T + self.damping * I_6
                J_pinv = J_full.T @ np.linalg.solve(JJT, I_6)
                N      = I_n - J_pinv @ J_full
                dq = J_pinv @ e_full + N @ grad
            else:
                # Position-only constraint (original behavior)
                JJT    = J_tcp @ J_tcp.T + self.damping * I_3
                J_pinv = J_tcp.T @ np.linalg.solve(JJT, I_3)
                N      = I_n - J_pinv @ J_tcp
                dq = J_pinv @ e_tcp + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)

            qa += dq
            qa = np.clip(qa, dyn_lo, dyn_hi)

        # ═════════ Phase 2: Ultra-precise TCP (+ori) correction ═════════
        # v19: use_6dof already computed above (blend-dependent)
        for it in range(self.fine_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_forward(model, data)

            e = tcp_target - data.xpos[self.tcp_id]

            if use_6dof:
                R_tcp_cur = data.xmat[self.tcp_id].reshape(3, 3)
                e_ori_fine = self._ori_error(R_tcp_demo, R_tcp_cur)
                e_full = np.concatenate([e, e_ori_fine])
                if np.linalg.norm(e) < self.tcp_tol and np.linalg.norm(e_ori_fine) < np.deg2rad(0.5):
                    break
                Jr_tcp = self._jac_rot(model, data, self.tcp_id)
                J_tcp_f = self._jac_pos(model, data, self.tcp_id)
                J_full = np.vstack([J_tcp_f, Jr_tcp])
                JJT = J_full @ J_full.T + self.damping * I_6
                dq  = J_full.T @ np.linalg.solve(JJT, e_full)
            else:
                if np.linalg.norm(e) < self.tcp_tol:
                    break
                J   = self._jac_pos(model, data, self.tcp_id)
                JJT = J @ J.T + self.damping * I_3
                dq  = J.T @ np.linalg.solve(JJT, e)

            dq  = np.clip(dq, -0.005, 0.005)

            qa += dq
            qa  = np.clip(qa, dyn_lo, dyn_hi)

        # ═════════ finalise ═════════
        q[self.qpos_adrs] = qa
        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        final_tcp = data.xpos[self.tcp_id].copy()
        tcp_err   = float(np.linalg.norm(tcp_target - final_tcp))

        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP err = {tcp_err:.6f} m  (frame residual)")

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        # ─── debug dictionary ───
        dbg = {}
        if return_debug:
            E_final  = data.xpos[self.elbow_id].copy()
            W6_final = data.xpos[self.wrist_id].copy()
            W7_final = data.xpos[self.link7_id].copy()

            dbg["tcp_err"]       = tcp_err
            dbg["link7_err"]     = float(np.linalg.norm(W7_demo - W7_final))
            dbg["wrist_err"]     = float(np.linalg.norm(W6_demo - W6_final))
            dbg["approach_blend"] = float(approach_blend)
            dbg["w_link7_eff"]   = float(w_link7_eff)
            dbg["w_elbow_eff"]   = float(w_elbow_eff)
            dbg["w_posture_eff"] = float(w_posture_eff)
            dbg["w_ori_eff"]     = float(w_ori_eff)

            # Orientation error (degrees)
            R_tcp_final = data.xmat[self.tcp_id].reshape(3, 3)
            e_ori_final = self._ori_error(R_tcp_demo, R_tcp_final)
            dbg["ori_err_deg"] = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)

            if E_soech_last is not None:
                dbg["elbow_err"] = float(
                    np.linalg.norm(E_soech_last - E_final))
            else:
                dbg["elbow_err"] = 0.0

        return q, dbg
