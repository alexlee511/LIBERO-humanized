# A_elbow_projector_24.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v24 — EEF pose constraint design
#
# Key difference from v20:
#   v20: 3-DOF position-only null-space → orientation handled via
#        soft gradient in the 4-DOF null-space.
#   v24: Blend-dependent 3-to-6 DOF combined null-space →
#        J_eff = [J_pos; α·J_rot] where α = f(approach_blend).
#        This leaves 1–4 DOF for humanization depending on phase.
#        Orientation is now part of the CONSTRAINT (hard), not
#        just a gradient in null-space (soft).
#
# Rationale:
#   Task success ≈ EEF match (position + orientation at grasp/release).
#   By constraining orientation during critical phases, we guarantee
#   that the humanized trajectory will succeed at the task, then use
#   whatever DOF remain for Soechting elbow + human limits.
#
# Soechting model: KEPT as the null-space humanization target.
# Deviation cap: relaxed to 45° safety net (constraint does the work).
#
# Pipeline:
#   Phase 1 — Blend-dependent null-space optimization (max_iters)
#     J_eff = [J_pos; α(blend)·J_rot] → 3+3α effective DOF constrained
#     Null-space gradient: Soechting elbow + limits + posture + temporal
#   Phase 2 — TCP position precision correction (fine_iters)
# ──────────────────────────────────────────────────────────────

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
import mujoco


# ═══════════════════════════════════════════════════════════════
#  Soechting regression model (empirical human elbow placement)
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


# ═══════════════════════════════════════════════════════════════
#  Human joint limits (6-DOF arm, in radians)
# ═══════════════════════════════════════════════════════════════

# Fix 1: Cap human_hi to min(human_hi, robot_hi - 5°) for joints
# where human limits exceed robot limits.
HUMAN_LIMITS_DEG = [
    (-50,  130),   # J1  shoulder flexion/extension  (unchanged)
    (  0,  101),   # J2  shoulder abduction          (unchanged)
    (  0,  163),   # J3  shoulder rotation            (was 180, robot_hi=166, cap=161)
    (-150,  -7),   # J4  elbow flexion                (was   0, robot_hi= -4, cap= -9)
    ( 10,  163),   # J5  forearm pronation/sup        (was 170, robot_hi=166, cap=161)
    (100,  212),   # J6  wrist deviation              (was 250, robot_hi=215, cap=210)
]
HUMAN_LIMITS_RAD = [(np.deg2rad(lo), np.deg2rad(hi)) for lo, hi in HUMAN_LIMITS_DEG]

L_UPPER = np.sqrt(0.316**2 + 0.0825**2)   # true S→E dist: sqrt(d3² + a4²) ≈ 0.3266
L_FORE  = np.sqrt(0.384**2 + 0.0825**2)   # true E→W dist: sqrt(d5² + a6²) ≈ 0.3928
L_TOTAL = L_UPPER + L_FORE


# ═══════════════════════════════════════════════════════════════
#  Coordinate helpers (MuJoCo ↔ medical convention)
# ═══════════════════════════════════════════════════════════════

def _muj2med(v):  return np.array([-v[1],  v[0], v[2]], dtype=np.float64)
def _med2muj(v):  return np.array([ v[1], -v[0], v[2]], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  Main projector class
# ═══════════════════════════════════════════════════════════════

class HumanElbowProjector:
    """
    Per-frame null-space elbow projector with blend-dependent EEF constraint.

    Key design: J_eff = [J_pos; α·J_rot] where α ramps from 0 (free) to 1
    (critical) based on approach_blend. This smoothly transitions from
    position-only constraint (4 DOF for humanization) to full 6-DOF EEF
    constraint (1 DOF for humanization) during critical phases.

    Parameters (tunable):
        w_elbow             Soechting elbow target weight (humanization)
        w_link7             Link7 position match weight (orientation proxy)
        w_limit             Human joint limit compliance weight
        w_posture           Stay-near-demo posture prior weight
        w_temporal          Temporal continuity weight (smoothness)
        approach_elbow_damp Elbow weight fraction at blend=1 (0.9 = 90%)
        ori_constraint_max  Maximum orientation constraint scale (α ceiling)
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
        # ── optimization ──
        max_iters: int   = 50,
        fine_iters: int  = 30,
        damping: float   = 1e-6,
        step_clip: float = 0.05,
        tcp_tol: float   = 1e-6,
        # ── humanization weights ──
        w_elbow: float   = 36.0,
        w_link7: float   = 6.0,
        w_limit: float   = 20.0,
        w_posture: float = 0.05,
        # ── temporal smoothness ──
        w_temporal: float = 30.0,
        temporal_j5_scale: float = 3.0,
        # ── orientation constraint (NEW in v24) ──
        # w_ori and approach_ori_boost are ACCEPTED for CLI compatibility
        # but v24 uses ori_constraint_max instead for the hard constraint.
        w_ori: float = 0.0,
        approach_ori_boost: float = 14.0,
        ori_constraint_max: float = 1.0,
        # ── approach-phase adjustments ──
        approach_elbow_damp: float = 0.95,
        approach_link7_boost: float = 1.5,
        approach_j14_restore: float = 0.3,
        approach_posture_boost: float = 2.0,
        # ── link7 per-joint preferences ──
        link7_j5_boost: float  = 2.5,
        link7_j14_damp: float  = 0.3,
        link7_j67_scale: float = 1.0,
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

        # Optimization
        self.max_iters  = max_iters
        self.fine_iters = fine_iters
        self.damping    = damping
        self.step_clip  = step_clip
        self.tcp_tol    = tcp_tol

        # Weights
        self.w_elbow   = w_elbow
        self.w_link7   = w_link7
        self.w_limit   = w_limit
        self.w_posture = w_posture
        self.w_temporal = w_temporal
        self.ori_constraint_max = ori_constraint_max
        self.approach_elbow_damp  = approach_elbow_damp
        self.approach_link7_boost = approach_link7_boost
        self.approach_j14_restore = approach_j14_restore
        self.approach_posture_boost = approach_posture_boost

        # Per-joint preferences for link7 gradient
        self.link7_j5_boost  = link7_j5_boost
        self.link7_j14_damp  = link7_j14_damp
        self.link7_j67_scale = link7_j67_scale
        self.link7_joint_pref = np.array([
            link7_j14_damp, link7_j14_damp, link7_j14_damp, link7_j14_damp,
            link7_j5_boost, link7_j67_scale, link7_j67_scale,
        ])

        # Temporal mask (joint 5 has higher temporal weight)
        self.temporal_mask = np.array([1., 1., 1., 1., temporal_j5_scale, 1., 1.])

        # State for warm-start
        self._prev_q   = None
        self._prev_ref = None

    # ──────────────────────────────────────────────────────
    #  bind — connect to MuJoCo simulation
    # ──────────────────────────────────────────────────────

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

        # Body IDs
        self.shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.shoulder_body)
        self.elbow_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.elbow_body)
        self.wrist_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.wrist_body)
        self.link7_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.link7_body)
        self.tcp_id      = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.tcp_body)

        # Effective joint limits: intersection of human + robot limits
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
    #  Internal helpers
    # ──────────────────────────────────────────────────────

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
        """Positional Jacobian (3 × n_arm)."""
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jp[:, self.dof_adrs]

    def _jac_rot(self, model, data, body_id):
        """Rotational Jacobian (3 × n_arm)."""
        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, Jp, Jr, body_id)
        return Jr[:, self.dof_adrs]

    @staticmethod
    def _ori_error(R_target, R_current):
        """Rotation error as axis-angle vector."""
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
        """Gradient pushing joints toward human limits."""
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

    def _compute_ori_scale(self, blend):
        """Compute orientation constraint scale α from approach_blend.

        α = 0 at blend=0 (free phase, position-only constraint → 4 DOF null-space)
        α = ori_constraint_max at blend=1 (critical, full 6-DOF EEF constraint)

        Uses Hermite smoothstep for C1-continuous transitions.
        """
        b = float(np.clip(blend, 0.0, 1.0))
        b = 3.0 * b * b - 2.0 * b * b * b   # smoothstep
        return self.ori_constraint_max * b

    def _compute_approach_weights(self, blend):
        """Compute effective humanization weights from approach_blend.

        Returns: w_elbow_eff, w_link7_eff, link7_pref_eff, w_posture_eff
        """
        b = float(np.clip(blend, 0.0, 1.0))
        b = 3.0 * b * b - 2.0 * b * b * b   # smoothstep

        # Elbow: slightly reduced in approach
        w_elbow_eff = self.w_elbow * (1.0 - (1.0 - self.approach_elbow_damp) * b)

        # Link7: increased in approach (better orientation tracking)
        w_link7_eff = self.w_link7 * (1.0 + self.approach_link7_boost * b)

        # Link7 per-joint: allow J1-4 to contribute more in approach
        j14_eff = self.link7_j14_damp + self.approach_j14_restore * (1.0 - self.link7_j14_damp) * b
        link7_pref_eff = np.array([
            j14_eff, j14_eff, j14_eff, j14_eff,
            self.link7_j5_boost, self.link7_j67_scale, self.link7_j67_scale,
        ])

        # Posture prior: stronger in approach
        w_posture_eff = self.w_posture * (1.0 + self.approach_posture_boost * b)

        return w_elbow_eff, w_link7_eff, link7_pref_eff, w_posture_eff

    # ══════════════════════════════════════════════════════
    #  project — main entry point
    # ══════════════════════════════════════════════════════

    def project(self, sim_or_model, qpos_in=None, return_debug=True,
                approach_blend=0.0):
        """
        Project a demo joint config to a more human-like one.

        Args:
            sim_or_model: MuJoCo sim or (model, data) tuple
            qpos_in: demo arm joint angles (7,)
            approach_blend: 0.0 = free motion, 1.0 = critical phase
        Returns:
            q_out: full qpos with projected arm joints
            dbg: debug info dict
        """
        # ─── unwrap model / data ───
        if isinstance(sim_or_model, tuple):
            model, data = sim_or_model
        else:
            model, data = sim_or_model.model, sim_or_model.data
        if hasattr(model, "_model"): model = model._model
        if hasattr(data,  "_data"):  data  = data._data

        n = len(self.arm_joint_names)
        I_n = np.eye(n)

        # ─── approach-adaptive weights ───
        alpha = self._compute_ori_scale(approach_blend)
        w_elbow_eff, w_link7_eff, link7_pref_eff, w_posture_eff = \
            self._compute_approach_weights(approach_blend)

        # ─── set demo arm joints ───
        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)

        # ─── demo FK reference ───
        tcp_target = data.xpos[self.tcp_id].copy()
        W7_demo    = data.xpos[self.link7_id].copy()
        W6_demo    = data.xpos[self.wrist_id].copy()
        R_tcp_demo = data.xmat[self.tcp_id].reshape(3, 3).copy()
        q_ref      = q[self.qpos_adrs].copy()

        # ─── warm-start from previous frame ───
        if self._prev_q is not None and self._prev_ref is not None:
            qa = self._prev_q + (q_ref - self._prev_ref)
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        E_soech_last = None

        # ═════════ Phase 1: Blend-dependent null-space optimization ═════════
        # J_eff = [J_pos; α·J_rot]  — 3+3α effective DOF constrained
        # At blend=0: J_eff = J_pos (3×7), null-space = 4 DOF → full humanization
        # At blend=1: J_eff = [J_pos; J_rot] (6×7), null-space = 1 DOF → task preservation

        for it in range(self.max_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)

            tcp_pos = data.xpos[self.tcp_id].copy()
            S       = data.xpos[self.shoulder_id].copy()
            E       = data.xpos[self.elbow_id].copy()
            W6      = data.xpos[self.wrist_id].copy()
            W7      = data.xpos[self.link7_id].copy()

            # ── Build effective Jacobian: [J_pos; α·J_rot] ──
            J_pos = self._jac_pos(model, data, self.tcp_id)  # (3, 7)
            e_pos = tcp_target - tcp_pos

            if alpha > 1e-4:
                J_rot = self._jac_rot(model, data, self.tcp_id)  # (3, 7)
                R_tcp_cur = data.xmat[self.tcp_id].reshape(3, 3)
                e_ori = self._ori_error(R_tcp_demo, R_tcp_cur)

                # Stacked effective Jacobian
                J_eff = np.vstack([J_pos, alpha * J_rot])   # (6, 7)
                e_eff = np.concatenate([e_pos, alpha * e_ori])  # (6,)
                I_eff = np.eye(J_eff.shape[0])
            else:
                # Pure position constraint
                J_eff = J_pos                    # (3, 7)
                e_eff = e_pos                    # (3,)
                I_eff = np.eye(3)

            # ── Null-space projection ──
            JJT    = J_eff @ J_eff.T + self.damping * I_eff
            J_pinv = J_eff.T @ np.linalg.solve(JJT, I_eff)
            N      = I_n - J_pinv @ J_eff

            # ── Null-space humanization gradient ──
            grad = np.zeros(n)

            # Soechting elbow target
            E_soech = self._soechting_elbow(S, W6)
            if E_soech is not None:
                E_soech_last = E_soech.copy()
                J_elbow = self._jac_pos(model, data, self.elbow_id)
                grad += w_elbow_eff * (J_elbow.T @ (E_soech - E))

            # Link7 position match
            J_link7 = self._jac_pos(model, data, self.link7_id)
            grad += w_link7_eff * (link7_pref_eff * (J_link7.T @ (W7_demo - W7)))

            # Human joint limits
            grad += self.w_limit * self._limit_grad(qa)

            # Posture prior (stay near demo)
            grad += w_posture_eff * (q_ref - qa)

            # Temporal continuity
            if self.w_temporal > 0 and self._prev_q is not None:
                grad += self.w_temporal * self.temporal_mask * (self._prev_q - qa)

            # ── Combined step: constraint + null-space ──
            dq = J_pinv @ e_eff + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)
            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Phase 2: TCP position precision correction ═════════
        I_3 = np.eye(3)
        for it in range(self.fine_iters):
            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)

            e = tcp_target - data.xpos[self.tcp_id]
            if np.linalg.norm(e) < self.tcp_tol:
                break

            J   = self._jac_pos(model, data, self.tcp_id)
            JJT = J @ J.T + self.damping * I_3
            dq  = J.T @ np.linalg.solve(JJT, e)
            dq  = np.clip(dq, -0.005, 0.005)
            qa += dq
            qa  = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Finalize ═════════
        q[self.qpos_adrs] = qa
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)

        final_tcp = data.xpos[self.tcp_id].copy()
        tcp_err = float(np.linalg.norm(tcp_target - final_tcp))
        if tcp_err > 1e-4:
            print(f"  [WARNING] TCP err = {tcp_err:.6f} m")

        self._prev_q   = qa.copy()
        self._prev_ref = q_ref.copy()

        # ─── debug dictionary ───
        dbg = {}
        if return_debug:
            E_final  = data.xpos[self.elbow_id].copy()
            W7_final = data.xpos[self.link7_id].copy()
            R_tcp_final = data.xmat[self.tcp_id].reshape(3, 3)
            e_ori_final = self._ori_error(R_tcp_demo, R_tcp_final)

            dbg["tcp_err"]        = tcp_err
            dbg["link7_err"]      = float(np.linalg.norm(W7_demo - W7_final))
            dbg["approach_blend"] = float(approach_blend)
            dbg["ori_scale"]      = float(alpha)
            dbg["w_link7_eff"]    = float(w_link7_eff)
            dbg["w_elbow_eff"]    = float(w_elbow_eff)
            dbg["w_posture_eff"]  = float(w_posture_eff)
            dbg["ori_err_deg"]    = float(np.linalg.norm(e_ori_final) * 180.0 / np.pi)
            dbg["elbow_err"]      = float(np.linalg.norm(E_soech_last - E_final)) if E_soech_last is not None else 0.0

        return q, dbg
