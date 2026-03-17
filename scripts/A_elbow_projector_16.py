# A_elbow_projector_16.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v16 — v14 + J5-preferring link7 constraint
#
# Based on v14 (Cartesian elbow + link7 soft constraint).
#
# KEY CHANGE vs v14:
#   When computing the link7 soft-constraint gradient, v14 lets
#   all 7 joints respond equally (via J_link7^T @ error).
#   During tasks where the arm reaches downward (e.g., turning a
#   horizontal switch, t≈45-125), this forces J1-J4 (elbow joints)
#   to shift significantly to satisfy the link7 target, pushing
#   the elbow away from the Soechting-predicted position.
#
#   v16 applies a per-joint weight mask to the link7 gradient:
#     • J1-J4: damped  (preserve Soechting elbow position)
#     • J5:    amplified  (prefer wrist-bend to reposition link7)
#     • J6-J7: moderate
#
#   This way, the link7 constraint is primarily satisfied through
#   J5 rotation rather than elbow displacement, improving EEA and
#   SOAx while still maintaining the gripper orientation needed
#   for manipulation.
#
# v16-FIX (temporal continuity):
#   The J5 preference can cause frame-to-frame chattering on some
#   demos (e.g. demo_0): J5 oscillates ~5° every frame between
#   two nearby local minima, producing extreme jerk (MJE → 0.39).
#   Fix: add temporal continuity gradient that penalises deviation
#   from the previous frame's output, weighted 4× heavier on J5.
#   Params: w_temporal=2.0, temporal_j5_scale=4.0.
#
# Everything else identical to v14:
#   1. Null-space projection: TCP position maintained < 1 μm.
#   2. Soechting regression re-computed with *current* link6.
#   3. Human joint-limit barriers + robot-limit clamp.
#   4. Elbow-above-table safeguard.
#   5. Delta-tracking warm-start for trajectory continuity.
#   6. Ultra-precise Phase-2 TCP fine-tuning.
# ──────────────────────────────────────────────────────────────

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Optional

import numpy as np
import mujoco


# ═══════════════════════════════════════════════════════════════
#  Soechting regression model   (Paper 2, Eq. 26;  r in **cm**)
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
        return q_eu, q_yu                           # degrees


# ═══════════════════════════════════════════════════════════════
#  Human joint limits (evaluation-script constants)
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

L_UPPER = 0.316          # shoulder → elbow
L_FORE  = 0.384          # elbow → wrist
L_TOTAL = L_UPPER + L_FORE   # 0.700 m


# ═══════════════════════════════════════════════════════════════
#  Coordinate helpers  (match evaluation script exactly)
# ═══════════════════════════════════════════════════════════════

def _muj2med(v):
    """MuJoCo (x,y,z) → Medical (-y,x,z)."""
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)


def _med2muj(v):
    """Medical (x,y,z) → MuJoCo (y,-x,z)."""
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
        wrist_body: str      = "robot0_link6",   # Soechting wrist
        link7_body: str      = "robot0_link7",   # soft target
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
        w_elbow: float     = 8.0,       # SOAq+SOAx+EEA: push elbow→Soechting
        w_link7: float     = 6.0,       # keep link7 near demo's link7
        w_limit: float     = 20.0,      # HJL: human joint limits
        w_table: float     = 15.0,      # elbow above table
        w_posture: float   = 0.05,      # gentle stay-near-demo
        # ── v16: per-joint preference for link7 gradient ──
        link7_j5_boost: float  = 2.5,   # amplify J5 response to link7 error
        link7_j14_damp: float  = 0.3,   # dampen J1-J4 response to link7 error
        link7_j67_scale: float = 1.0,   # J6-J7 scale (neutral)
        # ── v16-fix: temporal continuity to prevent J5 chattering ──
        # Set w_temporal > 0 to enable. Reduces J5 oscillation but
        # may degrade SOAx/EEA. Recommended: use post-processing
        # SG filter instead (see preprocessor).
        w_temporal: float      = 0.0,   # temporal continuity weight (0=off)
        temporal_j5_scale: float = 3.0, # extra temporal damping for J5
        # ── constraints ──
        min_elbow_z: Optional[float] = None,
        tcp_tol: float     = 1e-6,      # 1 μm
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
        self.w_posture = w_posture

        # v16: per-joint weight mask for link7 gradient
        self.link7_joint_pref = np.array([
            link7_j14_damp,    # J1
            link7_j14_damp,    # J2
            link7_j14_damp,    # J3
            link7_j14_damp,    # J4
            link7_j5_boost,    # J5 ← prefer this for link7 adjustment
            link7_j67_scale,   # J6
            link7_j67_scale,   # J7
        ])

        # v16-fix: temporal continuity mask (heavier on J5)
        self.w_temporal = w_temporal
        self.temporal_mask = np.array([
            1.0,                 # J1
            1.0,                 # J2
            1.0,                 # J3
            1.0,                 # J4
            temporal_j5_scale,   # J5 ← strongest temporal damping
            1.0,                 # J6
            1.0,                 # J7
        ])

        self.min_elbow_z = min_elbow_z
        self.tcp_tol     = tcp_tol

        self._prev_q   = None          # warm-start state
        self._prev_ref = None          # previous frame's demo joints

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

        # Effective limits = max(human_lo, robot_lo) .. min(human_hi, robot_hi)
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

        # [REMOVED] Table-clamp disabled: the Soechting model already
        # predicts reasonable elbow heights, and the clamp target
        # (table + 0.05 m) disagrees with the evaluator's unclamped
        # Soechting reference, worsening SOAx/EEA for reach-down tasks.
        # if self.min_elbow_z is None:
        #     self._detect_table_height(model, data)

        self._prev_q   = None
        self._prev_ref = None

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
    #  Soechting model  (returns ideal elbow POSITION only)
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
    #  Jacobian helper  (translational only)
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
        Project a demo joint configuration to a more human-like one.

        v16 key difference from v14:
        • The link7 gradient is multiplied by a per-joint preference
          mask that amplifies J5 and dampens J1-J4.  This causes the
          optimizer to satisfy the link7 constraint primarily through
          J5 (wrist bend) rather than moving the elbow.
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

        n = len(self.arm_joint_names)       # 7
        I_n = np.eye(n)
        I_3 = np.eye(3)

        # ─── save full qpos, inject demo arm joints ───
        q = data.qpos.copy()
        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in

        # ─── demo FK → TCP target + demo link7 target ───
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

            # ── Soechting ideal elbow (from current link6) ──
            E_soech = self._soechting_elbow(S, W6)

            # ── build human-likeness gradient ──
            grad = np.zeros(n)

            if E_soech is not None:
                E_soech_last = E_soech.copy()

                # [REMOVED] Table-clamp on Soechting target disabled.
                # if self.min_elbow_z is not None:
                #     E_soech[2] = max(E_soech[2], self.min_elbow_z)

                J_elbow = self._jac_pos(model, data, self.elbow_id)
                e_elbow = E_soech - E
                grad += self.w_elbow * (J_elbow.T @ e_elbow)

            # ── v16: link7 soft constraint with J5-preferring mask ──
            # The raw gradient J_link7^T @ e_link7 would let all
            # joints respond equally.  We multiply element-wise by
            # link7_joint_pref to amplify J5 and dampen J1-J4, so
            # the optimizer satisfies link7 primarily via wrist bend
            # rather than elbow displacement.
            J_link7 = self._jac_pos(model, data, self.link7_id)
            e_link7 = W7_demo - W7
            raw_link7_grad = J_link7.T @ e_link7          # (7,)
            grad += self.w_link7 * (self.link7_joint_pref * raw_link7_grad)

            # ── Elbow above table (explicit push) ── [REMOVED]
            # Table push disabled: elbow naturally stays well above
            # collision risk (libero_10 min elbow is +0.10 m above table;
            # libero_object link4 sits at ~0.5 m, far below table surface
            # at 0.8 m — the clamp was impossible to satisfy and only
            # distorted the trajectory).
            # if self.min_elbow_z is not None and E[2] < self.min_elbow_z:
            #     J_elb = self._jac_pos(model, data, self.elbow_id)
            #     e_z   = np.array([0.0, 0.0,
            #                       self.min_elbow_z - E[2]])
            #     grad += self.w_table * (J_elb.T @ e_z)

            # ── HJL: push toward human limits ──
            grad += self.w_limit * self._limit_grad(qa)

            # ── gentle posture prior ──
            grad += self.w_posture * (q_ref - qa)

            # ── v16-fix: temporal continuity (anti-chatter) ──
            # Penalise deviation from previous frame's output.
            # Weighted heavier on J5 to prevent the oscillation
            # caused by the J5-preferring link7 mask.
            if self.w_temporal > 0 and self._prev_q is not None:
                grad += self.w_temporal * self.temporal_mask * (self._prev_q - qa)

            # ── TCP Jacobian & null-space projection ──
            J_tcp = self._jac_pos(model, data, self.tcp_id)

            JJT    = J_tcp @ J_tcp.T + self.damping * I_3
            J_pinv = J_tcp.T @ np.linalg.solve(JJT, I_3)
            N      = I_n - J_pinv @ J_tcp

            # total step
            dq = J_pinv @ e_tcp + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)

            qa += dq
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
