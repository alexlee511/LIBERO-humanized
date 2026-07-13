# A_elbow_projector_12.py
# ──────────────────────────────────────────────────────────────
# Human-like elbow projector v12 — Soechting Cartesian elbow
# + wrist (link6) soft constraint
#
# Based on v10 (Cartesian elbow objective, DH-offset free).
#
# KEY ADDITION vs v10:
#   The demo's wrist (link6) position is captured as a *soft*
#   target.  During null-space optimisation a wrist-penalty
#   gradient pushes the current link6 back toward the demo's
#   link6 position.  This means:
#
#     • TCP position is preserved EXACTLY (primary task).
#     • The elbow is driven toward the Soechting-predicted
#       position computed from the *current* (possibly shifted)
#       link6, NOT the static demo link6 — so the Soechting
#       model stays self-consistent.
#     • The optimiser prefers solutions where link6 stays close
#       to the demo, but is free to shift it when needed to
#       reach a kinematically feasible human-like pose.
#     • Human joint-limit barriers are active.
#
# The wrist penalty weight `w_wrist` controls the trade-off.
# Higher → link6 stays closer to demo (less freedom for elbow).
# Lower  → more freedom to find a human-like elbow (link6 may
#           shift further).
#
# Other features (unchanged from v10):
#   1. Null-space projection: TCP position maintained < 1 μm.
#   2. Soechting regression re-computed with *current* wrist.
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
    """MuJoCo (x,y,z) → Medical (-y,x,z).  Robot faces +muj_x = med_y (anterior).

    Medical frame (Soechting Fig. 6): x=Lateral(right), y=Anterior(forward), z=Up.
    MuJoCo scene: robot faces +muj_x, robot's right = -muj_y.
    """
    return np.array([-v[1], v[0], v[2]], dtype=np.float64)


def _med2muj(v):
    """Medical (x,y,z) → MuJoCo (y,-x,z).  Inverse of _muj2med."""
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
        w_wrist: float     = 4.0,       # NEW v12: keep link6 near demo
        w_limit: float     = 20.0,      # HJL: human joint limits
        w_table: float     = 15.0,      # elbow above table
        w_posture: float   = 0.05,      # gentle stay-near-demo
        # ── constraints ──
        min_elbow_z: Optional[float] = None,
        tcp_tol: float     = 1e-6,      # 1 μm
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body    = elbow_body
        self.wrist_body    = wrist_body
        self.tcp_body      = tcp_body

        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m
        self.map_fn = map_fn or SoechtingMap()

        self.max_iters  = max_iters
        self.fine_iters = fine_iters
        self.damping    = damping
        self.step_clip  = step_clip

        self.w_elbow   = w_elbow
        self.w_wrist   = w_wrist         # NEW v12
        self.w_limit   = w_limit
        self.w_table   = w_table
        self.w_posture = w_posture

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

        if self.min_elbow_z is None:
            self._detect_table_height(model, data)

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
        """
        Predict the ideal elbow position from Soechting regression.

        Uses the current wrist position W (which may already have shifted
        from the demo wrist).  This keeps the Soechting model self-
        consistent: the elbow target is always compatible with the
        current shoulder-to-wrist geometry.

        Returns  E_pred (3,)  or  None if degenerate.
        """
        v_muj = W - S
        v_med = _muj2med(v_muj)

        r_actual = np.linalg.norm(v_med)
        if r_actual < 1e-8:
            return None

        r_cm = r_actual * (60.0 / L_TOTAL)       # scale to 60 cm ref arm

        # Soechting spherical angles (Fig. 6)
        # φ = elevation from downward vertical in sagittal (y-z) plane
        # χ = lateral deviation from sagittal plane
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
        """Strong barrier pushing J1-J6 toward effective human limits."""
        n = len(q_arm)
        g = np.zeros(n)
        margin = np.deg2rad(5.0)

        for i in range(min(6, n)):
            lo = self.eff_lo[i]
            hi = self.eff_hi[i]

            if q_arm[i] < lo:
                d = lo - q_arm[i]
                g[i] = d + 3.0 * d * d          # strong quadratic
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

        Only TCP POSITION is preserved exactly (not orientation).

        v12 additions over v10:
        • Wrist (link6) soft constraint: a gradient pushes the current
          link6 back toward the demo's link6 position.  This allows
          the Soechting elbow target to be computed from the current
          (possibly shifted) wrist — keeping the model self-consistent
          — while penalising unnecessary wrist drift.
        • If the Soechting elbow computed from the original demo wrist
          would make it impossible to connect link6 to the TCP, the
          wrist is allowed to shift; the penalty ensures the shift is
          minimised.

        Returns  (q_full, dbg_dict).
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

        # ─── demo FK → TCP position target + demo wrist target ───
        data.qpos[:] = q
        mujoco.mj_forward(model, data)

        tcp_target = data.xpos[self.tcp_id].copy()
        W_demo     = data.xpos[self.wrist_id].copy()     # soft target
        E_demo     = data.xpos[self.elbow_id].copy()

        q_ref = q[self.qpos_adrs].copy()           # demo arm joints

        # ─── starting point: delta-tracking warm-start ───
        if self._prev_q is not None and self._prev_ref is not None:
            delta_demo = q_ref - self._prev_ref
            qa = self._prev_q + delta_demo
            qa = np.clip(qa, self.robot_lo, self.robot_hi)
        else:
            qa = q_ref.copy()

        # Keep track of last-known Soechting elbow (for debug)
        E_soech_last = None

        # ═════════ Phase 1: Null-space optimisation ═════════
        #
        # dq = J_tcp^+ @ e_tcp   +   (I − J_tcp^+ J_tcp) @ grad
        #      ────────────────       ─────────────────────────
        #       TCP correction         null-space human-like
        #
        # grad includes:
        #   • w_elbow  · J_elbow^T @ (E_soechting − E_actual)
        #   • w_wrist  · J_wrist^T @ (W_demo − W_actual)     ← NEW v12
        #   • w_limit  · limit_barrier
        #   • w_posture· (q_ref − qa)
        #   • w_table  · table safeguard
        #
        for it in range(self.max_iters):

            q[self.qpos_adrs] = qa
            data.qpos[:] = q
            mujoco.mj_forward(model, data)

            tcp_pos = data.xpos[self.tcp_id].copy()
            S       = data.xpos[self.shoulder_id].copy()
            E       = data.xpos[self.elbow_id].copy()
            W       = data.xpos[self.wrist_id].copy()

            e_tcp = tcp_target - tcp_pos                    # (3,)

            # ── Soechting ideal elbow (from CURRENT wrist, self-consistent) ──
            E_soech = self._soechting_elbow(S, W)

            # ── build human-likeness gradient ──
            grad = np.zeros(n)

            if E_soech is not None:
                E_soech_last = E_soech.copy()

                # Table safeguard on Soechting target
                if self.min_elbow_z is not None:
                    E_soech[2] = max(E_soech[2], self.min_elbow_z)

                # Push actual elbow → Soechting ideal elbow (Cartesian).
                J_elbow = self._jac_pos(model, data, self.elbow_id)
                e_elbow = E_soech - E
                grad += self.w_elbow * (J_elbow.T @ e_elbow)

            # ── NEW v12: wrist (link6) soft constraint ──
            # Push current link6 back toward demo's link6 position.
            # This is the key v12 difference: the wrist CAN shift
            # (it's in null-space, not a hard constraint), but with
            # a penalty that minimises unnecessary drift.
            J_wrist = self._jac_pos(model, data, self.wrist_id)
            e_wrist = W_demo - W
            grad += self.w_wrist * (J_wrist.T @ e_wrist)

            # ── Elbow above table (explicit push) ──
            if self.min_elbow_z is not None and E[2] < self.min_elbow_z:
                J_elb = self._jac_pos(model, data, self.elbow_id)
                e_z   = np.array([0.0, 0.0,
                                  self.min_elbow_z - E[2]])
                grad += self.w_table * (J_elb.T @ e_z)

            # ── HJL: push toward human limits ──
            grad += self.w_limit * self._limit_grad(qa)

            # ── gentle posture prior ──
            grad += self.w_posture * (q_ref - qa)

            # ── TCP Jacobian & null-space projection ──
            J_tcp = self._jac_pos(model, data, self.tcp_id)    # 3×7

            JJT    = J_tcp @ J_tcp.T + self.damping * I_3      # 3×3
            J_pinv = J_tcp.T @ np.linalg.solve(JJT, I_3)       # 7×3
            N      = I_n - J_pinv @ J_tcp                       # 7×7

            # total step
            dq = J_pinv @ e_tcp + N @ grad
            dq = np.clip(dq, -self.step_clip, self.step_clip)

            qa += dq
            qa = np.clip(qa, self.robot_lo, self.robot_hi)

        # ═════════ Phase 2: Ultra-precise TCP correction ═════════
        # Minimum-norm IK fix (changes joints as little as possible).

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
            E_final = data.xpos[self.elbow_id].copy()
            W_final = data.xpos[self.wrist_id].copy()

            dbg["tcp_err"]   = tcp_err
            dbg["wrist_err"] = float(np.linalg.norm(W_demo - W_final))

            if E_soech_last is not None:
                dbg["elbow_err"] = float(
                    np.linalg.norm(E_soech_last - E_final))
            else:
                dbg["elbow_err"] = 0.0

        return q, dbg
