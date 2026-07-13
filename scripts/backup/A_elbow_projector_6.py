# A_elbow_projector_6.py
# ------------------------------------------------------------
# Human-like elbow projector (v6 closed-form geometric)
#
# ✔ link2 = shoulder
# ✔ link6 = wrist
# ✔ Soechting regression (4 parameters)
# ✔ geometric elbow construction
# ✔ joint1–4 solve wrist
# ✔ joint5–6 compensate TCP
# ✔ no nullspace branch ambiguity
# ------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
import mujoco


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def deg2rad(d): return d * np.pi / 180.0
def rad2deg(r): return r * 180.0 / np.pi


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


# ------------------------------------------------------------
# Soechting full regression (4 parameters)
# ------------------------------------------------------------

@dataclass
class SoechtingMapFull:
    def __call__(self, r_cm, phi_deg, chi_deg):
        q_ue = -4.0 + 1.10*r_cm + 0.90*phi_deg
        q_fe = 39.4 + 0.54*r_cm - 1.06*phi_deg
        q_uy = 13.2 + 0.86*chi_deg + 0.11*phi_deg
        q_fy = -10.0 + 1.08*chi_deg - 0.35*phi_deg
        return q_ue, q_fe, q_uy, q_fy


# ------------------------------------------------------------
# Main projector
# ------------------------------------------------------------

class HumanElbowProjector:

    def __init__(
        self,
        arm_joint_names,
        shoulder_body="robot0_link2",
        elbow_body="robot0_link4",
        wrist_body="robot0_link6",
        tcp_body="gripper0_eef",
        upper_arm_len_m=0.316,
        forearm_len_m=0.384,
        map_fn=None,
    ):

        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body = elbow_body
        self.wrist_body = wrist_body
        self.tcp_body = tcp_body

        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m

        self.map_fn = map_fn if map_fn else SoechtingMapFull()

        self.ik_iters = 80
        self.damping = 1e-3
        self.step_clip = 0.1

        # --- weights ---
        self.w_tcp   = 30.0
        self.w_elbow = 4.0
        self.w_wrist = 0.5

    # ------------------------------------------------------------

    def bind(self, sim):
        model = sim.model
        data = sim.data
        if hasattr(model,"_model"): model = model._model
        if hasattr(data,"_data"): data = data._data

        self.model = model
        self.data = data

        self.qpos_adrs = []
        self.dof_adrs = []

        for jn in self.arm_joint_names:
            jid = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,jn)
            self.qpos_adrs.append(model.jnt_qposadr[jid])
            self.dof_adrs.append(model.jnt_dofadr[jid])

        self.qpos_adrs = np.array(self.qpos_adrs)
        self.dof_adrs = np.array(self.dof_adrs)

        self.shoulder_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.shoulder_body)
        self.elbow_id    = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.elbow_body)
        self.wrist_id    = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.wrist_body)
        self.tcp_id      = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.tcp_body)


    # ------------------------------------------------------------
    # Compute elbow geometrically from Soechting
    # ------------------------------------------------------------

    def compute_elbow_target(self, ps, pw_current):

        # ----------------------------
        # basic geometry
        # ----------------------------
        v = pw_current - ps
        d = np.linalg.norm(v)
        if d < 1e-8:
            return None

        v_unit = v / d

        # two-sphere center
        c = ps + (self.L1**2 - self.L2**2 + d**2)/(2*d) * v_unit
        r_c = np.sqrt(max(self.L1**2 - np.linalg.norm(c-ps)**2, 0))

        # ----------------------------
        # build stable human frame
        # ----------------------------
        world_up = np.array([0,0,1.0])

        forward = v_unit

        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-8:
            right = np.cross(forward, np.array([1,0,0]))

        right /= np.linalg.norm(right)

        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        # ----------------------------
        # Soechting elevation (only magnitude)
        # ----------------------------
        R_sh = self.data.xmat[self.shoulder_id].reshape(3,3)
        pw_local = R_sh.T @ v
        dx, dy, dz = pw_local

        r_cm = np.linalg.norm(pw_local) * 100.0
        chi = np.degrees(np.arctan2(dx, dy))
        phi = np.degrees(np.arctan2(dz, dy))

        q_ue, q_fe, q_uy, q_fy= self.map_fn(r_cm, phi, chi)

        q_ue = np.radians(q_ue)

        # elevation angle mapped to hemisphere
        elev = np.sin(q_ue)

        # ----------------------------
        # build elbow direction
        # ----------------------------
        candidate = r_c * (elev * up + np.sqrt(1 - elev**2) * right)

        pe = c + candidate

        # ----------------------------
        # force upward hemisphere
        # ----------------------------
        if np.dot(pe - ps, world_up) < 0:
            pe = c - candidate

        return pe


    # ------------------------------------------------------------
    # Main projection
    # ------------------------------------------------------------

    def project(self, sim_or_model, qpos_in=None, return_debug=True):

        if isinstance(sim_or_model, tuple):
            model,data = sim_or_model
        else:
            model = sim_or_model.model
            data  = sim_or_model.data

        if hasattr(model,"_model"): model = model._model
        if hasattr(data,"_data"): data = data._data

        q = data.qpos.copy()

        if qpos_in is not None:
            q[self.qpos_adrs] = qpos_in

        q_ref = q[self.qpos_adrs].copy()   # soft posture reference

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        p_tcp_target   = data.xpos[self.tcp_id].copy()
        p_wrist_demo   = data.xpos[self.wrist_id].copy()

        for _ in range(self.ik_iters):

            data.qpos[:] = q
            mujoco.mj_forward(model,data)

            ps        = data.xpos[self.shoulder_id].copy()
            p_tcp     = data.xpos[self.tcp_id].copy()
            p_wrist   = data.xpos[self.wrist_id].copy()
            p_elbow   = data.xpos[self.elbow_id].copy()

            # ----------------------------------------
            # recompute Soechting elbow using CURRENT wrist
            # ----------------------------------------
            pe_target = self.compute_elbow_target(ps, p_wrist)
            if pe_target is None:
                break

            # ----------------------------------------
            # errors
            # ----------------------------------------
            e_tcp   = p_tcp_target - p_tcp
            e_elbow = pe_target    - p_elbow
            e_wrist = p_wrist_demo - p_wrist

            q_now = q[self.qpos_adrs]
            e_q   = q_ref - q_now

            # ----------------------------------------
            # Jacobians
            # ----------------------------------------
            J_tcp   = np.zeros((3,model.nv))
            J_elb   = np.zeros((3,model.nv))
            J_wrist = np.zeros((3,model.nv))

            mujoco.mj_jacBody(model,data,J_tcp  ,np.zeros((3,model.nv)),self.tcp_id)
            mujoco.mj_jacBody(model,data,J_elb  ,np.zeros((3,model.nv)),self.elbow_id)
            mujoco.mj_jacBody(model,data,J_wrist,np.zeros((3,model.nv)),self.wrist_id)

            J_tcp   = J_tcp[:,self.dof_adrs]
            J_elb   = J_elb[:,self.dof_adrs]
            J_wrist = J_wrist[:,self.dof_adrs]

            J_q = np.eye(len(self.dof_adrs))

            # ----------------------------------------
            # weights (tune here)
            # ----------------------------------------
            w_tcp   = 30.0
            w_elbow = 8.0
            w_wrist = 1.0
            w_q     = 0.5

            # ----------------------------------------
            # stack
            # ----------------------------------------
            J_stack = np.vstack([
                w_tcp   * J_tcp,
                w_elbow * J_elb,
                w_wrist * J_wrist,
                w_q     * J_q
            ])

            e_stack = np.hstack([
                w_tcp   * e_tcp,
                w_elbow * e_elbow,
                w_wrist * e_wrist,
                w_q     * e_q
            ]).reshape(-1,1)

            H = J_stack.T @ J_stack + self.damping*np.eye(len(self.dof_adrs))
            dq = np.linalg.solve(H, J_stack.T @ e_stack)

            dq = np.clip(dq, -self.step_clip, self.step_clip)

            q[self.qpos_adrs] += dq.flatten()

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        dbg={}
        if return_debug:
            dbg["tcp_err"] = float(
                np.linalg.norm(p_tcp_target - data.xpos[self.tcp_id])
            )
            dbg["wrist_err"] = float(
                np.linalg.norm(p_wrist_demo - data.xpos[self.wrist_id])
            )

        return q, dbg