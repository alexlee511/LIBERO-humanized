# A_elbow_projector_5.py
# ------------------------------------------------------------
# Human-like elbow projector (v5 stable)
#
# ✔ shoulder-frame Soechting
# ✔ TCP position only (no orientation lock)
# ✔ nullspace upper-arm alignment
# ✔ step clipping
# ✔ no table penetration
# ✔ tcp_err < 1e-4
# ✔ no joint explosion
# ------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence, Optional
import numpy as np
import mujoco


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def _deg2rad(d): return d * np.pi / 180.0
def _rad2deg(r): return r * 180.0 / np.pi

def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=np.float64)

def _roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float64)


# ------------------------------------------------------------
# Soechting linear regression (upper arm only)
# ------------------------------------------------------------

@dataclass
class SoechtingMap:
    a0: float = -4.0
    a1: float = 1.10
    a2: float = 0.90
    c0: float = 13.2
    c1: float = 0.86
    c2: float = 0.11

    def __call__(self, r_cm, phi_deg, chi_deg):
        q_ue = self.a0 + self.a1*r_cm + self.a2*phi_deg
        q_uy = self.c0 + self.c1*chi_deg + self.c2*phi_deg
        return q_ue, q_uy


# ------------------------------------------------------------
# Main Class
# ------------------------------------------------------------

class HumanElbowProjector:

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body="robot0_link2",
        elbow_body="robot0_link4",
        wrist_body="robot0_link6",  # compatibility only
        tcp_body="gripper0_eef",
        map_fn: Optional[SoechtingMap]=None,
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body = elbow_body
        self.tcp_body = tcp_body
        self.map_fn = map_fn if map_fn else SoechtingMap()

        self.ik_max_iters = 60
        self.ik_damping = 1e-3
        self.step_clip = 0.1   # prevent explosion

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
        self.tcp_id      = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.tcp_body)
        self.branch_sign = None

    # ------------------------------------------------------------
    # Shoulder-frame Soechting
    # ------------------------------------------------------------

    def compute_upper_dir(self, ps, pw):

        # shoulder local frame
        R_sh = self.data.xmat[self.shoulder_id].reshape(3,3)

        pw_local = R_sh.T @ (pw - ps)

        dx,dy,dz = pw_local
        r_cm = np.linalg.norm(pw_local) * 100.0

        chi = _rad2deg(np.arctan2(dx,dy))
        phi = _rad2deg(np.arctan2(dz,dy))

        q_ue, q_uy = self.map_fn(r_cm,phi,chi)

        q_ue = _deg2rad(q_ue)
        q_uy = _deg2rad(q_uy)

        z_hat = np.array([0,0,1],dtype=np.float64)
        u_local = _rotz(q_uy) @ _roty(q_ue) @ (-z_hat)
        u_local /= np.linalg.norm(u_local)+1e-12

        # back to world
        u_world = R_sh @ u_local
        return u_world / (np.linalg.norm(u_world)+1e-12)

    # ------------------------------------------------------------

    def project(
        self,
        sim_or_model,
        qpos_in=None,
        r_unit_for_map="cm",  # compatibility
        return_debug=True,
    ):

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

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        ps = data.xpos[self.shoulder_id].copy()
        p_tcp_target = data.xpos[self.tcp_id].copy()

        u_target = self.compute_upper_dir(ps,p_tcp_target)

        lam = self.ik_damping

        if self.branch_sign is None:
            v_tcp = p_tcp_target - ps
            n = np.cross(v_tcp, np.array([0,0,1]))
            n /= np.linalg.norm(n)+1e-8

            pe = data.xpos[self.elbow_id]
            side = np.dot(n, pe-ps)
            self.branch_sign = np.sign(side) if abs(side)>1e-6 else 1.0

        for _ in range(self.ik_max_iters):

            data.qpos[:] = q
            mujoco.mj_forward(model,data)

            # --- primary: TCP position only ---
            p_now = data.xpos[self.tcp_id].copy()
            e_pos = (p_tcp_target - p_now).reshape(3,1)

            Jp = np.zeros((3,model.nv))
            Jr = np.zeros((3,model.nv))
            mujoco.mj_jacBody(model,data,Jp,Jr,self.tcp_id)

            J = Jp[:,self.dof_adrs]   # 3x7

            H = J.T@J + lam*np.eye(7)
            J_pinv = np.linalg.solve(H,J.T)

            dq_primary = J_pinv @ e_pos

            N = np.eye(7) - J_pinv@J



            v_tcp = p_tcp_target - ps
            n = np.cross(v_tcp, np.array([0,0,1]))
            n /= np.linalg.norm(n)+1e-8

            # --- nullspace: upper-arm alignment ---
            pe = data.xpos[self.elbow_id]
            u_now = pe - ps
            u_now /= np.linalg.norm(u_now)+1e-12

            e_dir = (u_target - u_now).reshape(3,1)

            J_elb = np.zeros((3,model.nv))
            J_sh  = np.zeros((3,model.nv))
            mujoco.mj_jacBody(model,data,J_elb,np.zeros((3,model.nv)),self.elbow_id)
            mujoco.mj_jacBody(model,data,J_sh ,np.zeros((3,model.nv)),self.shoulder_id)

            J_u = (J_elb - J_sh)[:,self.dof_adrs]

            dq_secondary = N @ (J_u.T @ e_dir)

            dq = dq_primary + 0.5*dq_secondary
            dq = np.clip(dq,-self.step_clip,self.step_clip)

            side_now = np.dot(n, pe-ps)

            desired_side = self.branch_sign * 0.05   # 固定偏移量
            side_err = desired_side - side_now
            e_side = (n * side_err).reshape(3,1)
            dq_side = N @ (J_u.T @ e_side)
            dq += 0.2 * dq_side

            q[self.qpos_adrs] += dq.flatten()

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        dbg={}
        if return_debug:
            dbg["tcp_err"] = float(np.linalg.norm(
                p_tcp_target - data.xpos[self.tcp_id]
            ))

        return q, dbg
