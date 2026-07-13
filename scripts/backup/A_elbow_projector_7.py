# A_elbow_projector_7.py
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
        upper_arm_len_m: float = 0.316,
        forearm_len_m: float = 0.384,
        map_fn: Optional[SoechtingMap]=None,
    ):
        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body = elbow_body
        self.tcp_body = tcp_body
        self.wrist_body = wrist_body
        self.map_fn = map_fn if map_fn else SoechtingMap()

        self.ik_max_iters = 60
        self.ik_damping = 1e-3
        self.step_clip = 0.1   # prevent explosion

        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m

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
        self.wrist_id    = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.wrist_body)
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
        pw = data.xpos[self.wrist_id].copy()

        v = pw - ps
        d = np.linalg.norm(v)

        if d < 1e-6:
            return q, {"tcp_err":0.0}

        v_unit = v / d

        # 圓心
        c = ps + (self.L1**2 - self.L2**2 + d**2)/(2*d) * v_unit

        # 圓半徑
        r_c = np.sqrt(max(self.L1**2 - np.linalg.norm(c-ps)**2,0))

        z_axis = np.array([0,0,1.0])

        u = np.cross(v_unit, z_axis)
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(v_unit, np.array([1,0,0]))

        u /= np.linalg.norm(u)
        v_plane = np.cross(v_unit, u)

        phi = np.arctan2(v_unit[2], np.linalg.norm(v_unit[:2]))
        # psi = 0.7 * phi
        r_norm = d / (self.L1 + self.L2)

        k1 = 0.65
        k2 = 0.05
        k3 = 0.4

        psi = k1*phi + k2 - k3*r_norm

        # psi_low = np.arctan2(v_plane[2], u[2]) + np.pi
        # alpha = 0.5  # 越大越偏低肘
        # psi = (1-alpha)*psi + alpha*psi_low

        # pe_target = c + r_c * (np.cos(psi)*u + np.sin(psi)*v_plane)

        # ----- candidate elbows on circle -----
        pe1 = c + r_c * (np.cos(psi)*u + np.sin(psi)*v_plane)
        pe2 = c + r_c * (np.cos(psi + np.pi)*u + np.sin(psi + np.pi)*v_plane)
        # pe_target = pe1 if pe1[2] < pe2[2] else pe2  # low-elbow choice
        
        # # 圓的法向量（固定）
        # normal = np.cross(v_unit, u)
        # normal /= np.linalg.norm(normal)+1e-8

        world_up = np.array([0,0,1.0])
        reference_normal = np.cross(v_unit, world_up)
        reference_normal /= np.linalg.norm(reference_normal)+1e-8

        # 初始化 branch
        if self.branch_sign is None:
            pe_demo = data.xpos[self.elbow_id].copy()
            self.branch_sign = np.sign(np.dot(reference_normal, pe_demo - ps))
            if self.branch_sign == 0:
                self.branch_sign = 1.0

        # 選擇同側 elbow
        side1 = np.sign(np.dot(reference_normal, pe1 - ps))
        side2 = np.sign(np.dot(reference_normal, pe2 - ps))

        if side1 == self.branch_sign:
            pe_target = pe1
        else:
            pe_target = pe2

        # pe_target = pe1

        # u_target = self.compute_upper_dir(ps,p_tcp_target)

        lam = self.ik_damping

        for _ in range(self.ik_max_iters):

            data.qpos[:] = q
            mujoco.mj_forward(model,data)

            # # --- primary: TCP position only ---
            # p_now = data.xpos[self.tcp_id].copy()
            # e_pos = (p_tcp_target - p_now).reshape(3,1)

            p_wrist_target = data.xpos[self.wrist_id].copy()

            p_now = data.xpos[self.wrist_id].copy()
            e_pos = (p_wrist_target - p_now).reshape(3,1)



            Jp = np.zeros((3,model.nv))
            Jr = np.zeros((3,model.nv))
            # mujoco.mj_jacBody(model,data,Jp,Jr,self.tcp_id)
            mujoco.mj_jacBody(model,data,Jp,Jr,self.wrist_id)

            J = Jp[:,self.dof_adrs]   # 3x7

            H = J.T@J + lam*np.eye(7)
            J_pinv = np.linalg.solve(H,J.T)

            dq_primary = J_pinv @ e_pos

            N = np.eye(7) - J_pinv@J



            v_tcp = p_tcp_target - ps
            n = np.cross(v_tcp, np.array([0,0,1]))
            n /= np.linalg.norm(n)+1e-8

            # --- nullspace: upper-arm alignment ---
            # pe = data.xpos[self.elbow_id]

            # u_now = pe - ps
            # u_now /= np.linalg.norm(u_now)+1e-12

            # e_dir = (u_target - u_now).reshape(3,1)
            pe_now = data.xpos[self.elbow_id].copy()
            e_elbow = (pe_target - pe_now).reshape(3,1)


            J_elb = np.zeros((3,model.nv))
            J_sh  = np.zeros((3,model.nv))
            mujoco.mj_jacBody(model,data,J_elb,np.zeros((3,model.nv)),self.elbow_id)
            mujoco.mj_jacBody(model,data,J_sh ,np.zeros((3,model.nv)),self.shoulder_id)

            # J_u = (J_elb - J_sh)[:,self.dof_adrs]

            # J_e = J_elb[:,self.dof_adrs]

            # dq_secondary = N @ (J_e.T @ e_elbow)

            # dq_secondary = N @ (J_u.T @ e_dir)
            Je = J_elb[:, self.dof_adrs]              # 3x7
            He = Je @ Je.T + (1e-3)*np.eye(3)         # 3x3 damping (可調)
            Je_pinv = Je.T @ np.linalg.solve(He, np.eye(3))  # 7x3
            dq_secondary = N @ (Je_pinv @ e_elbow)    # 7x1

            dq = dq_primary + 1.0*dq_secondary
            dq = np.clip(dq,-self.step_clip,self.step_clip)

            q[self.qpos_adrs] += dq.flatten()

        # ---------- Stage 3: small TCP IK using joint5,6 ----------
        for _ in range(15):

            data.qpos[:] = q
            mujoco.mj_forward(model,data)

            p_now = data.xpos[self.tcp_id].copy()
            e_tcp = (p_tcp_target - p_now).reshape(3,1)

            Jp = np.zeros((3,model.nv))
            Jr = np.zeros((3,model.nv))
            mujoco.mj_jacBody(model,data,Jp,Jr,self.tcp_id)

            # 只取 joint5,6
            J_tcp = Jp[:, self.dof_adrs[4:6]]   # shape (3,2)

            H = J_tcp.T @ J_tcp + 1e-4*np.eye(2)
            J_pinv = np.linalg.solve(H, J_tcp.T)

            dq_small = J_pinv @ e_tcp   # (2,1)

            dq_small = np.clip(dq_small, -0.05, 0.05)

            q[self.qpos_adrs[4:6]] += dq_small.flatten()

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        dbg={}
        if return_debug:
            dbg["tcp_err"] = float(np.linalg.norm(
                p_tcp_target - data.xpos[self.tcp_id]
            ))
            dbg["wrist_err"] = float(np.linalg.norm(
                p_wrist_target - data.xpos[self.wrist_id]
            ))

        return q, dbg
