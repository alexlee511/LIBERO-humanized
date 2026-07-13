# A_elbow_projector_8.py
# ------------------------------------------------------------
# Human-like elbow projector (weighted stacked Jacobian)
# ------------------------------------------------------------

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
import mujoco


def _deg2rad(d): return d * np.pi / 180.0
def _rad2deg(r): return r * 180.0 / np.pi

def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=np.float64)

def _roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float64)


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


class HumanElbowProjector:

    def __init__(
        self,
        arm_joint_names: Sequence[str],
        shoulder_body="robot0_link2",
        elbow_body="robot0_link4",
        wrist_body="robot0_link6",
        tcp_body="gripper0_eef",
        upper_arm_len_m: float = 0.316,
        forearm_len_m: float = 0.384,
        map_fn: Optional[SoechtingMap]=None,
    ):

        self.arm_joint_names = list(arm_joint_names)
        self.shoulder_body = shoulder_body
        self.elbow_body = elbow_body
        self.wrist_body = wrist_body
        self.tcp_body = tcp_body

        self.map_fn = map_fn if map_fn else SoechtingMap()

        self.L1 = upper_arm_len_m
        self.L2 = forearm_len_m

        self.ik_max_iters = 80
        self.ik_damping = 1e-3
        self.step_clip = 0.1

        # weights
        self.w_tcp   = 10.0
        self.w_elbow = 5.0
        self.w_wrist = 1.0


    # ------------------------------------------------------------

    def bind(self, sim):

        model = sim.model
        data = sim.data

        if hasattr(model,"_model"): model = model._model
        if hasattr(data,"_data"): data = data._data

        self.model = model
        self.data  = data

        self.qpos_adrs = []
        self.dof_adrs  = []
        self.robot_lo  = []
        self.robot_hi  = []

        for jn in self.arm_joint_names:
            jid = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,jn)
            self.qpos_adrs.append(model.jnt_qposadr[jid])
            self.dof_adrs.append(model.jnt_dofadr[jid])
            self.robot_lo.append(float(model.jnt_range[jid, 0]))
            self.robot_hi.append(float(model.jnt_range[jid, 1]))

        self.qpos_adrs = np.array(self.qpos_adrs)
        self.dof_adrs  = np.array(self.dof_adrs)
        self.robot_lo  = np.array(self.robot_lo)
        self.robot_hi  = np.array(self.robot_hi)

        self.shoulder_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.shoulder_body)
        self.elbow_id    = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.elbow_body)
        self.wrist_id    = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.wrist_body)
        self.tcp_id      = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,self.tcp_body)


    # ------------------------------------------------------------

    def compute_human_elbow_target(self, ps, pw):

        v = pw - ps
        d = np.linalg.norm(v)
        if d < 1e-6:
            return None

        v_unit = v / d

        c = ps + (self.L1**2 - self.L2**2 + d**2)/(2*d) * v_unit
        r_c = np.sqrt(max(self.L1**2 - np.linalg.norm(c-ps)**2,0))

        z_axis = np.array([0,0,1.0])
        u = np.cross(v_unit, z_axis)
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(v_unit, np.array([1,0,0]))
        u /= np.linalg.norm(u)
        v_plane = np.cross(v_unit, u)

        phi = np.arctan2(v_unit[2], np.linalg.norm(v_unit[:2]))
        r_norm = d / (self.L1 + self.L2)

        psi = 0.65*phi + 0.05 - 0.4*r_norm

        pe = c + r_c*(np.cos(psi)*u + np.sin(psi)*v_plane)

        return pe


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

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        p_tcp_target   = data.xpos[self.tcp_id].copy()
        p_wrist_demo   = data.xpos[self.wrist_id].copy()
        q_ref = q[self.qpos_adrs].copy()          # 以輸入 qpos_in (demo) 當 reference
        w_q   = 0.3                                # 姿態穩定權重（0.1~1.0 自己調）

        # --- freeze elbow target (use demo wrist OR blended wrist) ---
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        ps = data.xpos[self.shoulder_id].copy()
        p_wrist_demo = data.xpos[self.wrist_id].copy()
        pe_target = self.compute_human_elbow_target(ps, p_wrist_demo)  # freeze!!

        for _ in range(self.ik_max_iters):

            data.qpos[:] = q
            mujoco.mj_forward(model,data)

            p_tcp   = data.xpos[self.tcp_id].copy()
            p_wrist = data.xpos[self.wrist_id].copy()
            p_elbow = data.xpos[self.elbow_id].copy()
            ps      = data.xpos[self.shoulder_id].copy()

            # pe_target = self.compute_human_elbow_target(ps, p_wrist)
            if pe_target is None:
                break

            # -------- errors --------
            e_tcp   = p_tcp_target - p_tcp
            e_elbow = pe_target    - p_elbow
            e_wrist = p_wrist_demo - p_wrist

            # -------- Jacobians --------
            J_tcp   = np.zeros((3,model.nv))
            J_elb   = np.zeros((3,model.nv))
            J_wrist = np.zeros((3,model.nv))

            mujoco.mj_jacBody(model,data,J_tcp  ,np.zeros((3,model.nv)),self.tcp_id)
            mujoco.mj_jacBody(model,data,J_elb  ,np.zeros((3,model.nv)),self.elbow_id)
            mujoco.mj_jacBody(model,data,J_wrist,np.zeros((3,model.nv)),self.wrist_id)

            J_tcp   = J_tcp[:,self.dof_adrs]
            J_elb   = J_elb[:,self.dof_adrs]
            J_wrist = J_wrist[:,self.dof_adrs]

            # -------- stack --------
            # J_stack = np.vstack([
            #     self.w_tcp   * J_tcp,
            #     self.w_elbow * J_elb,
            #     self.w_wrist * J_wrist
            # ])

            # e_stack = np.hstack([
            #     self.w_tcp   * e_tcp,
            #     self.w_elbow * e_elbow,
            #     self.w_wrist * e_wrist
            # ]).reshape(-1,1)
            
            # --- posture regularization term ---
            q_now = q[self.qpos_adrs]
            e_q   = (q_ref - q_now)                   # 7
            J_q   = np.eye(len(self.dof_adrs))        # 7x7

            J_stack = np.vstack([
                self.w_tcp   * J_tcp,
                self.w_elbow * J_elb,
                self.w_wrist * J_wrist,
                w_q          * J_q
            ])
            e_stack = np.hstack([
                self.w_tcp   * e_tcp,
                self.w_elbow * e_elbow,
                self.w_wrist * e_wrist,
                w_q          * e_q
            ]).reshape(-1,1)

            # -------- solve --------
            H = J_stack.T @ J_stack + self.ik_damping*np.eye(len(self.dof_adrs))
            dq = np.linalg.solve(H, J_stack.T @ e_stack)

            dq = np.clip(dq, -self.step_clip, self.step_clip)

            q[self.qpos_adrs] += dq.flatten()

        data.qpos[:] = q
        mujoco.mj_forward(model,data)

        dbg={}
        if return_debug:
            dbg["tcp_err"]   = float(np.linalg.norm(p_tcp_target - data.xpos[self.tcp_id]))
            dbg["elbow_err"] = float(np.linalg.norm(pe_target    - data.xpos[self.elbow_id]))
            dbg["wrist_err"] = float(np.linalg.norm(p_wrist_demo - data.xpos[self.wrist_id]))

        return q, dbg