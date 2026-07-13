#A_libero_joint_replay.py
import argparse
import time
import h5py
import numpy as np
import cv2
import mujoco
import os

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv

import robosuite as suite
from robosuite.controllers import load_controller_config
import robosuite.utils.transform_utils as TU

def print_h5_tree(f):
    def _v(name, obj):
        if isinstance(obj, h5py.Dataset):
            print("DS:", name, obj.shape, obj.dtype)
        else:
            print("GR:", name)
    f.visititems(_v)

def load_demo(hdf5_path: str, demo_index: int):
    f = h5py.File(hdf5_path, "r")
    # print_h5_tree(f)
    d = f["data"][f"demo_{demo_index}"] 
    obs = d["obs"]
    states = np.array(d["states"]) if "states" in d else None
    actions = np.array(d["actions"]) if "actions" in d else None
    joint_states   = np.array(obs["joint_states"]) if "joint_states" in obs else None  # (T,7)
    gripper_states = np.array(obs["gripper_states"]) if "gripper_states" in obs else None  # (T,2)

    return f, d, states, actions, joint_states, gripper_states


def infer_task_name_from_filename(hdf5_path: str):
    # 你的檔名格式：.../KITCHEN_SCENE3_xxx_demo.hdf5
    base = hdf5_path.split("/")[-1]
    if base.endswith("_demo.hdf5"):
        base = base[: -len("_demo.hdf5")]
    # demo 檔名通常就是 task_name
    return base


def find_task_index(benchmark, task_name: str):
    # benchmark.get_task_names() 是 instance method，benchmark 必須是已實例化物件
    names = benchmark.get_task_names()
    # LIBERO 任務名大小寫通常一致；保險做 normalize
    task_name_norm = task_name.strip()
    for i, n in enumerate(names):
        if n == task_name_norm:
            return i
    # fallback: case-insensitive
    for i, n in enumerate(names):
        if n.lower() == task_name_norm.lower():
            return i
    raise ValueError(f"Task name not found in suite. task_name={task_name_norm}")


def print_mujoco_model_info(env):
    sim = env.sim
    model = sim.model

    nq = getattr(model, "nq", None)
    nv = getattr(model, "nv", None)
    nu = getattr(model, "nu", None)

    print(f"[MuJoCo] nq={nq}, nv={nv}, nu={nu}")

    # actuator names (works for mujoco-py style: model.actuator_names)
    act_names = None
    if hasattr(model, "actuator_names"):
        act_names = list(model.actuator_names)

    if act_names is None:
        # fallback: some wrappers store names differently
        act_names = []
        if nu is not None:
            for i in range(int(nu)):
                # best-effort: may not exist on all backends
                name = None
                if hasattr(model, "id2name"):
                    try:
                        name = model.id2name(i, "actuator")
                    except Exception:
                        name = None
                act_names.append(name if name is not None else f"actuator_{i}")

    print("[MuJoCo] actuators:")
    for i, n in enumerate(act_names):
        print(f"  {i:02d}: {n}")

def iter_env_layers(env, max_depth=20):
    """
    Yield env layers from outermost to innermost by following common wrapper attributes.
    Works for robosuite / gym-style wrappers / custom wrappers.
    """
    seen = set()
    cur = env
    for depth in range(max_depth):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        yield depth, cur

        # Common wrapper pointers (try in this order)
        next_env = None
        for attr in ["env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"]:
            if hasattr(cur, attr):
                cand = getattr(cur, attr)
                # avoid properties that return self or None
                if cand is not None and cand is not cur:
                    next_env = cand
                    break
        if next_env is None:
            break
        cur = next_env


def patch_viewer_size(env, width=640, height=480):
    """Monkey-patch the OpenCVRenderer viewer to use a smaller window."""
    for _, e in iter_env_layers(env):
        viewer = getattr(e, "viewer", None)
        if viewer is not None and hasattr(viewer, "width") and hasattr(viewer, "height"):
            viewer.width = width
            viewer.height = height
            print(f"[Info] Patched viewer size to {width}x{height}")
            return
    print("[Warn] Could not find viewer to patch size.")


def safe_render(env):
    # try current env first
    if hasattr(env, "render"):
        try:
            return env.render()
            
        except TypeError:
            # some env.render(mode=...) style
            try:
                return env.render(mode="human")
            except Exception:
                pass

    # try inner layers
    for _, e in iter_env_layers(env):
        if hasattr(e, "render"):
            try:
                # print("here")
                return e.render()
            except TypeError:
                try:
                    return e.render(mode="human")
                except Exception:
                    continue
    return None

def print_renderer_info(env):
    print("=== Env wrapper chain ===")
    for depth, e in iter_env_layers(env):
        cls = f"{type(e).__module__}.{type(e).__name__}"
        has_r = getattr(e, "has_renderer", None)
        has_off = getattr(e, "has_offscreen_renderer", None)
        rmode = getattr(e, "render_mode", None)

        print(f"[{depth}] {cls}")
        print(f"     has_renderer={has_r}  has_offscreen_renderer={has_off}  render_mode={rmode}")

    # Also print useful robosuite fields if they exist
    print("=== Extra hints ===")
    for name in ["renderer", "renderer_type", "camera_name", "camera_names"]:
        val = getattr(env, name, None)
        if val is not None:
            print(f"{name} =", val)


def get_base_env(env):
    cur = env
    for attr in ["env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"]:
        while hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if nxt is None or nxt is cur:
                break
            cur = nxt
    return cur


def dump_render_handles(env):
    print("=== dump_render_handles ===")
    for depth, e in iter_env_layers(env):
        prefix = f"[{depth}] {type(e).__module__}.{type(e).__name__}"

        for attr in ["viewer", "_viewer", "sim", "mjpy_sim", "_sim"]:
            if hasattr(e, attr):
                v = getattr(e, attr)
                if v is None:
                    continue
                print(prefix, "has", attr, "->", type(v))

        # 如果有 viewer / _viewer，順便列它裡面可用的欄位
        for vname in ["viewer", "_viewer"]:
            v = getattr(e, vname, None)
            if v is not None:
                cand = [a for a in dir(v) if "window" in a.lower() or "glfw" in a.lower()]
                print(prefix, f"{vname} attrs(window/glfw-like) =", cand[:50])


def get_panda_arm_qpos_indices(sim):
    model = sim.model
    arm_joint_names = [f"robot0_joint{i}" for i in range(1, 8)]  # <-- 你環境實際名稱
    idx = []
    for jn in arm_joint_names:
        jid = model.joint_name2id(jn)
        adr = model.jnt_qposadr[jid]
        idx.append(int(adr))
    return idx  # len=7

def get_gripper_qpos_indices(sim):
    model = sim.model
    names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]  # <-- 你環境實際名稱
    idx = []
    for jn in names:
        jid = model.joint_name2id(jn)
        adr = model.jnt_qposadr[jid]
        idx.append(int(adr))
    return idx  # len=2


def gripper_qpos_to_width(gripper_qpos):
    arr = np.asarray(gripper_qpos, dtype=np.float32)
    if arr.shape[-1] != 2:
        raise ValueError(f"Expected gripper qpos with last dim 2, got shape {arr.shape}")
    return np.abs(arr[..., 0] - arr[..., 1]).astype(np.float32)


def _read_existing_original_replay_lines(success_path: str):
    if not os.path.isfile(success_path):
        return []

    lines_to_keep = []
    in_orig_block = False
    with open(success_path, "r", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped == "# original demo replay":
                in_orig_block = True
                lines_to_keep.append(line if line.endswith("\n") else line + "\n")
                continue
            if in_orig_block:
                if stripped.startswith("demo_replay_"):
                    lines_to_keep.append(line if line.endswith("\n") else line + "\n")
                    continue
                break
    return lines_to_keep

def unwrap_mj(sim):
    """
    Return (raw_model, raw_data, forward_fn, qpos_array) that works across robosuite wrappers.

    forward_fn always uses mujoco.mj_forward(raw_model, raw_data) to avoid wrapper forward() issues.
    """

    # helper to peel wrapper objects
    def raw_model_of(m):
        if m is None:
            return None
        # robosuite model wrapper often stores in _model
        if hasattr(m, "_model"):
            return m._model
        return m

    def raw_data_of(d):
        if d is None:
            return None
        # robosuite data wrapper often stores in _data
        if hasattr(d, "_data"):
            return d._data
        return d

    # Try common locations for inner mujoco sim
    candidates = [sim]
    for attr in ["sim", "_sim", "_mj_sim"]:
        if hasattr(sim, attr):
            candidates.append(getattr(sim, attr))

    raw_model = raw_data = None

    for s in candidates:
        m = getattr(s, "model", None) or getattr(s, "_model", None)
        d = getattr(s, "data", None) or getattr(s, "_data", None)
        rm = raw_model_of(m)
        rd = raw_data_of(d)
        if rm is not None and rd is not None:
            raw_model, raw_data = rm, rd
            break

    if raw_model is None or raw_data is None:
        raise RuntimeError(f"Cannot unwrap raw mujoco model/data from sim={type(sim)}")

    forward_fn = lambda: mujoco.mj_forward(raw_model, raw_data)

    # qpos array reference (always from raw_data)
    qpos = raw_data.qpos
    return raw_model, raw_data, forward_fn, qpos

def resolve_mj_handles(sim):
    """
    robososuite MjSim: only guarantees get_state / set_state / forward
    We return (get_state, set_state, forward) to do kinematic replay safely.
    """
    get_state = getattr(sim, "get_state", None)
    set_state = getattr(sim, "set_state", None)
    fwd = getattr(sim, "forward", None)

    if not callable(get_state) or not callable(set_state):
        raise AttributeError(
            f"sim does not support get_state/set_state. sim={type(sim)} "
            f"attrs={ [a for a in dir(sim) if a in ['data','model','qpos','qvel','forward','get_state','set_state']] }"
        )
    if not callable(fwd):
        # some versions might not expose forward, but most do
        fwd = None

    return get_state, set_state, fwd


# def set_qpos(sim, arm_qpos_idx, grip_qpos_idx, q_arm7, q_grip2, zero_vel=True):
#     # ✅ 這版 robosuite binding：用 sim.data / sim.model
#     data = sim.data

#     # 1) 一次把所有 qpos 寫完
#     for i, adr in enumerate(arm_qpos_idx):
#         data.qpos[adr] = float(q_arm7[i])
#     for i, adr in enumerate(grip_qpos_idx):
#         data.qpos[adr] = float(q_grip2[i])

#     # 2) 通常要把速度清掉，不然下一次 forward / renderer 看到的會怪
#     if zero_vel:
#         data.qvel[:] = 0.0


def get_action_bounds(env):
    """
    Robustly extract action bounds (low/high) from LIBERO/robosuite wrappers.

    Returns:
        low (np.ndarray), high (np.ndarray)
    Raises:
        AttributeError if cannot resolve.
    """
    # 1) Gym-style: env.action_space
    for obj in [env] + [getattr(env, "env", None), getattr(env, "_env", None), getattr(env, "unwrapped", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_space"):
            space = obj.action_space
            if hasattr(space, "low") and hasattr(space, "high"):
                low = np.array(space.low, dtype=np.float32)
                high = np.array(space.high, dtype=np.float32)
                return low, high

    # 2) robosuite-style fields (version dependent)
    # Sometimes: env.action_limits -> (low, high) or [[low],[high]]
    for obj in [env, getattr(env, "env", None), getattr(env, "_env", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_limits"):
            al = getattr(obj, "action_limits")
            try:
                al = np.array(al, dtype=np.float32)
                if al.shape[0] == 2:
                    low, high = al[0], al[1]
                    return low, high
            except Exception:
                pass

    # 3) Last resort: infer by dimension and assume [-1,1]
    # (not ideal but lets you run)
    for obj in [env, getattr(env, "env", None), getattr(env, "_env", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_dim"):
            dim = int(getattr(obj, "action_dim"))
            low = -np.ones(dim, dtype=np.float32)
            high = np.ones(dim, dtype=np.float32)
            return low, high

    raise AttributeError("Cannot find action bounds: no action_space/ action_limits/ action_dim found in env wrapper chain.")


def get_joint_qpos_from_base_env(base_env):
    """
    Returns 7-dim Panda arm qpos from robosuite base_env.sim.data.qpos using joint names.
    Works with robot0_joint1..robot0_joint7 naming (你 log 裡就是這套命名).
    """
    sim = base_env.sim
    model = sim.model
    data = sim.data

    jnames = [f"robot0_joint{i}" for i in range(1, 8)]
    q = []
    for jn in jnames:
        adr = model.get_joint_qpos_addr(jn)   # robosuite binding_utils.MjModel method
        # hinge joint => int
        if isinstance(adr, (int, np.integer)):
            q.append(float(data.qpos[adr]))
        else:
            # just in case
            q.append(float(data.qpos[adr[0]]))
    return np.array(q, dtype=np.float32)

def try_print_controller_configs():
    candidates = ["JOINT_POSITION", "JOINT_VELOCITY", "OSC_POSE", "OSC_POSITION", "IK_POSE", "IK_POSITION"]
    ok = []
    for name in candidates:
        try:
            cfg = load_controller_config(default_controller=name)
            ok.append(name)
        except Exception:
            pass
    print("[Info] controller candidates that load_controller_config accepts:", ok)


def get_robot_and_controller(base_env):
    # robosuite env usually has robots list
    robot = base_env.robots[0]
    ctrl = getattr(robot, "controller", None)
    return robot, ctrl


def get_joint_range(model, joint_name):
    """
    Return (low, high) for a joint from MuJoCo model.jnt_range.
    Works for hinge/slide joints.
    """
    jid = model.joint_name2id(joint_name)
    low, high = model.jnt_range[jid]
    return float(low), float(high)


# def gripper_target_to_cmd(sim, grip_joint_names, g_target_2):
#     """
#     Convert 2-finger target qpos -> 1D normalized cmd in [-1,1].
#     We'll map mean finger qpos into [-1,1] using joint range mid/half-range.
#     """
#     model = sim.model
#     # assume both fingers share same range; use finger1 range
#     low, high = get_joint_range(model, grip_joint_names[0])
#     mid = 0.5 * (low + high)
#     half = 0.5 * (high - low) + 1e-8

#     g_des = float(np.mean(g_target_2))
#     cmd = (g_des - mid) / half
#     cmd = float(np.clip(cmd, -1.0, 1.0))
#     return cmd

def joints_target_to_action(
    sim,
    base_env,
    raw_data,            # ✅ 新增：MuJoCo raw data
    arm_qpos_idx,
    q_target_7,
    dq_max_demo,
    g_cmd,          # ✅ 這是 delta cmd (normalized)
    action_dim,
    Kp=1.0,
    dq_target=None,  # feedforward: q_human[t+1] - q_human[t], shape (7,)
    lead_compensation=0.0,  # lead gain K_lead: target += K_lead * (q[t+1]-q[t])
    dq_lead=None,    # q_human[t+1] - q_human[t] for lead compensation
    per_joint_lead_gains=None,  # (7,) array of per-joint lead gains; overrides scalar lead_compensation
):
    """
    Build normalized action for JOINT_POSITION controller:
      action[:7] = normalized dq in [-1,1]
      action[7]  = gripper cmd in [-1,1]
    
    If dq_target is provided (feedforward mode):
      u = (Kp * dq_des + dq_target) / dq_max
    This anticipates where the target will be next frame,
    reducing steady-state tracking error for moving targets.
    """
    robot, ctrl = get_robot_and_controller(base_env)

    # current q from sim.data
    # q_cur = np.array([sim.data.get_joint_qpos(jn) for jn in arm_joint_names], dtype=np.float32)
    # ✅ 不用 sim.get_state()、不用 sim.data
    q_cur = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)

    # desired delta
    dq_des = np.array(q_target_7, dtype=np.float32) - q_cur

    # controller scaling: output_max is usually per-dim dq max per step (in robot joint space)
    # If not available, fallback to a conservative 0.05 rad / step
    if ctrl is not None and hasattr(ctrl, "output_max"):
        dq_max = np.array(ctrl.output_max, dtype=np.float32).reshape(-1)
        dq_max = dq_max[:7]
        dq_max = np.maximum(dq_max, 1e-6)
    else:
        dq_max = np.ones(7, dtype=np.float32) * 0.05

    # Kp > 1 commands overshoot so the PD controller converges faster.
    # goal_qpos = q_cur + Kp * (q_target - q_cur), i.e. the controller
    # aims past the target to compensate for its own tracking lag.
    # 
    # With feedforward (dq_target != None):
    #   u = (Kp * dq_des + dq_target) / dq_max
    #   After scale_action: goal = q_cur + Kp*(q_target-q_cur) + (q_human[t+1]-q_human[t])
    #   This anticipates future target position, reducing tracking lag.
    #
    # Lead compensation (lead_compensation > 0, dq_lead != None):
    #   q_target_adjusted = q_target + K_lead * dq_lead
    #   This aims AHEAD of the current waypoint by K_lead steps, so the
    #   converged position (after α-fraction convergence) lands closer to
    #   the actual target.  Compensates for known tracking lag.
    #
    # Per-joint lead (per_joint_lead_gains is (7,) array):
    #   q_target_adj[j] = q_target[j] + K_lead_j * dq_lead[j]
    #   Each joint gets its own gain based on its observed lag.
    if dq_lead is not None:
        dq_lead_arr = np.array(dq_lead, dtype=np.float32)
        if per_joint_lead_gains is not None:
            # Per-joint lead: each joint has its own K_lead
            q_target_adj = np.array(q_target_7, dtype=np.float32) + np.array(per_joint_lead_gains, dtype=np.float32) * dq_lead_arr
            dq_des = q_target_adj - q_cur
        elif lead_compensation > 0:
            q_target_adj = np.array(q_target_7, dtype=np.float32) + lead_compensation * dq_lead_arr
            dq_des = q_target_adj - q_cur

    numerator = Kp * dq_des
    if dq_target is not None:
        numerator = numerator + np.array(dq_target, dtype=np.float32)
    u = numerator / dq_max
    u = np.clip(u, -1.0, 1.0).astype(np.float32)

    action = np.zeros(action_dim, dtype=np.float32)
    action[:7] = u
    # action[:7] = [0,0,0,0,0,0,0]
    action[7] = g_cmd.item() if hasattr(g_cmd, 'item') else float(g_cmd)

    return action

# def qpos_target_to_action_abs(sim, q_target_7, g_target_2, g_mid, g_half, action_dim):
#     model = sim.model
#     arm_joint_names = [f"robot0_joint{i}" for i in range(1, 8)]

#     lows, highs = [], []
#     for jn in arm_joint_names:
#         jid = model.joint_name2id(jn)
#         lo, hi = model.jnt_range[jid]
#         lows.append(lo); highs.append(hi)
#     lows = np.array(lows, dtype=np.float32)
#     highs = np.array(highs, dtype=np.float32)

#     mid = 0.5 * (lows + highs)
#     half = 0.5 * (highs - lows) + 1e-8
#     a_arm = np.clip((q_target_7 - mid) / half, -1.0, 1.0).astype(np.float32)

#     g_des = np.mean(g_target_2).item()
#     g_cmd = np.clip((g_des - g_mid) / g_half, -1.0, 1.0).item()

#     action = np.zeros(int(action_dim), dtype=np.float32)
#     action[:7] = a_arm
#     action[7] = g_cmd
#     return action

def estimate_dq_scale_from_demo(joint_states, actions, eps=1e-6):
    """
    Estimate per-joint dq_max such that action ~= dq / dq_max.
    Use robust median over samples where |action| is not tiny.
    """
    q = joint_states.astype(np.float32)          # (T,7)
    a = actions[:, :7].astype(np.float32)        # (T,7)  demo action
    dq = q[1:] - q[:-1]                          # (T-1,7)
    a_mid = a[:-1]                               # align

    dq_max = np.zeros(7, dtype=np.float32)
    for j in range(7):
        mask = np.abs(a_mid[:, j]) > 0.1         # ignore near-zero actions
        if np.any(mask):
            ratios = np.abs(dq[mask, j]) / (np.abs(a_mid[mask, j]) + eps)
            dq_max[j] = np.median(ratios)
        else:
            dq_max[j] = 0.05  # fallback
    # avoid too small
    dq_max = np.maximum(dq_max, 1e-4)
    return dq_max

def dq_limits_from_joint_states(joint_states, margin=2.0):
    dq = np.abs(joint_states[1:] - joint_states[:-1]).astype(np.float32)  # (T-1,7)
    # dq_lim = np.percentile(dq, q, axis=0).astype(np.float32)
    dq_lim = dq.max(axis=0)
    dq_lim = np.maximum(dq_lim, 1e-4)
    return dq_lim * margin

def _set_sim_state_from_flat(sim, flat):
    """
    Works for robosuite binding_utils MjSim:
    - Prefer sim.set_state_from_flattened(flat) if available
    - Else wrap into MjSimState (same type as sim.get_state()) and call sim.set_state(state)
    """
    flat = np.asarray(flat).ravel()

    # (1) Best path: mujoco-py style API
    if hasattr(sim, "set_state_from_flattened") and callable(sim.set_state_from_flattened):
        sim.set_state_from_flattened(flat)
        return

    # (2) Fallback: construct MjSimState (namedtuple-like)
    st0 = sim.get_state()
    StateT = type(st0)

    nq = int(sim.model.nq)
    nv = int(sim.model.nv)

    # LIBERO states 通常是 [qpos(nq), qvel(nv)]，長度 = nq+nv
    if flat.size < nq + nv:
        raise ValueError(f"state_vec too short: len={flat.size}, need >= nq+nv={nq+nv}")

    qpos = flat[:nq].copy()
    qvel = flat[nq:nq+nv].copy()

    # act / udd_state 沿用目前的（通常不在 LIBERO states 裡）
    act = getattr(st0, "act", None)
    udd = getattr(st0, "udd_state", None)
    t = getattr(st0, "time", 0.0)

    # namedtuple 可能用 positional，也可能支援 keyword；這樣寫最保險
    try:
        st = StateT(time=t, qpos=qpos, qvel=qvel, act=act, udd_state=udd)
    except TypeError:
        st = StateT(t, qpos, qvel, act, udd)

    sim.set_state(st)


def get_ee_from_state(sim, state_vec, EE_SITE="gripper0_grip_site"):
    # backup live
    st_backup = sim.get_state()

    _set_sim_state_from_flat(sim, state_vec)
    sim.forward()
    ee = sim.data.get_site_xpos(EE_SITE).copy().astype(np.float32)

    # restore live
    sim.set_state(st_backup)
    sim.forward()
    return ee

def get_ee_ori_from_state(sim, state_vec, EE_SITE="gripper0_grip_site"):
    # backup live
    st_backup = sim.get_state()

    _set_sim_state_from_flat(sim, state_vec)
    sim.forward()

    ee_ori = (
        sim.data.get_site_xmat(EE_SITE)
        .copy()
        .reshape(3, 3)
        .astype(np.float32)
    )

    # restore live
    sim.set_state(st_backup)
    sim.forward()
    return ee_ori

def so3_angle(R1, R2):
    # angle of R = R1^T R2
    R = R1.T @ R2
    trace = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return np.arccos(trace)

def get_arm_qpos_from_state(sim, state_vec, arm_qpos_idx):
    st_backup = sim.get_state()

    _set_sim_state_from_flat(sim, state_vec)
    sim.forward()

    q = sim.data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].copy().astype(np.float32)

    sim.set_state(st_backup)
    sim.forward()
    return q

def ensure_logs_initialized(logs):
    """
    Ensure logs dict has all required keys initialized as empty lists.
    Safe to call multiple times.
    """
    required_keys = {
        # time
        "t",

        # joint-level
        "q_demo",
        "q_target",
        "q_live",

        "err_live_target",
        "err_live_demo",
        "delta_target_demo",

        # action / saturation
        "action",
        "sat_ratio",

        # end-effector
        "ee_live",
        "ee_demo",
        "ee_err_live_demo",

        "ee_ori_live",
        "ee_ori_demo",
        "ee_ori_err",

        # gripper
        "g_demo",
        "g_demo_width",
        "g_cmd",
        "g_live",
        "g_live_width",
        "g_err_live_demo",
    }

    for k in required_keys:
        if k not in logs:
            logs[k] = []

def log_step_snapshot(
    logs,
    *,
    t,
    q_demo,
    q_target,
    q_live,
    err_live_target,
    err_live_demo,
    delta_target_demo,
    action,
    sat_ratio,
    ee_live,
    ee_demo,
    ee_err_live_demo,
    ee_ori_live,
    ee_ori_demo,
    ee_ori_err,
    g_demo,
    g_demo_width,
    g_cmd,
    g_live,
    g_live_width,
    g_err_live_demo,
):
    """
    Append one full timestep snapshot into logs dict.
    Assumes logs is a dict of lists.
    """
    ensure_logs_initialized(logs)

    logs["t"].append(int(t))

    # joint-level
    # logs["q_demo"].append(q_demo.copy())
    # logs["q_target"].append(q_target.copy())
    # logs["q_live"].append(q_live.copy())

    # logs["err_live_target"].append(err_live_target.copy())
    # logs["err_live_demo"].append(err_live_demo.copy())
    # logs["delta_target_demo"].append(delta_target_demo.copy())

    logs["q_demo"].append(np.asarray(q_demo, dtype=np.float32))
    logs["q_target"].append(np.asarray(q_target, dtype=np.float32))
    logs["q_live"].append(np.asarray(q_live, dtype=np.float32))

    logs["err_live_target"].append(np.asarray(err_live_target, dtype=np.float32))
    logs["err_live_demo"].append(np.asarray(err_live_demo, dtype=np.float32))
    logs["delta_target_demo"].append(np.asarray(delta_target_demo, dtype=np.float32))


    # action / saturation
    logs["action"].append(action.copy())
    logs["sat_ratio"].append(float(sat_ratio))

    # end-effector
    logs["ee_live"].append(np.asarray(ee_live, dtype=np.float32))
    logs["ee_demo"].append(np.asarray(ee_demo, dtype=np.float32))
    # logs["ee_err_live_demo"].append(float(ee_err_live_demo))
    logs["ee_err_live_demo"].append(
        np.asarray(ee_err_live_demo, dtype=np.float32).copy()
    )

    logs["ee_ori_live"].append(np.asarray(ee_ori_live, dtype=np.float32).copy())
    logs["ee_ori_demo"].append(np.asarray(ee_ori_demo, dtype=np.float32).copy())
    logs["ee_ori_err"].append(float(ee_ori_err))
    
    # gripper
    logs["g_demo"].append(np.asarray(g_demo, dtype=np.float32))
    logs["g_demo_width"].append(float(g_demo_width))
    logs["g_cmd"].append(float(g_cmd))
    logs["g_live"].append(np.asarray(g_live, dtype=np.float32))
    logs["g_live_width"].append(float(g_live_width))
    logs["g_err_live_demo"].append(float(g_err_live_demo))

def dump_joint_snapshot(logs, t_query, name_prefix=""):
    # logs["t"] 是你 append 的 t；通常跟 index 一樣，但保險起見用搜尋
    if len(logs["t"]) == 0:
        print("[dump] logs empty")
        return

    # 找到對應的 row
    try:
        idx = logs["t"].index(int(t_query))
    except ValueError:
        # fallback: 用最近的
        arr = np.array(logs["t"], dtype=np.int32)
        idx = int(np.argmin(np.abs(arr - int(t_query))))
        print(f"[dump] exact t={t_query} not found, use nearest t={logs['t'][idx]} (idx={idx})")

    q_demo = np.asarray(logs["q_demo"][idx], dtype=np.float32)  # 你要確保你存的是 demo_state
    q_tgt  = np.asarray(logs["q_target"][idx], dtype=np.float32)
    q_live = np.asarray(logs["q_live"][idx], dtype=np.float32)

    e_ld = np.asarray(logs["err_live_demo"][idx], dtype=np.float32)
    e_lt = np.asarray(logs["err_live_target"][idx], dtype=np.float32)
    d_td = np.asarray(logs["delta_target_demo"][idx], dtype=np.float32)

    sat = float(logs["sat_ratio"][idx]) if "sat_ratio" in logs else np.nan

    print("\n" + "="*90)
    print(f"{name_prefix} t={logs['t'][idx]}  (query={t_query})  sat_ratio={sat:.2f}")
    print("  columns: demo(state), target, live,  err(live-demo), err(live-target), delta(target-demo)")
    print("-"*90)

    # 每列一個 joint
    for j in range(7):
        print(
            f"j{j+1}: "
            f"demo={q_demo[j]:+.6f}  "
            f"tgt={q_tgt[j]:+.6f}  "
            f"live={q_live[j]:+.6f}   | "
            f"e_ld={e_ld[j]:+.6f}  "
            f"e_lt={e_lt[j]:+.6f}  "
            f"d_td={d_td[j]:+.6f}"
        )

    # 額外：最大誤差是哪個關節
    j_ld = int(np.argmax(np.abs(e_ld)))
    j_lt = int(np.argmax(np.abs(e_lt)))
    print("-"*90)
    print(f"max |err_live_demo|  : j{j_ld+1} = {e_ld[j_ld]:+.6f}")
    print(f"max |err_live_target|: j{j_lt+1} = {e_lt[j_lt]:+.6f}")
    print("="*90)

def dump_gripper_snapshot(logs, t_query, name_prefix=""):

    if len(logs.get("t", [])) == 0:
        print("[dump_gripper] logs empty")
        return

    # 找對應 t
    try:
        idx = logs["t"].index(int(t_query))
    except ValueError:
        arr = np.array(logs["t"], dtype=np.int32)
        idx = int(np.argmin(np.abs(arr - int(t_query))))
        print(
            f"[dump_gripper] exact t={t_query} not found, "
            f"use nearest t={logs['t'][idx]} (idx={idx})"
        )

    t = logs["t"][idx]

    g_demo = np.asarray(logs["g_demo"][idx], dtype=np.float32)       # (2,)
    g_live = np.asarray(logs["g_live"][idx], dtype=np.float32)       # (2,)

    g_demo_width = float(logs["g_demo_width"][idx])
    g_live_width = float(logs["g_live_width"][idx])
    g_err = float(logs["g_err_live_demo"][idx])
    g_cmd = float(logs["g_cmd"][idx])

    print(
        f"{name_prefix} [GRIP] t={t:03d} | "
        f"g_cmd={g_cmd:+.0f} | "
        f"demo=[{g_demo[0]:+.6f},{g_demo[1]:+.6f}] "
        f"live=[{g_live[0]:+.6f},{g_live[1]:+.6f}] "
        f"w_d={g_demo_width:+.6f} | "
        f"w_l={g_live_width:+.6f} | "
        f"err={g_err:+.6f}"
    )

def dump_logs_to_txt(logs, filepath, float_fmt="+.6f"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def fmt_arr(a):
        return "[" + ",".join(f"{x:{float_fmt}}" for x in a) + "]"

    with open(filepath, "w") as f:
        f.write("# === Replay Log ===\n")
        f.write("# t | g_cmd | g_demo(L,R) | g_demo_w | g_live(L,R) | g_live_w | g_err | sat_ratio\n")

        for i in range(len(logs["t"])):
            t = logs["t"][i]

            g_cmd = logs["g_cmd"][i]
            g_demo = np.asarray(logs["g_demo"][i]).flatten()
            g_demo_w = logs["g_demo_width"][i]

            g_live = np.asarray(logs["g_live"][i]).flatten()
            g_live_w = logs["g_live_width"][i]

            g_err = logs["g_err_live_demo"][i]
            sat = logs["sat_ratio"][i]

            line = (
                f"t={t:03d} | "
                f"g_cmd={g_cmd:+.0f} | "
                f"g_demo=({g_demo[0]:{float_fmt}},{g_demo[1]:{float_fmt}}) | "
                f"g_demo_w={g_demo_w:{float_fmt}} | "
                f"g_live=({g_live[0]:{float_fmt}},{g_live[1]:{float_fmt}}) | "
                f"g_live_w={g_live_w:{float_fmt}} | "
                f"g_err={g_err:{float_fmt}} | "
                f"sat={sat:.2f}"
            )

            f.write(line + "\n")

    print(f"[log] saved to {filepath}")

def dump_full_logs_to_txt(logs, filepath, float_fmt="+.4f"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def fmt_arr(a):
        a = np.asarray(a).flatten()
        return "[" + ",".join(f"{x:{float_fmt}}" for x in a) + "]"

    def fmt_mat33(M):
        M = np.asarray(M).reshape(3, 3)
        return "[" + "; ".join(
            ",".join(f"{x:+.4f}" for x in row) for row in M
        ) + "]"
    
    def fmt_vec(v):
        return "[" + ", ".join(f"{x:+.4f}" for x in v) + "]"

    with open(filepath, "w") as f:
        f.write("# === Full Replay Log (joint + ee + gripper) ===\n")
        f.write("# one line per t\n\n")

        for i in range(len(logs["t"])):
            t = logs["t"][i]

            # ---- joint ----

            q_live_raw = logs["q_live"][i]
            q_target_raw = logs["q_target"][i]
            q_demo_raw = logs["q_demo"][i]

            q_live_deg = [_rad2deg(v) for v in q_live_raw]
            q_target_deg = [_rad2deg(v) for v in q_target_raw]
            q_demo_deg = [_rad2deg(v) for v in q_demo_raw]


            q_live = fmt_arr(q_live_deg)
            q_target = fmt_arr(q_target_deg)
            q_demo = fmt_arr(q_demo_deg)

            err_ld = fmt_arr(logs["err_live_demo"][i])
            err_lt = fmt_arr(logs["err_live_target"][i])
            d_td   = fmt_arr(logs["delta_target_demo"][i])

            # ---- ee ----
            ee_demo = fmt_arr(logs["ee_demo"][i])
            ee_live = fmt_arr(logs["ee_live"][i])
            ee_err  = fmt_arr(logs["ee_err_live_demo"][i])

            ee_ori_live = fmt_mat33(logs["ee_ori_live"][i])
            ee_ori_demo = fmt_mat33(logs["ee_ori_demo"][i])
            ee_ori_err  = logs["ee_ori_err"][i]

            # ---- gripper ----
            g_cmd = logs["g_cmd"][i]

            g_demo = np.asarray(logs["g_demo"][i]).flatten()
            g_demo_w = logs["g_demo_width"][i]

            g_live = np.asarray(logs["g_live"][i]).flatten()
            g_live_w = logs["g_live_width"][i]

            g_err = logs["g_err_live_demo"][i]

            sat = logs["sat_ratio"][i]


            # line = (
            #     f"t={t:03d} | "
            #     f"ee_err={ee_err} | "
            #     f"ee_ori_err(rad)={ee_ori_err:+.4f}\n"
            #     f"g_err={g_err:{float_fmt}} | \n"
            #     f"err_ld={err_ld} | \n"
            #     f"err_lt={err_lt} | \n"
            #     f"dta_td={d_td} | \n"

            #     f"q_demo={q_demo} | \n"
            #     f"q_targ={q_target} | \n"
            #     f"q_live={q_live} | \n"
                
                
            #     f"ee_demo={ee_demo} | \n"
            #     f"ee_live={ee_live} | \n"

            #     f"ee_ori_live={ee_ori_live}\n"
            #     f"ee_ori_demo={ee_ori_demo}\n"

                
            #     f"g_cmd={g_cmd:+.0f} | "
            #     f"g_demo=({g_demo[0]:{float_fmt}},{g_demo[1]:{float_fmt}}) | "
            #     f"g_demo_w={g_demo_w:{float_fmt}} | "
            #     f"g_live=({g_live[0]:{float_fmt}},{g_live[1]:{float_fmt}}) | "
            #     f"g_live_w={g_live_w:{float_fmt}} | "
            #     f"sat={sat:.2f}"
            #     f"\n"
            # )

            line = (
                f"t={t:03d} | \n"
                f"q_live={q_live} | \n"
                f"q_demo={q_demo} | \n"

                # f"ee_live={ee_live} | \n"
                # f"ee_demo={ee_demo} | \n"
                # f"ee_err={ee_err} | \n"
  
                # f"ee_ori_live={ee_ori_live}\n"
                # f"ee_ori_demo={ee_ori_demo}\n"
                # f"ee_ori_err(rad)={ee_ori_err:+.4f}\n"

                # f"g_live_w={g_live_w:{float_fmt}} | "
                f"\n"
            )

            f.write(line + "\n")

    print(f"[log] full log saved to {filepath}")

def _deg2rad(deg: float) -> float:
    return float(deg) * np.pi / 180.0


def _rad2deg(rad: float) -> float:
    return float(rad) * 180.0 / np.pi


def compute_eef_delta_actions(ee_pos_arr, ee_quat_arr, gripper_cmds):
    """
    Compute 7D EEF delta actions from replayed observations.

    Args:
        ee_pos_arr:    (T, 3) array of EEF positions
        ee_quat_arr:   (T, 4) array of EEF quaternions (robosuite convention: x, y, z, w)
        gripper_cmds:  (T,) array of gripper commands (-1 or +1)

    Returns:
        (T, 7) array: [dx, dy, dz, drx, dry, drz, gripper]
    """
    T_steps = ee_pos_arr.shape[0]

    # Position deltas: pos[t+1] - pos[t], last step = 0
    delta_pos = np.zeros((T_steps, 3), dtype=np.float32)
    delta_pos[:-1] = np.diff(ee_pos_arr, axis=0)

    # Orientation deltas: relative rotation from quat[t] to quat[t+1] as axis-angle
    delta_ori = np.zeros((T_steps, 3), dtype=np.float32)
    for step in range(T_steps - 1):
        q_cur = ee_quat_arr[step]
        q_next = ee_quat_arr[step + 1]
        q_cur_inv = TU.quat_inverse(q_cur)
        q_rel = TU.quat_multiply(q_next, q_cur_inv)
        delta_ori[step] = TU.quat2axisangle(q_rel)

    # Gripper
    gripper = gripper_cmds.reshape(-1, 1).astype(np.float32)
    act = np.hstack([delta_pos, delta_ori, gripper])
    return act


def make_dummy_joint_position_action(action_dim):
    action = np.zeros(int(action_dim), dtype=np.float32)
    if action.size:
        action[-1] = -1.0
    return action


def apply_initial_arm_joint_pose(env, joint_qpos):
    """Overwrite only the arm joint qpos in the current sim state."""
    base_env = get_base_env(env)
    sim = base_env.sim
    model = sim.model
    data = sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data

    joint_names = [f"robot0_joint{i}" for i in range(1, 8)]
    for index, joint_name in enumerate(joint_names):
        if hasattr(model, "get_joint_qpos_addr"):
            qpos_addr = model.get_joint_qpos_addr(joint_name)
            if isinstance(qpos_addr, tuple):
                qpos_addr = qpos_addr[0]
        else:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            qpos_addr = model.jnt_qposadr[joint_id]
        data.qpos[int(qpos_addr)] = float(joint_qpos[index])

    data.qvel[:] = 0.0
    sim.forward()


def refresh_env_observation(env):
    """Refresh observations after direct simulator state edits."""
    if hasattr(env, "get_observation"):
        return env.get_observation()
    if hasattr(env, "_get_observations"):
        return env._get_observations()
    if hasattr(env, "env") and hasattr(env.env, "_get_observations"):
        return env.env._get_observations()
    raise AttributeError(f"Environment {type(env)} does not expose an observation refresh method")


#####################################################################################################################
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--task", type=str, default=None, help="LIBERO task name")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--video_fps", type=int, default=20,
                    help="FPS for saved video file (default: 20, matching demo_hz). "
                         "Independent of --speed which only controls interactive playback.")
    ap.add_argument(
           "--video_size", type=int, default=512,
           help="Optional square output size for saved MP4s. Default: 512, which upsamples "
               "256x256 frontview observations for easier inspection."
    )
    ap.add_argument(
        "--out_video", type=str,
        default="replay_joint",
        help="Name to save demo video")

    ap.add_argument(
        "--humanized_npz",
        type=str,
        default=None,
        help="Path to humanized joint trajectory (.npz). If set, replay uses joint_states_human."
    )
    ap.add_argument(
        "--save_views",
        nargs="*",
        default=["agentview", "eye_in_hand"],
        choices=["agentview", "eye_in_hand", "front_view"],
        help="Camera views to save as PNG frames inside obs/{view_name}/. "
             "Default: agentview eye_in_hand. Use --no_save_views to disable all."
    )
    ap.add_argument(
        "--no_save_views",
        action="store_true",
        help="Disable saving any view frames (overrides --save_views)."
    )
    ap.add_argument(
        "--out_success_dir",
        type=str,
        default=None,
        help="Directory to save success.txt and humanized_sim.npz. "
             "Defaults to dirname of --humanized_npz (or --out_video)."
    )
    ap.add_argument(
        "--sim_npz_path",
        type=str,
        default=None,
        help="Optional explicit path for the saved replay NPZ. Defaults to <out_success_dir>/humanized_sim.npz."
    )
    ap.add_argument(
        "--no_save_sim_npz",
        action="store_true",
        help="Run replay normally but skip writing the replay NPZ file."
    )
    ap.add_argument(
        "--collect_obs",
        action="store_true",
        default=True,
        help="Collect full observations (256x256 images, EE states, etc.) during replay "
             "and save to humanized_sim.npz for HDF5 conversion. Default: True."
    )
    ap.add_argument(
        "--no_collect_obs",
        dest="collect_obs",
        action="store_false",
        help="Disable observation collection (faster replay for debug/eval only)."
    )
    ap.add_argument(
        "--no_frontview_obs",
        action="store_true",
        help="When collecting observations, skip saving frontview_rgb while keeping agentview and eye_in_hand RGB."
    )
    ap.add_argument(
        "--only_collect_obs",
        action="store_true",
        help="Collect and save only RGB observations (frontview_rgb, agentview_rgb, eye_in_hand_rgb) "
             "without the other observation-derived arrays."
    )
    ap.add_argument(
        "--kp_overshoot",
        type=float,
        default=2.5,
        help="Outer-loop Kp overshoot factor for joint position controller (default: 2.5)"
    )
    ap.add_argument(
        "--clip_margin",
        type=float,
        default=50.0,
        help="Margin multiplier for dq_lim (output_max). Higher = less action clipping. "
             "50=default, 1000=effectively no clip. Clipping truncates corrections "
             "when tracking drift accumulates, causing TCP drift."
    )
    ap.add_argument(
        "--inner_kp",
        type=float,
        default=120.0,
        help="Inner PD controller proportional gain (default: 120.0). "
             "Higher = stiffer tracking but may oscillate past ~130."
    )
    ap.add_argument(
        "--inner_kd",
        type=float,
        default=None,
        help="Inner PD controller derivative gain. Default: 2*sqrt(inner_kp) (critical damping). "
             "Higher = more damped (less jerky but slower). Lower = underdamped (faster but oscillatory)."
    )
    ap.add_argument(
        "--output_max_scale",
        type=float,
        default=None,
        help="Scale factor for output_max on ALL joints. When set, replaces the default "
             "joint-4-only 2x boost. E.g. --output_max_scale 2.0 gives all joints 2x output_max."
    )
    ap.add_argument(
        "--use_feedforward",
        action="store_true",
        default=False,
        help="Enable feedforward control: u = (Kp*error + dq_target)/dq_max where "
             "dq_target = q_human[t+1] - q_human[t]. Anticipates target movement "
             "to reduce tracking lag. Only effective with --humanized_npz."
    )
    ap.add_argument(
        "--lead_compensation",
        type=float,
        default=0.0,
        help="Lead compensation gain K_lead >= 0. Target is shifted forward by "
             "K_lead * (q[t+1]-q[t]) to compensate for known tracking lag. "
             "0 = disabled (default). Typical range: 0.5–2.0."
    )
    ap.add_argument(
        "--per_joint_lead",
        action="store_true",
        default=False,
        help="Enable per-joint lead compensation. Each joint gets its own K_lead "
             "based on empirically measured tracking lag. Overrides --lead_compensation. "
             "Gains (mean-normalized): J1=2.08, J2=0.74, J3=1.38, J4=0.61, J5=0.41, J6=1.38, J7=0.40"
    )
    ap.add_argument(
        "--adaptive_kp",
        action="store_true",
        default=False,
        help="Enable adaptive Kp: higher Kp during transit, lower during approach/manipulation. "
             "Uses approach_blend from humanized.npz. Only effective with --humanized_npz."
    )
    ap.add_argument(
        "--kp_transit",
        type=float,
        default=4.5,
        help="Kp during transit phase (approach_blend=0). Default: 4.5."
    )
    ap.add_argument(
        "--kp_approach",
        type=float,
        default=2.0,
        help="Kp during approach/manipulation phase (approach_blend=1). Default: 2.0."
    )
    ap.add_argument(
        "--init_humanized_pose",
        action="store_true",
        default=False,
           help="After env.set_init_state() and the first settle phase, directly overwrite the arm "
               "joint qpos with q_human[0] from humanized_npz, then settle again."
    )
    # ── Per-joint PD tuning ──
    ap.add_argument(
        "--per_joint_kp",
        action="store_true",
        default=False,
        help="Enable per-joint inner kp/kd tuning. J6 (wrist_flex) gets overdamped "
             "to reduce its +2.98° tracking overshoot. Other joints keep inner_kp."
    )
    ap.add_argument(
        "--j6_kp", type=float, default=None,
        help="Override inner_kp for J6 (wrist_flex). Default: 0.8 * inner_kp when --per_joint_kp."
    )
    ap.add_argument(
        "--j6_kd_ratio", type=float, default=1.5,
        help="Damping ratio for J6 wrist_flex (1.0=critical, 1.5=overdamped). Default: 1.5."
    )
    # ── Sub-step interpolation ──
    ap.add_argument(
        "--substep_interp",
        type=int, default=0,
        help="Number of interpolation sub-steps per demo frame. 0=disabled (default). "
             "5=send 5 linearly-interpolated targets per frame (100Hz effective). "
             "Requires env to be created with matching control_freq."
    )
    ap.add_argument(
        "--settle_steps",
        type=int,
        default=10,
        help="Number of dummy JOINT_POSITION steps to settle the environment after set_init_state. "
             "These steps are not recorded in the saved trajectory. Use 0 to disable."
    )
    ap.add_argument(
        "--settle_steps_after_humanized_pose",
        type=int,
        default=10,
        help="Number of dummy JOINT_POSITION steps after directly applying the humanized arm pose. "
             "Defaults to --settle_steps when omitted."
    )
    args = ap.parse_args()        

    if args.settle_steps_after_humanized_pose is None:
        args.settle_steps_after_humanized_pose = args.settle_steps
    
    collect_full_obs = args.collect_obs and not args.only_collect_obs
    collect_any_obs = args.collect_obs or args.only_collect_obs

    env = None
    f = None

    
    # Resolve which views to save
    save_views = set(args.save_views) if (args.save_views and not args.no_save_views) else set()

    def get_frontview_frame(obs):
        if obs is None or "frontview_image" not in obs:
            raise KeyError("frontview_image is missing from observations")
        return obs["frontview_image"][::-1, ::-1].copy()

    def write_frame(env, obs):
        nonlocal frame_idx, front_view_dir, video, video_frame_size

        # Prefer the environment observation so the saved MP4 matches collected frontview obs.
        rgb = get_frontview_frame(obs)
        if args.video_size is not None:
            rgb = cv2.resize(rgb, (args.video_size, args.video_size), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if video is None:
            video_frame_size = (bgr.shape[1], bgr.shape[0])
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video = cv2.VideoWriter(video_path, fourcc, args.video_fps, video_frame_size)
            print(f"[Info] Video writer opened at {video_frame_size[0]}x{video_frame_size[1]}")

        # 寫入影片
        video.write(bgr)

        # Save front_view frame if requested
        if front_view_dir is not None:
            frame_path = os.path.join(front_view_dir, f"frame_{frame_idx:06d}.png")
            cv2.imwrite(frame_path, bgr)
            frame_idx += 1

    try:

        f, d, states, actions, joint_states, gripper_states = load_demo(args.hdf5, args.demo_idx)
        # print_h5_tree(f)
        print("joint_states:", None if joint_states is None else joint_states.shape)
        print("gripper_states:", None if gripper_states is None else gripper_states.shape)

        # print(f"states.shape: {None if states is None else states.shape}")
        # print(f"actions.shape: {None if actions is None else actions.shape}")
        # if actions is not None:
        #     print("per-dim abs max:", np.max(np.abs(actions), axis=0))

        # ================================
        # (NEW) Optional human-like joint override
        # ================================
        joint_states_demo = joint_states  # 永遠保留 demo reference

        if args.humanized_npz is not None:
            print(f"[Info] Loading humanized joints from {args.humanized_npz}")
            data = np.load(args.humanized_npz)
            assert "joint_states_human" in data, "NPZ must contain joint_states_human"
            joint_states = data["joint_states_human"].astype(np.float32)
            print(joint_states_demo.shape)
            assert joint_states.shape == joint_states_demo.shape, \
                f"humanized joints shape {joint_states.shape} != demo {joint_states_demo.shape}"
            
            print(f"[Info] Loading gripper commands from {args.humanized_npz}")
            data = np.load(args.humanized_npz)
            assert "gripper_commands_human" in data, "NPZ must contain gripper_commands_human"
            gripper_commands_human = data["gripper_commands_human"].astype(np.float32)
            if gripper_commands_human.ndim == 1:
                gripper_commands_human = gripper_commands_human[:, np.newaxis]  # Reshape to (279, 1)
            assert gripper_commands_human.shape[0] == actions.shape[0], \
                f"humanized gripper commands shape {gripper_commands_human.shape} != demo {actions.shape}"

            print("[Info] Using humanized joint_states for replay:", joint_states.shape)

            # Load approach_blend for adaptive Kp
            if args.adaptive_kp and "approach_blend" in data:
                approach_blend = data["approach_blend"].astype(np.float32)
                print(f"[Info] Adaptive Kp enabled: Kp_transit={args.kp_transit}, Kp_approach={args.kp_approach}")
                print(f"[Info] approach_blend range: [{approach_blend.min():.3f}, {approach_blend.max():.3f}]")
            else:
                approach_blend = None

        else:
            print("[Info] Using original demo joint_states for replay")
            approach_blend = None


        dq_max_demo = estimate_dq_scale_from_demo(joint_states, actions)
        print("[Info] dq_max_demo =", dq_max_demo)
        dq_lim = dq_limits_from_joint_states(joint_states, margin=args.clip_margin)
        print(f"[Info] dq_lim (margin={args.clip_margin}) =", dq_lim)

        ctrl_cfg = load_controller_config(default_controller="JOINT_POSITION")
        ctrl_cfg["output_max"] = dq_lim.tolist()
        ctrl_cfg["output_min"] = (-dq_lim).tolist()

        # ctrl_cfg["output_max"] = dq_lim
        # ctrl_cfg["output_min"] = (-dq_lim)


        task_name = args.task or infer_task_name_from_filename(args.hdf5)
        print(f"[Info] suite={args.suite}")
        print(f"[Info] task_name={task_name}")


        # 1) benchmark → task_idx → bddl path
        B = get_benchmark(args.suite)()  # ★ 必須 instantiate
        task_idx = find_task_index(B, task_name)
        bddl_path = B.get_task_bddl_file_path(task_idx)
        print(f"[Info] task_idx={task_idx}")
        print(f"[Info] demo_idx={args.demo_idx}")
        print(f"[Info] bddl_path={bddl_path}")

        # Set video
        # If out_video looks like a full path (contains / or ends with .mp4), use as-is;
        # otherwise append .mp4
        if args.out_video.endswith(".mp4"):
            video_path = args.out_video
        else:
            video_path = f"{args.out_video}.mp4"
        W = H = args.video_size if args.video_size is not None else 256
        video = None
        video_frame_size = None


        # --------------------------------------------------
        # Optional frame saving — views go into obs/{view_name}/
        # --------------------------------------------------
        frame_idx = 0
        front_view_dir = None
        agentview_dir = None
        eye_in_hand_dir = None

        if save_views:
            if args.humanized_npz is not None:
                obs_base = os.path.dirname(args.humanized_npz)
            elif args.out_success_dir is not None:
                obs_base = args.out_success_dir
            else:
                obs_base = "."
            obs_root = os.path.join(obs_base, "obs")
            os.makedirs(obs_root, exist_ok=True)

            if "front_view" in save_views:
                front_view_dir = os.path.join(obs_root, "front_view")
                os.makedirs(front_view_dir, exist_ok=True)
                print(f"[Info] Saving front_view frames to: {front_view_dir}")
            if "agentview" in save_views:
                agentview_dir = os.path.join(obs_root, "agentview")
                os.makedirs(agentview_dir, exist_ok=True)
                print(f"[Info] Saving agentview frames to: {agentview_dir}")
            if "eye_in_hand" in save_views:
                eye_in_hand_dir = os.path.join(obs_root, "eye_in_hand")
                os.makedirs(eye_in_hand_dir, exist_ok=True)
                print(f"[Info] Saving eye_in_hand frames to: {eye_in_hand_dir}")

        # 2) make env (onscreen vs offscreen)
        env_cls = ControlEnv if args.render else OffScreenRenderEnv

        # Sub-step interpolation: run N env.step() per demo frame at higher control_freq
        # so that total sim time per demo frame stays at 1/20s.
        n_sub = max(1, args.substep_interp)
        effective_control_freq = args.control_freq * n_sub

        env_kwargs = dict(
            bddl_file_name=bddl_path,
            robots=["Panda"],
            controller="JOINT_POSITION",          # ★ demo actions(7D) 最可能對應這個
            # controller_configs=ctrl_cfg,         # ★ can't pass here — env_wrapper creates its own
            gripper_types="default",
            has_renderer=args.render,
            has_offscreen_renderer=(not args.render) or collect_any_obs,
            render_camera="frontview",
            control_freq=effective_control_freq,
            horizon=1000 * n_sub,
            ignore_done=True,
            hard_reset=True,
            use_camera_obs=True,
            camera_heights=256,
            camera_widths=256,
            camera_names=["agentview", "robot0_eye_in_hand", "frontview"],
        )
        if collect_any_obs:
            if collect_full_obs:
                print("[Info] --collect_obs: enabled 256x256 camera obs for full observation collection")
            else:
                print("[Info] --only_collect_obs: enabled 256x256 camera obs for RGB-only collection")
        else:
            print("[Info] camera obs enabled for video capture (agentview / eye_in_hand / frontview)")
        env = env_cls(**env_kwargs)

        print("[Debug] has env.action_space =", hasattr(env, "action_space"))
        for depth, e in iter_env_layers(env):
            if hasattr(e, "action_space"):
                sp = e.action_space
                print(f"[Debug] layer {depth} action_space =", type(sp), "shape=", getattr(sp, "shape", None))
                print("        low[0:5] =", getattr(sp, "low", None)[:5] if hasattr(sp,"low") else None)
                print("        high[0:5] =", getattr(sp, "high", None)[:5] if hasattr(sp,"high") else None)
                break

        low, high = get_action_bounds(env)
        print("[Info] action_dim =", low.shape[0], "low[0:5]=", low[:5], "high[0:5]=", high[:5])

        # try_print_controller_configs()
        # print_renderer_info(env)
        # dump_render_handles(env)
        
        # 4) reset once
        current_obs = env.reset()

        # shrink on-screen viewer window
        if args.render:
            patch_viewer_size(env, width=W, height=H)

        # 5) t=0 set initial mujoco state ONCE (if available)
        if states is not None:
            init_state = states[0]
            print(f"[Info] set init_state from demo states[0], dim={init_state.shape}")
        else:
            print("[Warn] demo has no states; will replay from env.reset() initial state.")

        base_env = get_base_env(env)
        robot = base_env.robots[0]
        ctrl = robot.controller

        

        print("[Info] ctrl type:", type(ctrl))
        print("[Info] ctrl.output_max:", getattr(ctrl, "output_max", None))
        print("[Info] ctrl.output_min:", getattr(ctrl, "output_min", None))

        ctrl.output_max = np.array(dq_lim, dtype=np.float32)
        ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
        print("[Info] patched ctrl.output_max:", ctrl.output_max)
        if args.output_max_scale is not None:
            # Scale ALL joints uniformly
            ctrl.output_max *= args.output_max_scale
            ctrl.output_min *= args.output_max_scale
            print(f"[Info] output_max_scale={args.output_max_scale} applied to ALL joints")
        else:
            # Legacy: only joint 4 gets 2x
            ctrl.output_max[3] *= 2.0   # j4 index=3
            ctrl.output_min[3] *= 2.0
        print("[Info] Final ctrl.output_max:", ctrl.output_max)

        # NOTE: kp=500 tested but REGRESSED success rate (6/10 → 2/10).
        # kp=120 found optimal via systematic sweep (see A_tracking_analysis.py):
        #   kp=50 (default): orig 9/10, hum 4/7
        #   kp=120:          orig 10/10, hum 4/7, total joint err halved
        #   kp≥130:          regression begins
        # Critically damped: kd = 2*sqrt(kp)
        inner_kd_default = args.inner_kd if args.inner_kd is not None else 2.0 * np.sqrt(args.inner_kp)
        if args.per_joint_kp:
            # Per-joint PD tuning: J6 (index 5) gets overdamped
            j6_kp = args.j6_kp if args.j6_kp is not None else 0.8 * args.inner_kp
            j6_kd = 2.0 * np.sqrt(j6_kp) * args.j6_kd_ratio
            per_kp = np.ones(7) * args.inner_kp
            per_kd = np.ones(7) * inner_kd_default
            per_kp[5] = j6_kp   # J6 = index 5
            per_kd[5] = j6_kd
            ctrl.kp = per_kp
            ctrl.kd = per_kd
            print(f"[Info] Per-joint PD: default kp={args.inner_kp}, kd={inner_kd_default:.2f}")
            print(f"[Info]   J6 override: kp={j6_kp:.1f}, kd={j6_kd:.2f} (ratio={args.j6_kd_ratio})")
        else:
            ctrl.kp = np.ones(7) * args.inner_kp
            ctrl.kd = np.ones(7) * inner_kd_default
            print(f"[Info] Inner PD: kp={args.inner_kp}, kd={inner_kd_default:.2f}")
        
        # print("base_env =", type(base_env))
        # print("base_env.control_freq =", getattr(base_env, "control_freq", None))
        # print("base_env.has_renderer =", getattr(base_env, "has_renderer", None))
        # print("base_env.has_offscreen_renderer =", getattr(base_env, "has_offscreen_renderer", None))
        
        # # 3) print nq/nv/nu & actuator names
        # print_mujoco_model_info(env)

        # sim = env.sim
        sim = base_env.sim 
        get_state, set_state, _ = resolve_mj_handles(sim)

        # print("[Debug] sim =", sim)
        # print("[Debug] type(sim) =", type(sim))
        # print("[Debug] has data/_data =", hasattr(sim, "data"), hasattr(sim, "_data"))

        arm_qpos_idx = get_panda_arm_qpos_indices(sim)
        grip_qpos_idx = get_gripper_qpos_indices(sim)  # 可能 None
        print("[Info] arm_qpos_idx =", arm_qpos_idx)
        print("[Info] grip_qpos_idx =", grip_qpos_idx)
        
        dt = 1.0 / float(args.control_freq)  # demo-frame dt (not substep dt)
        sleep_dt = dt / max(args.speed, 1e-6)

        pending_initial_joint_pose = None
        if args.init_humanized_pose and args.humanized_npz is not None:
            pending_initial_joint_pose = joint_states[0].astype(np.float64)

        if states is not None:
            init_st = states[0].copy()
            current_obs = env.set_init_state(init_st)

        if args.settle_steps > 0:
            dummy_action = make_dummy_joint_position_action(low.shape[0])
            print(f"[Info] Running {args.settle_steps} settle steps (not recorded)")
            for _ in range(args.settle_steps):
                current_obs, _, _, _ = env.step(dummy_action)

        if pending_initial_joint_pose is not None:
            apply_initial_arm_joint_pose(env, pending_initial_joint_pose)
            current_obs = refresh_env_observation(env)
            print("[Info] init_humanized_pose: directly applied q_human[0] after initial settle")
            if args.settle_steps_after_humanized_pose > 0:
                dummy_action = make_dummy_joint_position_action(low.shape[0])
                print(f"[Info] Running {args.settle_steps_after_humanized_pose} settle steps after humanized pose (not recorded)")
                for _ in range(args.settle_steps_after_humanized_pose):
                    current_obs, _, _, _ = env.step(dummy_action)

        raw_model, raw_data, mj_forward, qpos = unwrap_mj(sim)
        print("[Debug] sim =", type(sim), "id(sim)=", id(sim))
        print("[Debug] raw_data id =", id(raw_data))

        T = joint_states.shape[0]

        demo_hz = 20
        sub = int(args.control_freq / demo_hz)  # base sub-steps (without interp)
        assert sub >= 1 and args.control_freq % demo_hz == 0

        step_id = 0  # 真正 step 的序號（會是 (T-1)*sub

        logs = {}
        task_success = False       # ← latched: once True, stays True
        task_success_step = None   # first timestep where success detected

        # Collect simulated joint/gripper states during replay (for saving)
        joint_states_sim = []  # will become (T, 7)
        gripper_states_sim = []  # will become (T, 2) or (T, 1) depending on gripper

        # RGB observations can be collected either with full obs or RGB-only mode.
        if collect_any_obs:
            collected_frontview = []
            collected_agentview = []
            collected_eye_in_hand = []

        # --collect_obs: full observation collection for HDF5 conversion
        if collect_full_obs:
            collected_ee_pos = []
            collected_ee_quat = []
            collected_joint_states_obs = []
            collected_gripper_qpos = []
            collected_sim_states = []
            collected_robot_states = []
            collected_joint_target_actions = []

        # 需要一個 EE site 名稱（下面第 3 節教你怎麼找）
        EE_SITE = "gripper0_grip_site"

        # A1, A3, A5, A7: -166°/166°
        # A2: -101°/101°
        # A4: -176°/-4°
        # A6: -1°/215°

        # Precompute feedforward velocity for entire trajectory
        if args.use_feedforward and args.humanized_npz is not None:
            # dq_target[t] = joint_states[t+1] - joint_states[t]  (target velocity)
            _ff_vel = np.diff(joint_states, axis=0)  # (T-1, 7)
            # For last frame, use zero feedforward
            _ff_vel = np.vstack([_ff_vel, np.zeros((1, 7), dtype=np.float32)])
            print(f"[Info] Feedforward enabled: precomputed dq_target shape={_ff_vel.shape}")
        else:
            _ff_vel = None

        # Precompute lead compensation dq (needed even when FF is off)
        if (args.lead_compensation > 0 or args.per_joint_lead) and args.humanized_npz is not None:
            _lead_dq = np.diff(joint_states, axis=0)  # (T-1, 7)
            _lead_dq = np.vstack([_lead_dq, np.zeros((1, 7), dtype=np.float32)])
            if args.per_joint_lead:
                print(f"[Info] Per-joint lead enabled")
            else:
                print(f"[Info] Lead compensation enabled: K_lead={args.lead_compensation}")
        else:
            _lead_dq = None

        # Per-joint lead gains: empirically measured from baseline tracking lag
        # Normalized so mean=1.0 (matching global lead=1.0 baseline behavior)
        # J1(shoulder)=2.08× more lag, J7(flange)=0.40× less lag
        if args.per_joint_lead:
            _per_joint_lead_gains = np.array([2.0804, 0.7413, 1.3829, 0.6079, 0.4114, 1.3758, 0.4002], dtype=np.float32)
            print(f"[Info] Per-joint lead gains: {_per_joint_lead_gains}")
        else:
            _per_joint_lead_gains = None

        # ── Sub-step interpolation info ──
        if n_sub > 1:
            print(f"[Info] Sub-step interpolation: {n_sub} sub-actions per demo frame "
                  f"(control_freq={effective_control_freq} Hz, "
                  f"{500 // effective_control_freq} physics substeps per ctrl step)")

        for t in range(T):
            
            # === target ===
            # q_live=[+0.8102,-8.6784,-0.4595,-140.2375,-1.5459,+127.9635,+45.3430] 
            q_target = joint_states[t].astype(np.float32)
            q_next = joint_states[min(t + 1, T - 1)].astype(np.float32)
            # q_target = [90,0,0,-140.2375, 90, 180,+45.3430]
            # q_target = [_deg2rad(v) for v in q_target]

            # Use humanized gripper commands if available
            if args.humanized_npz is not None:
                g_cmd_demo = gripper_commands_human[t]
            else:
                g_cmd_demo = actions[t][6]   # +1 / -1
            g_cmd_scalar = float(np.asarray(g_cmd_demo, dtype=np.float32).reshape(-1)[0])

            obs = current_obs

            # Record the current pre-action simulator state so timestep 0 matches the true initial state.
            q_live_pre = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
            joint_states_sim.append(q_live_pre.copy())

            g_live_pre = env.sim.data.qpos[grip_qpos_idx]
            try:
                gripper_states_sim.append(np.array(g_live_pre, dtype=np.float32).copy())
            except Exception:
                g_live_pre_width = float(gripper_qpos_to_width(g_live_pre))
                gripper_states_sim.append(np.array([g_live_pre_width], dtype=np.float32))

            if collect_any_obs:
                if not args.no_frontview_obs:
                    fv_rgb = get_frontview_frame(obs)
                    collected_frontview.append(fv_rgb.copy())
                collected_agentview.append(obs["agentview_image"].copy())
                collected_eye_in_hand.append(obs["robot0_eye_in_hand_image"].copy())

            if collect_full_obs:
                eef_pos = obs["robot0_eef_pos"].copy().astype(np.float32)
                eef_quat = obs["robot0_eef_quat"].copy().astype(np.float32)
                grip_qpos_obs = obs.get("robot0_gripper_qpos", np.zeros(2, dtype=np.float32))
                collected_ee_pos.append(eef_pos)
                collected_ee_quat.append(eef_quat)
                collected_joint_states_obs.append(obs["robot0_joint_pos"].copy().astype(np.float32))
                collected_gripper_qpos.append(grip_qpos_obs.copy().astype(np.float32))
                collected_robot_states.append(
                    np.concatenate([grip_qpos_obs, eef_pos, eef_quat]).astype(np.float32)
                )
                collected_sim_states.append(env.sim.get_state().flatten().astype(np.float32))
                collected_joint_target_actions.append(
                    np.hstack([q_target, np.array([g_cmd_scalar], dtype=np.float32)]).astype(np.float32)
                )

                # Save requested view frames as PNG files using the pre-action frame.
                if front_view_dir is not None:
                    fv_bgr = cv2.cvtColor(fv_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(front_view_dir, f"frame_{t:06d}.png"), fv_bgr)
                if agentview_dir is not None:
                    av_rgb = obs["agentview_image"]
                    av_bgr = cv2.cvtColor(av_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(agentview_dir, f"frame_{t:06d}.png"), av_bgr)
                if eye_in_hand_dir is not None:
                    eih_rgb = obs["robot0_eye_in_hand_image"]
                    eih_bgr = cv2.cvtColor(eih_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(eye_in_hand_dir, f"frame_{t:06d}.png"), eih_bgr)

            write_frame(env, obs)

            # Feedforward: pass target velocity to controller
            ff_t = _ff_vel[t] if _ff_vel is not None else None

            # Lead compensation: pass dq for current step
            lead_dq_t = _lead_dq[t] if _lead_dq is not None else None

            # Adaptive Kp: interpolate between transit and approach gains
            if args.adaptive_kp and approach_blend is not None:
                blend_t = float(approach_blend[t])
                kp_t = args.kp_transit * (1.0 - blend_t) + args.kp_approach * blend_t
            else:
                kp_t = args.kp_overshoot

            # Sub-step interpolation loop
            for s_idx in range(n_sub):
                if n_sub > 1:
                    # Linearly interpolate target between q_target and q_next
                    alpha = (s_idx + 1.0) / n_sub
                    q_sub = q_target * (1.0 - alpha) + q_next * alpha
                    # Scale feedforward for sub-step
                    ff_sub = ff_t / n_sub if ff_t is not None else None
                    lead_sub = lead_dq_t / n_sub if lead_dq_t is not None else None
                else:
                    q_sub = q_target
                    ff_sub = ff_t
                    lead_sub = lead_dq_t

                action = joints_target_to_action(
                    sim=sim,
                    base_env=base_env,
                    raw_data=raw_data,
                    arm_qpos_idx=arm_qpos_idx,
                    q_target_7=q_sub,
                    dq_max_demo=dq_max_demo,
                    g_cmd=g_cmd_demo,
                    action_dim=low.shape[0],
                    Kp=kp_t,
                    dq_target=ff_sub,
                    lead_compensation=args.lead_compensation,
                    dq_lead=lead_sub,
                    per_joint_lead_gains=_per_joint_lead_gains,
                )

                obs, rew, done, info = env.step(action)

                # ── Task success check within sub-steps (latched) ──
                if done and not task_success:
                    task_success = True
                    task_success_step = t
                    print(f"[Success] Task completed at timestep {t}/{T} (sub-step {s_idx})")

            current_obs = obs

            # === live ===
            q_live = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)

            # === demo reference ===
            q_demo_obs = joint_states[t].astype(np.float32)
            if states is not None:
                q_demo = get_arm_qpos_from_state(sim, states[t], arm_qpos_idx)
            else:
                q_demo = q_demo_obs

            # === joint errors ===
            err_live_target = q_live - q_target
            err_live_demo   = q_live - q_demo
            delta_target_demo = q_target - q_demo

            # === EE ===
            try:
                ee_live = sim.data.get_site_xpos(EE_SITE).copy().astype(np.float32)
            except Exception:
                ee_live = np.array([np.nan, np.nan, np.nan], dtype=np.float32)

            try:
                ee_ori_live = (
                    sim.data.get_site_xmat(EE_SITE)
                    .copy()
                    .reshape(3, 3)
                    .astype(np.float32)
                )
            except Exception:
                ee_ori_live = np.full((3, 3), np.nan, dtype=np.float32)

            if states is not None:
                ee_demo = get_ee_from_state(sim, states[t], EE_SITE=EE_SITE)
            else:
                ee_demo = np.array([np.nan, np.nan, np.nan], dtype=np.float32)

            if states is not None:
                ee_ori_demo = get_ee_ori_from_state(sim, states[t], EE_SITE)
            else:
                ee_ori_demo = np.full((3, 3), np.nan, dtype=np.float32)

            ee_err_live_demo = ee_demo - ee_live
            if np.all(np.isfinite(ee_ori_live)) and np.all(np.isfinite(ee_ori_demo)):
                ee_ori_err = so3_angle(ee_ori_live, ee_ori_demo)
            else:
                ee_ori_err = np.nan

            # === gripper ===
            g_cmd_sent = action[7]

            g_demo = gripper_states[t]               # (L, R)
            g_demo_width = float(gripper_qpos_to_width(g_demo))

            g_live = env.sim.data.qpos[grip_qpos_idx]
            g_live_width = float(gripper_qpos_to_width(g_live))

            # record simulated gripper state
            try:
                gripper_states_sim.append(np.array(g_live, dtype=np.float32).copy())
            except Exception:
                # fallback: store single width value
                gripper_states_sim.append(np.array([g_live_width], dtype=np.float32))
            g_err_live_demo = g_demo_width - g_live_width

            # === sat ===
            sat_ratio = float(np.mean(np.abs(action[:7]) > 0.999))

            # === log ===
            log_step_snapshot(
                logs,
                t=t,
                q_demo=q_demo,
                q_target=q_target,
                q_live=q_live,
                err_live_target=err_live_target,
                err_live_demo=err_live_demo,
                delta_target_demo=delta_target_demo,

                action=action,
                sat_ratio=sat_ratio,

                ee_live=ee_live,
                ee_demo=ee_demo,
                ee_err_live_demo=ee_err_live_demo,

                ee_ori_live=ee_ori_live,
                ee_ori_demo=ee_ori_demo,
                ee_ori_err=ee_ori_err,

                g_demo=g_demo,
                g_demo_width=g_demo_width,
                g_cmd=g_cmd_sent,
                g_live=g_live,
                g_live_width=g_live_width,
                g_err_live_demo=g_err_live_demo,
            )

            # dump_gripper_snapshot(logs, t)
            if t % 25 == 0:
                print(f"[REPLAY] t={t}/{T}")

            if args.render:
                safe_render(env)
                wait_ms = max(1, int(1000.0 * sleep_dt))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == 27 or key == ord("q"):
                    print("[Info] Quit (ESC/q pressed).")
                    break
            else:
                time.sleep(sleep_dt)

        # for t in range(T - 1):
        #     q0 = joint_states[t].astype(np.float32)
        #     q1 = joint_states[t + 1].astype(np.float32)

        #     for k in range(sub):
        #         alpha = (k + 1) / sub
        #         q_target = (1 - alpha) * q0 + alpha * q1

        #         action = joints_target_to_action(
        #             sim=sim,
        #             base_env=base_env,
        #             raw_data=raw_data,
        #             arm_qpos_idx=arm_qpos_idx,
        #             q_target_7=q_target,
        #             dq_max_demo=dq_max_demo,
        #             g_cmd=actions[t][6],          # ✅ 用 delta cmd
        #             action_dim=low.shape[0],
        #             Kp=1.2,
        #         )

        #         obs, rew, done, info = env.step(action)
                

        #         q_live = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        #         q_demo = joint_states[t].astype(np.float32)   # ✅ 永遠是原始 demo 第 t 個
        #         q_target = q_target.astype(np.float32)
        
        #         sat_ratio = float(np.mean(np.abs(action[:7]) > 0.999))

        #         try:
        #             ee_live = sim.data.get_site_xpos(EE_SITE).copy().astype(np.float32)
        #         except Exception:
        #             ee_live = np.array([np.nan, np.nan, np.nan], dtype=np.float32)
                
        #         # if states is not None:
        #         #     qpos_demo47 = states[t][:sim.model.nq]  # nq 長度
        #         #     q_demo_from_state = qpos_demo47[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        #         # else:
        #         #     q_demo_from_state = q_demo  # fallback

        #         q_demo_obs = joint_states[t].astype(np.float32)
        #         if states is not None:
        #             q_demo_state = get_arm_qpos_from_state(sim, states[t], arm_qpos_idx)
        #         else:
        #             q_demo_state = q_demo_obs

        #         err_live_target = q_target - q_live
        #         err_live_demo   = q_demo_state - q_live
        #         delta_target_demo = q_target - q_demo_state

        #         if states is not None:
        #             ee_demo = get_ee_from_state(sim, states[t], EE_SITE=EE_SITE)  # 你要先定義 helper
        #         else:
        #             ee_demo = np.array([np.nan, np.nan, np.nan], dtype=np.float32)

        #         ee_err_live_demo = ee_demo - ee_live

        #         g_cmd_sent = action[7]
        #         g_demo = gripper_states[t]
        #         g_demo_width = float(g_demo[0] - g_demo[1])
        #         g_live = env.sim.data.qpos[grip_qpos_idx]
        #         g_live_width = float(g_live[0] - g_live[1])
        #         g_err_live_demo = g_demo_width - g_live_width
                
        #         log_step_snapshot(
        #             logs,
        #             t=t,
        #             q_demo=q_demo,
        #             q_target=q_target,
        #             q_live=q_live,
        #             err_live_target=err_live_target,
        #             err_live_demo=err_live_demo,
        #             delta_target_demo=delta_target_demo,
        #             action=action,
        #             sat_ratio=sat_ratio,
        #             ee_live=ee_live,
        #             ee_demo=ee_demo,
        #             ee_err_live_demo=ee_err_live_demo,
        #             g_demo=g_demo,
        #             g_demo_width=g_demo_width,
        #             g_cmd=g_cmd_sent,
        #             g_live=g_live,
        #             g_live_width=g_live_width,
        #             g_err_live_demo=g_err_live_demo,
        #         )
        #         # dump_joint_snapshot(logs, t)
        #         dump_gripper_snapshot(logs, t)

        #         step_id += 1
            
        

        #     # if (t % 10) == 0:
        #     #     succ = None
        #     #     if hasattr(base_env, "_check_success"):
        #     #         try: succ = base_env._check_success()
        #     #         except: pass
        #     #     print("info keys:", list(info.keys())[:10], "success:", succ)

        #     if args.render:
        #         safe_render(env)
        #         wait_ms = max(1, int(1000.0 * sleep_dt))
        #         key = cv2.waitKey(wait_ms) & 0xFF
        #         if key == 27 or key == ord("q"):
        #             print("[Info] Quit (ESC/q pressed).")
        #             break
        #     else:
        #         time.sleep(sleep_dt)
        #     write_frame(env) 

        t = T - 1
        # if (step_id % (demo_hz/2)) == 0:
                
            #     print(
            #         f"[t={t:03d}] sat={sat_ratio:.2f}  "
            #         f"max_err(target) j{j_t+1}={err_live_target[j_t]:+.4f}  "
            #         f"max_err(demo) j{j_d+1}={err_live_demo[j_d]:+.4f}  "
            #         f"ee_z live={ee_live[2]:.4f} demo={ee_demo[2]:.4f} dz={ee_err_live_demo[2]:+.4f}"
            #     )
        log_step_snapshot(
            logs,
            t=t,
            q_demo=q_demo,
            q_target=q_target,
            q_live=q_live,
            err_live_target=err_live_target,
            err_live_demo=err_live_demo,
            delta_target_demo=delta_target_demo,
            action=action,
            sat_ratio=sat_ratio,
            ee_live=ee_live,
            ee_demo=ee_demo,
            ee_err_live_demo=ee_err_live_demo,
            ee_ori_live=ee_ori_live,
            ee_ori_demo=ee_ori_demo,
            ee_ori_err=ee_ori_err,
            g_demo=g_demo,
            g_demo_width=g_demo_width,
            g_cmd=g_cmd_sent,
            g_live=g_live,
            g_live_width=g_live_width,
            g_err_live_demo=g_err_live_demo,
        )
        # dump_joint_snapshot(logs, t)
        # dump_gripper_snapshot(logs, t)

        dump_logs_to_txt(
            logs,
            filepath="logs/replay_gripper_log.txt"
        )
        dump_full_logs_to_txt(
            logs,
            filepath="logs/replay_full_log.txt"
        )

        # ── Task success summary ──
        print(f"\n{'='*60}")
        if task_success:
            print(f"  TASK SUCCESS at timestep {task_success_step}/{T}")
        else:
            print(f"  TASK NOT COMPLETED after {T} timesteps")
        print(f"{'='*60}")

        # Save success result
        if args.out_success_dir:
            success_dir = args.out_success_dir
        elif args.humanized_npz:
            success_dir = os.path.dirname(args.humanized_npz)
        else:
            success_dir = os.path.dirname(args.out_video) if args.out_video else "."

        success_path = os.path.join(success_dir, f"success_demo_{args.demo_idx}.txt")
        try:
            os.makedirs(os.path.dirname(success_path) or ".", exist_ok=True)
            existing_orig_lines = _read_existing_original_replay_lines(success_path)
            with open(success_path, "w") as sf:
                sf.write(f"demo_idx={args.demo_idx}\n")
                sf.write(f"task_success={task_success}\n")
                sf.write(f"task_success_step={task_success_step}\n")
                sf.write(f"total_steps={T}\n")
                sf.write(f"humanized={'yes' if args.humanized_npz else 'no'}\n")
                for line in existing_orig_lines:
                    sf.write(line)
            print(f"[OK] {success_path}")
        except Exception as e:
            print(f"[WARN] Could not write success file: {e}")

        # --------------------------------------------------
        # Save simulated joint/gripper traces to humanized_sim.npz
        # --------------------------------------------------
        try:
            if args.no_save_sim_npz:
                print("[Info] --no_save_sim_npz: skipping replay NPZ save")
            else:
                if args.out_success_dir:
                    sim_dir = args.out_success_dir
                elif args.humanized_npz:
                    sim_dir = os.path.dirname(args.humanized_npz)
                else:
                    sim_dir = os.path.dirname(args.out_video) if args.out_video else "."

                sim_npz_path = args.sim_npz_path or os.path.join(sim_dir, "humanized_sim.npz")
                joint_states_sim_arr = np.array(joint_states_sim, dtype=np.float32)
                gripper_states_sim_arr = np.array(gripper_states_sim, dtype=np.float32)

                save_dict = dict(
                    task_name=task_name,
                    demo_idx=args.demo_idx,
                    joint_states_sim=joint_states_sim_arr,
                    gripper_states_sim=gripper_states_sim_arr,
                    task_success=task_success,
                    task_success_step=task_success_step if task_success_step is not None else -1,
                )
                # Also save the humanized reference if available
                if args.humanized_npz is not None:
                    npz_data = np.load(args.humanized_npz)
                    if "joint_states_human" in npz_data:
                        save_dict["joint_states_human"] = npz_data["joint_states_human"]
                    if "gripper_commands_human" in npz_data:
                        save_dict["gripper_commands_human"] = npz_data["gripper_commands_human"]
                else:
                    save_dict["joint_states_original"] = joint_states_demo.astype(np.float32)
                    if actions is not None:
                        save_dict["gripper_commands_original"] = actions[:, 6].astype(np.float32)

                # --collect_obs: add full observation data and absolute joint position actions (8D)
                if collect_full_obs:
                    ee_pos_arr = np.stack(collected_ee_pos)      # (T, 3)
                    ee_quat_arr = np.stack(collected_ee_quat)    # (T, 4)
                    joint_states_obs_arr = np.stack(collected_joint_states_obs)  # (T, 7)
                    joint_target_actions_arr = np.stack(collected_joint_target_actions).astype(np.float32)  # (T, 8)

                    # Compute EEF delta actions (kept for reference / alternative training)
                    gcmds = joint_target_actions_arr[:, 7].astype(np.float32)
                    eef_delta_actions = compute_eef_delta_actions(ee_pos_arr, ee_quat_arr, gcmds)

                    # === Primary actions: absolute joint positions + gripper (8D) ===
                    # Store the aligned pre-action target directly so downstream conversion
                    # does not need to shift arm targets by one timestep.
                    joint_pos_actions = joint_target_actions_arr

                    # ee_states: (T, 6) = [pos, axisangle(quat)]
                    ee_axisangle = np.array([TU.quat2axisangle(q) for q in ee_quat_arr], dtype=np.float32)
                    ee_states_arr = np.hstack([ee_pos_arr, ee_axisangle]).astype(np.float32)

                    # Gripper width (1D): left finger qpos minus right finger qpos.
                    # The finger joints are symmetric, so mean(qpos) collapses near zero.
                    gripper_qpos_arr = np.stack(collected_gripper_qpos)  # (T, 2)
                    gripper_width = gripper_qpos_to_width(gripper_qpos_arr).reshape(-1, 1)  # (T, 1)

                    # Proprioceptive state: [joint_pos(7), gripper_width(1)] = 8D
                    # This matches PROPRIO_DIM=8 for joint position control
                    proprio_state = np.hstack([
                        joint_states_obs_arr,  # (T, 7)
                        gripper_width,         # (T, 1)
                    ]).astype(np.float32)      # (T, 8)

                    save_dict["ee_pos"] = ee_pos_arr
                    save_dict["ee_quat"] = ee_quat_arr
                    save_dict["ee_states"] = ee_states_arr
                    save_dict["joint_states_obs"] = joint_states_obs_arr
                    save_dict["gripper_qpos"] = gripper_qpos_arr
                    save_dict["robot_states"] = np.stack(collected_robot_states)
                    save_dict["actions"] = joint_pos_actions           # (T, 8) absolute joint pos + gripper
                    save_dict["actions_joint_position_target"] = joint_pos_actions
                    save_dict["actions_eef_delta"] = eef_delta_actions # (T, 7) kept for reference
                    save_dict["proprio_state"] = proprio_state         # (T, 8) [joint_pos, gripper_width]
                    save_dict["agentview_rgb"] = np.stack(collected_agentview)
                    save_dict["eye_in_hand_rgb"] = np.stack(collected_eye_in_hand)
                    if not args.no_frontview_obs:
                        save_dict["frontview_rgb"] = np.stack(collected_frontview)
                    save_dict["sim_states"] = np.stack(collected_sim_states)
                    if args.no_frontview_obs:
                        print(
                            f"[Info] --collect_obs: saving {len(collected_agentview)} frames "
                            "(agentview/eye_in_hand 256x256, frontview disabled)"
                        )
                    else:
                        print(
                            f"[Info] --collect_obs: saving {len(collected_agentview)} frames "
                            "(frontview 640x480, agentview/eye_in_hand 256x256)"
                        )
                    print(f"[Info]   actions shape: {joint_pos_actions.shape} (absolute joint pos + gripper)")
                    print(f"[Info]   proprio_state shape: {proprio_state.shape} (joint pos + gripper width)")
                elif collect_any_obs:
                    save_dict["agentview_rgb"] = np.stack(collected_agentview)
                    save_dict["eye_in_hand_rgb"] = np.stack(collected_eye_in_hand)
                    if not args.no_frontview_obs:
                        save_dict["frontview_rgb"] = np.stack(collected_frontview)
                    if args.no_frontview_obs:
                        print(
                            f"[Info] --only_collect_obs: saving {len(collected_agentview)} frames "
                            "(agentview/eye_in_hand 256x256, frontview disabled)"
                        )
                    else:
                        print(
                            f"[Info] --only_collect_obs: saving {len(collected_agentview)} frames "
                            "(frontview 640x480, agentview/eye_in_hand 256x256)"
                        )

                os.makedirs(os.path.dirname(sim_npz_path) or ".", exist_ok=True)
                np.savez(sim_npz_path, **save_dict)
                file_size_mb = os.path.getsize(sim_npz_path) / (1024 * 1024)
                print(f"[OK] Saved simulated traces to {sim_npz_path} ({file_size_mb:.1f} MB)")
        except Exception as e:
            print(f"[WARN] Could not save simulated traces: {e}")
        # print(sim.model.joint_names)
        # print(sim.model.site_names)
        pass
            
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        try:
            if video is not None:
                video.release()
        except Exception:
            pass
        try:
            if f is not None:
                f.close()
        except Exception:
            pass
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
