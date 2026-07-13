#!/usr/bin/env python3
# A_libero_sim_view.py
"""
Replay joint_states_sim from humanized_sim.npz through MuJoCo PD controller
and save a front-view video.

This is a simplified version of A_libero_joint_replay.py that replays the
*actually achieved* smooth sim trajectory (joint_states_sim) rather than the
planned human trajectory (joint_states_human).

Usage:
  python A_libero_sim_view.py \\
    --sim_npz /path/to/humanized_sim.npz \\
    --hdf5    /path/to/task_demo.hdf5 \\
    --suite   libero_10 \\
    --demo_idx 0 \\
    --out_video replay_sim.mp4
"""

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


# ═══════════════════════════════════════════════════════════════════
#  Helpers (minimal subset from A_libero_joint_replay.py)
# ═══════════════════════════════════════════════════════════════════

def load_demo(hdf5_path, demo_index):
    f = h5py.File(hdf5_path, "r")
    d = f["data"][f"demo_{demo_index}"]
    obs = d["obs"]
    states  = np.array(d["states"])  if "states"  in d   else None
    actions = np.array(d["actions"]) if "actions" in d   else None
    joint_states   = np.array(obs["joint_states"])   if "joint_states"   in obs else None
    gripper_states = np.array(obs["gripper_states"]) if "gripper_states" in obs else None
    return f, d, states, actions, joint_states, gripper_states


def infer_task_name_from_filename(hdf5_path):
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        return base[: -len("_demo.hdf5")]
    elif base.endswith(".hdf5"):
        return base[: -len(".hdf5")]
    return base


def find_task_index(benchmark, task_name):
    names = benchmark.get_task_names()
    task_name_norm = task_name.strip()
    for i, n in enumerate(names):
        if n == task_name_norm:
            return i
    for i, n in enumerate(names):
        if n.lower() == task_name_norm.lower():
            return i
    raise ValueError(f"Task '{task_name_norm}' not found in suite.")


def iter_env_layers(env, max_depth=20):
    seen = set()
    cur = env
    for depth in range(max_depth):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        yield depth, cur
        next_env = None
        for attr in ["env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"]:
            if hasattr(cur, attr):
                cand = getattr(cur, attr)
                if cand is not None and cand is not cur:
                    next_env = cand
                    break
        if next_env is None:
            break
        cur = next_env


def get_base_env(env):
    cur = env
    for attr in ["env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"]:
        while hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if nxt is None or nxt is cur:
                break
            cur = nxt
    return cur


def get_panda_arm_qpos_indices(sim):
    model = sim.model
    idx = []
    for i in range(1, 8):
        jid = model.joint_name2id(f"robot0_joint{i}")
        idx.append(int(model.jnt_qposadr[jid]))
    return idx


def get_gripper_qpos_indices(sim):
    model = sim.model
    idx = []
    for jn in ["gripper0_finger_joint1", "gripper0_finger_joint2"]:
        jid = model.joint_name2id(jn)
        idx.append(int(model.jnt_qposadr[jid]))
    return idx


def unwrap_mj(sim):
    def raw_model_of(m):
        return m._model if m is not None and hasattr(m, "_model") else m

    def raw_data_of(d):
        return d._data if d is not None and hasattr(d, "_data") else d

    candidates = [sim]
    for attr in ["sim", "_sim", "_mj_sim"]:
        if hasattr(sim, attr):
            candidates.append(getattr(sim, attr))

    for s in candidates:
        m = getattr(s, "model", None) or getattr(s, "_model", None)
        d = getattr(s, "data", None) or getattr(s, "_data", None)
        rm, rd = raw_model_of(m), raw_data_of(d)
        if rm is not None and rd is not None:
            forward_fn = lambda rm=rm, rd=rd: mujoco.mj_forward(rm, rd)
            return rm, rd, forward_fn, rd.qpos

    raise RuntimeError(f"Cannot unwrap raw mujoco model/data from sim={type(sim)}")


def get_action_bounds(env):
    for obj in [env, getattr(env, "env", None),
                getattr(env, "_env", None), getattr(env, "unwrapped", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_space"):
            sp = obj.action_space
            if hasattr(sp, "low") and hasattr(sp, "high"):
                return np.array(sp.low, dtype=np.float32), np.array(sp.high, dtype=np.float32)
    for obj in [env, getattr(env, "env", None), getattr(env, "_env", None)]:
        if obj is None:
            continue
        if hasattr(obj, "action_dim"):
            dim = int(getattr(obj, "action_dim"))
            return -np.ones(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    raise AttributeError("Cannot find action bounds.")


def get_robot_and_controller(base_env):
    robot = base_env.robots[0]
    return robot, getattr(robot, "controller", None)


def dq_limits_from_joint_states(joint_states, margin=2.0):
    dq = np.abs(joint_states[1:] - joint_states[:-1]).astype(np.float32)
    dq_lim = dq.max(axis=0)
    dq_lim = np.maximum(dq_lim, 1e-4)
    return dq_lim * margin


def joints_target_to_action(
    sim, base_env, raw_data, arm_qpos_idx,
    q_target_7, g_cmd, action_dim, Kp=1.0,
):
    """Build normalised action for JOINT_POSITION controller."""
    _, ctrl = get_robot_and_controller(base_env)
    q_cur = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
    dq_des = np.array(q_target_7, dtype=np.float32) - q_cur

    if ctrl is not None and hasattr(ctrl, "output_max"):
        dq_max = np.array(ctrl.output_max, dtype=np.float32).reshape(-1)[:7]
        dq_max = np.maximum(dq_max, 1e-6)
    else:
        dq_max = np.ones(7, dtype=np.float32) * 0.05

    u = np.clip(dq_des / dq_max, -1.0, 1.0).astype(np.float32)

    action = np.zeros(action_dim, dtype=np.float32)
    action[:7] = u
    action[7] = g_cmd.item() if hasattr(g_cmd, "item") else float(g_cmd)
    return action


def patch_viewer_size(env, width=640, height=480):
    for _, e in iter_env_layers(env):
        viewer = getattr(e, "viewer", None)
        if viewer is not None and hasattr(viewer, "width") and hasattr(viewer, "height"):
            viewer.width = width
            viewer.height = height
            return


def safe_render(env):
    if hasattr(env, "render"):
        try:
            return env.render()
        except TypeError:
            try:
                return env.render(mode="human")
            except Exception:
                pass
    for _, e in iter_env_layers(env):
        if hasattr(e, "render"):
            try:
                return e.render()
            except TypeError:
                try:
                    return e.render(mode="human")
                except Exception:
                    continue
    return None


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Replay joint_states_sim from humanized_sim.npz and save front-view video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--sim_npz",  required=True, help="Path to humanized_sim.npz")
    ap.add_argument("--hdf5",     required=True, help="Original HDF5 demo (for env init state)")
    ap.add_argument("--suite",    default="libero_10")
    ap.add_argument("--task",     default=None, help="Override task name")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out_video", default="replay_sim",
                    help="Output video path (default: replay_sim)")
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--speed",    type=float, default=1.0)
    ap.add_argument("--video_fps", type=int, default=20,
                    help="Output video FPS (default: 20). Decoupled from speed.")
    ap.add_argument("--render",   action="store_true", help="On-screen rendering")
    ap.add_argument("--humanized_npz", type=str, default=None,
                    help="Path to humanized.npz (needed for --init_humanized_pose).")
    ap.add_argument("--init_humanized_pose", action="store_true", default=False,
                    help="Replace arm joints in states[0] with q_human[0] from humanized_npz "
                         "before calling env.set_init_state().")
    ap.add_argument("--inner_kp", type=float, default=120.0,
                    help="Inner PD proportional gain (default: 120).")
    ap.add_argument("--inner_kd", type=float, default=None,
                    help="Inner PD derivative gain. Default: 2*sqrt(inner_kp).")
    ap.add_argument("--clip_margin", type=float, default=50.0,
                    help="Margin multiplier for dq_lim (default: 50).")
    ap.add_argument("--output_max_scale", type=float, default=None,
                    help="Scale output_max for ALL joints. Replaces default J4 2x boost.")
    args = ap.parse_args()

    # ── Load sim trajectory from NPZ ──
    print(f"[sim_view] Loading sim trajectory from {args.sim_npz}")
    npz = np.load(args.sim_npz)
    assert "joint_states_sim" in npz, \
        f"NPZ must contain 'joint_states_sim', found: {list(npz.keys())}"
    joint_states_sim = npz["joint_states_sim"].astype(np.float32)

    # Gripper: prefer gripper_commands_human → gripper_commands → derive from gripper_states_sim
    if "gripper_commands_human" in npz:
        gripper_commands = npz["gripper_commands_human"].astype(np.float32)
        if gripper_commands.ndim == 2:
            gripper_commands = gripper_commands[:, 0]
        print(f"[sim_view] Using gripper_commands_human: {gripper_commands.shape}")
    elif "gripper_commands" in npz:
        gripper_commands = npz["gripper_commands"].astype(np.float32)
        if gripper_commands.ndim == 2:
            gripper_commands = gripper_commands[:, 0]
        print(f"[sim_view] Using gripper_commands: {gripper_commands.shape}")
    elif "gripper_states_sim" in npz:
        g = npz["gripper_states_sim"].astype(np.float32)
        gripper_commands = np.where(g.mean(axis=1) > 0.02, 1.0, -1.0).astype(np.float32)
        print(f"[sim_view] Derived gripper commands from gripper_states_sim: {gripper_commands.shape}")
    else:
        gripper_commands = np.ones(joint_states_sim.shape[0], dtype=np.float32) * -1.0
        print("[sim_view] No gripper data found, defaulting to open (-1)")

    T = joint_states_sim.shape[0]
    print(f"[sim_view] joint_states_sim shape: {joint_states_sim.shape}  T={T}")

    # ── Load humanized.npz for init pose (optional) ──
    q_human_0 = None
    if args.init_humanized_pose:
        if args.humanized_npz is None:
            print("[WARN] --init_humanized_pose requires --humanized_npz; ignoring.")
        else:
            hum_data = np.load(args.humanized_npz)
            q_human_0 = hum_data["joint_states_human"][0].astype(np.float64)
            print(f"[sim_view] Loaded q_human[0] for init pose fix")

    # ── Load HDF5 for initial state ──
    f, d, states, actions, joint_states_demo, gripper_states = load_demo(args.hdf5, args.demo_idx)

    dq_lim = dq_limits_from_joint_states(joint_states_sim, margin=args.clip_margin)
    print(f"[sim_view] dq_lim = {dq_lim}")

    task_name = args.task or infer_task_name_from_filename(args.hdf5)
    print(f"[sim_view] suite={args.suite}, task={task_name}")

    B = get_benchmark(args.suite)()
    task_idx = find_task_index(B, task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)
    print(f"[sim_view] task_idx={task_idx}, bddl={bddl_path}")

    # ── Video setup ──
    if args.out_video.endswith(".mp4"):
        video_path = args.out_video
    else:
        video_path = f"{args.out_video}.mp4"
    fps = args.video_fps
    W, H = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(video_path, fourcc, fps, (W, H))

    def write_frame(env):
        frame = env.sim.render(width=W, height=H, camera_name="frontview")
        frame = cv2.flip(frame, 0)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video.write(bgr)

    # ── Create env & replay ──
    env = None
    try:
        env_cls = ControlEnv if args.render else OffScreenRenderEnv
        env_kwargs = dict(
            bddl_file_name=bddl_path,
            robots=["Panda"],
            controller="JOINT_POSITION",
            gripper_types="default",
            has_renderer=args.render,
            has_offscreen_renderer=(not args.render),
            render_camera="frontview",
            control_freq=args.control_freq,
            horizon=1000,
            ignore_done=True,
            hard_reset=True,
            use_camera_obs=False,
        )
        env = env_cls(**env_kwargs)

        low, high = get_action_bounds(env)
        print(f"[sim_view] action_dim = {low.shape[0]}")

        _ = env.reset()
        if args.render:
            patch_viewer_size(env, W, H)

        # Set initial state from demo
        if states is not None:
            env.set_init_state(states[0])
            print("[sim_view] Set init_state from demo states[0]")
        else:
            print("[sim_view] No demo states; using env.reset() initial state")

        base_env = get_base_env(env)
        robot = base_env.robots[0]
        ctrl = robot.controller

        # Patch controller output limits (same as A_libero_joint_replay.py)
        ctrl.output_max = np.array(dq_lim, dtype=np.float32)
        ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
        if args.output_max_scale is not None:
            ctrl.output_max *= args.output_max_scale
            ctrl.output_min *= args.output_max_scale
        else:
            ctrl.output_max[3] *= 2.0
            ctrl.output_min[3] *= 2.0
        ctrl.kp = np.ones(7) * args.inner_kp
        inner_kd = args.inner_kd if args.inner_kd is not None else 2.0 * np.sqrt(args.inner_kp)
        ctrl.kd = np.ones(7) * inner_kd
        print(f"[sim_view] Patched ctrl: output_max={ctrl.output_max}, kp={args.inner_kp}, kd={inner_kd:.2f}")

        sim = base_env.sim
        arm_qpos_idx = get_panda_arm_qpos_indices(sim)

        raw_model, raw_data, mj_forward, qpos = unwrap_mj(sim)

        dt = 1.0 / float(args.control_freq)
        sleep_dt = dt / max(args.speed, 1e-6)

        # Re-set initial state (matches A_libero_joint_replay.py pattern)
        if states is not None:
            init_st = states[0].copy()
            if q_human_0 is not None:
                # Flattened state = [time, qpos[0], qpos[1], ...], so qpos offset is +1
                for i, idx in enumerate(arm_qpos_idx):
                    init_st[idx + 1] = q_human_0[i]
                print("[sim_view] init_humanized_pose: replaced arm qpos with q_human[0]")
            env.set_init_state(init_st)

        print(f"[sim_view] Replaying {T} timesteps …")

        for t in range(T):
            q_target = joint_states_sim[t].astype(np.float32)
            g_cmd = gripper_commands[t]

            action = joints_target_to_action(
                sim=sim,
                base_env=base_env,
                raw_data=raw_data,
                arm_qpos_idx=arm_qpos_idx,
                q_target_7=q_target,
                g_cmd=g_cmd,
                action_dim=low.shape[0],
                Kp=1.8,
            )

            obs, rew, done, info = env.step(action)

            if t % 50 == 0:
                print(f"[sim_view] t={t}/{T}")

            if args.render:
                safe_render(env)
                wait_ms = max(1, int(1000.0 * sleep_dt))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == 27 or key == ord("q"):
                    print("[sim_view] Quit (ESC/q).")
                    break
            else:
                time.sleep(sleep_dt)

            write_frame(env)

        video.release()
        print(f"[sim_view] Video saved: {video_path}")

    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        try:
            if f is not None:
                f.close()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
