#!/usr/bin/env python3
"""
A_success_check.py
═══════════════════════════════════════════════════════════════
Lightweight task success checker — replays humanized joint angles
through the LIBERO environment (no video) and checks _check_success().

Much faster than full replay (~5-10s per demo vs ~30s).

Usage:
    python A_success_check.py --hdf5 path/to/demo.hdf5 --npz path/to/humanized.npz
    python A_success_check.py --hdf5 path/to/demo.hdf5 --npz path/to/humanized.npz --out success.txt
"""

import argparse
import os
import sys
import time

import numpy as np

# ── LIBERO imports ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from libero.libero.benchmark import get_benchmark
from libero.libero.envs import OffScreenRenderEnv as ControlEnv
import h5py


def infer_task_name(hdf5_path: str) -> str:
    base = os.path.basename(hdf5_path)
    if base.endswith("_demo.hdf5"):
        base = base[: -len("_demo.hdf5")]
    return base


def load_demo(hdf5_path, demo_idx):
    """Load states, actions, joint_states, gripper_states from HDF5."""
    f = h5py.File(hdf5_path, "r")
    demo_key = f"data/demo_{demo_idx}"
    d = f[demo_key]
    states = d["states"][:] if "states" in d else None
    actions = d["actions"][:]
    joint_states = d["obs/joint_states"][:] if "obs" in d and "joint_states" in d["obs"] else None
    gripper_states = d["obs/gripper_states"][:] if "obs" in d and "gripper_states" in d["obs"] else None
    return f, states, actions, joint_states, gripper_states


def get_base_env(env):
    """Unwrap to the base robosuite env."""
    e = env
    for _ in range(20):
        if hasattr(e, "env"):
            e = e.env
        elif hasattr(e, "_wrapped_env"):
            e = e._wrapped_env
        else:
            break
    return e


def get_panda_arm_qpos_indices(sim):
    """Get qpos indices for the 7 arm joints."""
    model = sim.model
    indices = []
    for i in range(1, 8):
        jname = f"robot0_joint{i}"
        jid = model.joint_name2id(jname)
        addr = model.jnt_qposadr[jid]
        indices.append(addr)
    return indices


def get_action_bounds(env):
    """Get action space bounds from env."""
    e = env
    for _ in range(20):
        if hasattr(e, "action_space"):
            sp = e.action_space
            return sp.low.copy(), sp.high.copy()
        if hasattr(e, "env"):
            e = e.env
        elif hasattr(e, "_wrapped_env"):
            e = e._wrapped_env
        else:
            break
    raise RuntimeError("Cannot find action_space")


def main():
    ap = argparse.ArgumentParser(description="Lightweight task success checker")
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--npz", type=str, required=True, help="Path to humanized NPZ")
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--demo_idx", type=int, default=0)
    ap.add_argument("--out", type=str, default=None, help="Output success file path")
    ap.add_argument("--task", type=str, default=None)
    args = ap.parse_args()

    t0 = time.time()

    # Load humanized joints
    npz_data = np.load(args.npz, allow_pickle=True)
    joint_states = npz_data["joint_states_human"].astype(np.float32)
    T = joint_states.shape[0]
    print(f"[Info] Loaded humanized joints: {joint_states.shape}")

    # Load demo data (for actions/states/gripper)
    f, states, actions, js_demo, gripper_states = load_demo(args.hdf5, args.demo_idx)

    # Setup env
    task_name = args.task or infer_task_name(args.hdf5)
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        has_renderer=False,
        has_offscreen_renderer=False,  # No rendering needed!
        use_camera_obs=False,
        horizon=2000,
        ignore_done=True,
        hard_reset=True,
    )

    base_env = get_base_env(env)
    sim = base_env.sim

    arm_qpos_idx = get_panda_arm_qpos_indices(sim)
    low, high = get_action_bounds(env)
    action_dim = low.shape[0]

    # Compute dq limits
    dq = np.abs(np.diff(joint_states, axis=0))
    dq_lim = np.maximum(dq.max(axis=0), 1e-4) * 50.0

    robot = base_env.robots[0]
    ctrl = robot.controller
    ctrl.output_max = np.array(dq_lim, dtype=np.float32)
    ctrl.output_min = -np.array(dq_lim, dtype=np.float32)
    ctrl.output_max[3] *= 2.0
    ctrl.output_min[3] *= 2.0

    # Reset and set initial state
    _ = env.reset()
    if states is not None:
        env.set_init_state(states[0])

    # Try to get raw_data for reading qpos
    try:
        import mujoco
        raw_data = mujoco.MjData.from_buffer(sim.data._data) if hasattr(sim.data, "_data") else sim.data
    except Exception:
        raw_data = sim.data

    # Replay loop (no video, no logging)
    task_success = False
    task_success_step = None

    for t in range(T):
        q_target = joint_states[t].astype(np.float32)
        g_cmd = actions[t][6] if t < len(actions) else 0.0

        # Read current q
        try:
            q_cur = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        except Exception:
            q_cur = np.array([sim.data.qpos[i] for i in arm_qpos_idx], dtype=np.float32)

        dq_des = q_target - q_cur

        if ctrl is not None and hasattr(ctrl, "output_max"):
            dq_max = np.array(ctrl.output_max, dtype=np.float32).reshape(-1)[:7]
            dq_max = np.maximum(dq_max, 1e-6)
        else:
            dq_max = np.ones(7, dtype=np.float32) * 0.05

        u = np.clip(dq_des / dq_max, -1.0, 1.0).astype(np.float32)

        action = np.zeros(action_dim, dtype=np.float32)
        action[:7] = u
        action[7] = g_cmd

        obs, rew, done, info = env.step(action)

        if done and not task_success:
            task_success = True
            task_success_step = t
            print(f"[Success] Task completed at timestep {t}/{T}")

    elapsed = time.time() - t0

    # Print result
    print(f"\n{'='*50}")
    if task_success:
        print(f"  TASK SUCCESS at step {task_success_step}/{T}")
    else:
        print(f"  TASK FAILED after {T} steps")
    print(f"  Time: {elapsed:.1f}s")
    print(f"{'='*50}")

    # Save result
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as sf:
            sf.write(f"demo_idx={args.demo_idx}\n")
            sf.write(f"task_success={task_success}\n")
            sf.write(f"task_success_step={task_success_step}\n")
            sf.write(f"total_steps={T}\n")
        print(f"[OK] {args.out}")

    # Cleanup
    try:
        env.close()
    except Exception:
        pass
    try:
        f.close()
    except Exception:
        pass

    # Return code: 0=success, 1=failed
    # (But always exit 0 so batch doesn't think there's an error)
    # Encode result in stdout for parsing
    print(f"RESULT:success={task_success}:step={task_success_step}:total={T}")


if __name__ == "__main__":
    main()
