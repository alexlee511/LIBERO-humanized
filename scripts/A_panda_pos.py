# A_panda_pos.py
"""
Move Panda to a given 7-DOF joint pose (degrees) + gripper command, then save a snapshot.

Usage:
    python A_panda_pos.py \
        --hdf5 path/to/demo.hdf5 \
        --joints 0 -45 0 -135 0 90 45 \
        --gripper 1 \
        --out_image snapshot.png

    --joints : 7 joint angles in degrees (j1..j7)
    --gripper: +1 (open) or -1 (close)
    --render : show on-screen viewer while settling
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

from robosuite.controllers import load_controller_config


# ── helpers (reused from A_libero_joint_replay.py) ──────────────────────────

def _deg2rad(deg: float) -> float:
    return float(deg) * np.pi / 180.0


def _rad2deg(rad: float) -> float:
    return float(rad) * 180.0 / np.pi


def infer_task_name_from_filename(hdf5_path: str):
    base = hdf5_path.split("/")[-1]
    if base.endswith("_demo.hdf5"):
        base = base[: -len("_demo.hdf5")]
    return base


def find_task_index(benchmark, task_name: str):
    names = benchmark.get_task_names()
    task_name_norm = task_name.strip()
    for i, n in enumerate(names):
        if n == task_name_norm:
            return i
    for i, n in enumerate(names):
        if n.lower() == task_name_norm.lower():
            return i
    raise ValueError(f"Task name not found in suite. task_name={task_name_norm}")


def iter_env_layers(env, max_depth=20):
    """Yield (depth, env) from outermost to innermost wrapper."""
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
    """Best-effort on-screen render that walks the wrapper chain."""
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


def get_base_env(env):
    cur = env
    for attr in ("env", "_env", "unwrapped", "wrapped_env", "base_env", "inner_env"):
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
        adr = model.jnt_qposadr[jid]
        idx.append(int(adr))
    return idx


def get_gripper_qpos_indices(sim):
    model = sim.model
    names = ["gripper0_finger_joint1", "gripper0_finger_joint2"]
    idx = []
    for jn in names:
        jid = model.joint_name2id(jn)
        adr = model.jnt_qposadr[jid]
        idx.append(int(adr))
    return idx


def unwrap_mj(sim):
    def raw_of(obj, attr):
        if obj is None:
            return None
        return getattr(obj, attr, obj) if hasattr(obj, attr) else obj

    candidates = [sim] + [getattr(sim, a, None) for a in ("sim", "_sim", "_mj_sim")]
    for s in candidates:
        if s is None:
            continue
        m = raw_of(getattr(s, "model", None) or getattr(s, "_model", None), "_model")
        d = raw_of(getattr(s, "data", None) or getattr(s, "_data", None), "_data")
        if m is not None and d is not None:
            return m, d, lambda: mujoco.mj_forward(m, d), d.qpos
    raise RuntimeError("Cannot unwrap mujoco model/data")


def dq_limits_from_joint_states(joint_states, margin=2.0):
    dq = np.abs(joint_states[1:] - joint_states[:-1]).astype(np.float32)
    dq_lim = dq.max(axis=0)
    dq_lim = np.maximum(dq_lim, 1e-4)
    return dq_lim * margin


def joints_target_to_action(sim, base_env, raw_data, arm_qpos_idx, q_target_7, g_cmd, action_dim):
    """
    Build normalised JOINT_POSITION action to reach q_target_7.
    """
    robot = base_env.robots[0]
    ctrl = getattr(robot, "controller", None)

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
    action[7] = float(g_cmd)
    return action


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Move Panda to a 7-DOF joint pose and capture a snapshot.")
    ap.add_argument("--hdf5", type=str, required=True,
                    help="Path to a LIBERO demo HDF5 (used to set the scene / init state).")
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--task", type=str, default=None,
                    help="LIBERO task name (inferred from hdf5 filename if omitted).")
    ap.add_argument("--demo_idx", type=int, default=0,
                    help="Demo index inside the HDF5 (used only for the initial state).")
    ap.add_argument("--joints", type=float, nargs=7, required=True,
                    help="7 joint angles in DEGREES (j1 j2 j3 j4 j5 j6 j7).")
    ap.add_argument("--gripper", type=float, default=1.0,
                    help="Gripper command: +1 (open) or -1 (close).")
    ap.add_argument("--max_steps", type=int, default=5000,
                    help="Safety limit on max steps (will stop early when converged).")
    ap.add_argument("--control_freq", type=int, default=20)
    ap.add_argument("--render", action="store_true",
                    help="Show on-screen viewer while the arm is moving.")
    ap.add_argument("--no_display", action="store_true",
                    help="Skip displaying the final result image (just save it).")
    ap.add_argument("--out_image", type=str, default="panda_snapshot.png",
                    help="Output image path.")
    ap.add_argument("--camera", type=str, default="frontview",
                    help="Camera name for the snapshot.")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    env = None
    f_hdf5 = None

    try:
        # ---- load demo (only for initial scene state) ----
        f_hdf5 = h5py.File(args.hdf5, "r")
        d = f_hdf5["data"][f"demo_{args.demo_idx}"]
        states = np.array(d["states"]) if "states" in d else None
        joint_states_demo = np.array(d["obs"]["joint_states"]) if "joint_states" in d["obs"] else None

        # ---- resolve task / bddl ----
        task_name = args.task or infer_task_name_from_filename(args.hdf5)
        B = get_benchmark(args.suite)()
        task_idx = find_task_index(B, task_name)
        bddl_path = B.get_task_bddl_file_path(task_idx)
        print(f"[Info] suite={args.suite}  task={task_name}  idx={task_idx}")
        print(f"[Info] bddl={bddl_path}")

        # ---- create env ----
        env_cls = ControlEnv if args.render else OffScreenRenderEnv
        env = env_cls(
            bddl_file_name=bddl_path,
            robots=["Panda"],
            controller="JOINT_POSITION",
            gripper_types="default",
            has_renderer=args.render,
            has_offscreen_renderer=True,
            render_camera=args.camera,
            control_freq=args.control_freq,
            horizon=10000,
            ignore_done=True,
            hard_reset=True,
            use_camera_obs=False,
        )
        _ = env.reset()

        # ---- shrink on-screen viewer window ----
        if args.render:
            patch_viewer_size(env, width=args.width, height=args.height)

        # ---- set initial state from demo ----
        if states is not None:
            env.set_init_state(states[0])
            print("[Info] Initial state loaded from demo states[0].")

        # ---- env internals ----
        base_env = get_base_env(env)
        sim = base_env.sim
        arm_qpos_idx = get_panda_arm_qpos_indices(sim)
        grip_qpos_idx = get_gripper_qpos_indices(sim)
        raw_model, raw_data, mj_forward, qpos_ref = unwrap_mj(sim)

        action_dim = env.action_space.shape[0] if hasattr(env, "action_space") else 8

        # use default controller speed (no patching)
        robot = base_env.robots[0]
        ctrl = robot.controller
        print(f"[Info] ctrl.output_max = {getattr(ctrl, 'output_max', None)}")

        # ---- target in radians ----
        q_target_rad = np.array([_deg2rad(d) for d in args.joints], dtype=np.float32)
        g_cmd = float(np.clip(args.gripper, -1.0, 1.0))

        print(f"[Info] Target joints (deg): {[f'{v:+.2f}' for v in args.joints]}")
        print(f"[Info] Target joints (rad): {[f'{v:+.4f}' for v in q_target_rad]}")
        print(f"[Info] Gripper cmd: {g_cmd:+.0f}")

        # ---- step the env until the arm converges (no step limit) ----
        converge_tol = np.deg2rad(0.5)  # 0.5 degree tolerance
        settled = False

        for step in range(args.max_steps):
            action = joints_target_to_action(
                sim=sim,
                base_env=base_env,
                raw_data=raw_data,
                arm_qpos_idx=arm_qpos_idx,
                q_target_7=q_target_rad,
                g_cmd=g_cmd,
                action_dim=action_dim,
            )
            obs, rew, done, info = env.step(action)

            q_live = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
            err = np.abs(q_live - q_target_rad)
            max_err = err.max()

            if (step + 1) % 100 == 0 or step == 0:
                print(
                    f"  step {step+1:4d}  "
                    f"max_err={np.rad2deg(max_err):.3f}°  "
                    f"mean_err={np.rad2deg(err.mean()):.3f}°"
                )

            # on-screen render each step so the user can watch
            if args.render:
                safe_render(env)

            if max_err < converge_tol and step > 10:
                print(f"  Converged at step {step+1} (max_err={np.rad2deg(max_err):.3f}° < 0.5°)")
                settled = True
                break

        if not settled:
            q_live = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
            err = np.abs(q_live - q_target_rad)
            print(f"  [Warn] Did not converge after {args.max_steps} steps. "
                  f"max_err={np.rad2deg(err.max()):.3f}°")

        # ---- final joint report ----
        q_live = raw_data.qpos[np.array(arm_qpos_idx, dtype=np.int32)].astype(np.float32)
        print("\n[Result] Final joint positions:")
        for j in range(7):
            print(
                f"  j{j+1}: target={args.joints[j]:+8.2f}°  "
                f"live={_rad2deg(q_live[j]):+8.2f}°  "
                f"err={_rad2deg(q_live[j]) - args.joints[j]:+.3f}°"
            )

        g_live = sim.data.qpos[grip_qpos_idx]
        print(f"  gripper: cmd={g_cmd:+.0f}  live=[{g_live[0]:.4f}, {g_live[1]:.4f}]")

        # ---- TCP world position & orientation ----
        EE_SITE = "gripper0_grip_site"
        try:
            ee_pos = sim.data.get_site_xpos(EE_SITE).copy().astype(np.float32)
            ee_mat = sim.data.get_site_xmat(EE_SITE).copy().reshape(3, 3).astype(np.float32)
            print(f"\n[Result] TCP world position (site={EE_SITE}):")
            print(f"  x={ee_pos[0]:+.6f}  y={ee_pos[1]:+.6f}  z={ee_pos[2]:+.6f}")
            print(f"[Result] TCP orientation matrix:")
            for row in ee_mat:
                print(f"  [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}]")
        except Exception as e:
            print(f"[Warn] Could not read TCP pose: {e}")

        # ---- capture snapshot ----
        W, H = args.width, args.height
        rgb = sim.render(width=W, height=H, camera_name=args.camera)
        rgb = cv2.flip(rgb, 0)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        os.makedirs(os.path.dirname(args.out_image) or ".", exist_ok=True)
        cv2.imwrite(args.out_image, bgr)
        print(f"\n[Done] Snapshot saved to {args.out_image}  ({W}x{H})")

        # ---- display final result image ----
        if not args.no_display:
            cv2.imshow("Panda Final Pose", bgr)
            print("[Info] Press any key to close the image window...")
            cv2.waitKey(0)

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if f_hdf5 is not None:
            try:
                f_hdf5.close()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
