import argparse
import os
import numpy as np
import mujoco
import cv2
import h5py

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv


# -------------------------------------------------------
# Utils
# -------------------------------------------------------

def unwrap_mujoco(sim):
    model = sim.model
    data = sim.data
    if hasattr(model, "_model"):
        model = model._model
    if hasattr(data, "_data"):
        data = data._data
    return model, data


# -------------------------------------------------------
# Render helpers
# -------------------------------------------------------

def render_frame(env, model, data, arm_qpos_adrs, q, tcp_site, tcp_body_id, tcp_rgba=None):
    """
    Render one frame.
    If tcp_rgba is not None, draw TCP site with that color.
    """
    data.qpos[arm_qpos_adrs] = q
    mujoco.mj_forward(model, data)

    if tcp_rgba is not None:
        tcp = data.xpos[tcp_body_id].copy()
        model.site_pos[tcp_site] = tcp
        model.site_rgba[tcp_site] = tcp_rgba
        mujoco.mj_forward(model, data)

    rgb = env.sim.render(
        width=640,
        height=480,
        camera_name="frontview",
    )
    img = cv2.flip(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0)
    return img


def extract_red_mask(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # red has two ranges in HSV
    lower1 = np.array([0, 120, 50])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 120, 50])
    upper2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)

    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return mask


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--hdf5", type=str, required=True)
    ap.add_argument("--demo_idx", type=int, required=True)
    ap.add_argument("--suite", type=str, default="libero_10")
    ap.add_argument("--out_dir", type=str, default=None)
    args = ap.parse_args()

    # ---------------------------------------------------
    # Load data
    # ---------------------------------------------------
    npz = np.load(args.npz)
    q_human = npz["joint_states_human"]
    task_name = npz["task_name"].item()
    demo_idx = int(npz["demo_idx"])

    with h5py.File(args.hdf5, "r") as f:
        demo = f["data"][f"demo_{args.demo_idx}"]
        q_demo = np.array(demo["obs"]["joint_states"], dtype=np.float32)[:, :7]

    T = min(len(q_human), len(q_demo))

    # ---------------------------------------------------
    # Output dir
    # ---------------------------------------------------
    if args.out_dir is None:
        out_dir = f"human_{task_name}_{demo_idx}_snapshot_tcp"
    else:
        out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[Info] Saving overlay snapshots to {out_dir}")

    # ---------------------------------------------------
    # Build env
    # ---------------------------------------------------
    B = get_benchmark(args.suite)()
    task_idx = B.get_task_names().index(task_name)
    bddl_path = B.get_task_bddl_file_path(task_idx)

    env = ControlEnv(
        bddl_file_name=bddl_path,
        robots=["Panda"],
        controller="JOINT_POSITION",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
    )

    model, data = unwrap_mujoco(env.sim)

    # ---------------------------------------------------
    # Joint / TCP ids
    # ---------------------------------------------------
    arm_joint_names = [
        "robot0_joint1","robot0_joint2","robot0_joint3",
        "robot0_joint4","robot0_joint5","robot0_joint6","robot0_joint7"
    ]
    arm_qpos_adrs = [
        int(model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        ])
        for jn in arm_joint_names
    ]

    tcp_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_eef"
    )

    tcp_site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"
    )

    # ---------------------------------------------------
    # Snapshot loop
    # ---------------------------------------------------
    for t in range(T):

        # human frame (base)
        img_human = render_frame(
            env, model, data,
            arm_qpos_adrs,
            q_human[t],
            tcp_site,
            tcp_body_id,
            tcp_rgba=[0, 0, 1, 1],   # 不畫 demo TCP
        )

        # demo TCP-only frame
        img_demo = render_frame(
            env, model, data,
            arm_qpos_adrs,
            q_demo[t],
            tcp_site,
            tcp_body_id,
            tcp_rgba=[1, 0, 0, 1],  # blue TCP
        )

        # extract demo TCP mask
        mask = extract_red_mask(img_demo)

        # overlay demo TCP onto human
        overlay = img_human.copy()
        overlay[mask > 0] = img_demo[mask > 0]

        cv2.imwrite(
            os.path.join(out_dir, f"frame_{t:04d}.png"),
            overlay
        )

        if t % 20 == 0:
            print(f"[Snapshot] {t}/{T}")

    print(f"[OK] Saved {T} frames")
    env.close()


if __name__ == "__main__":
    main()
