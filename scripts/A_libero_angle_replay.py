import argparse
import time
import h5py
import numpy as np
import cv2
import mujoco

from libero.libero.benchmark import get_benchmark
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv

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
    robosuite MjSim: only guarantees get_state / set_state / forward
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


def set_qpos(sim, arm_qpos_idx, grip_qpos_idx, q_arm7, q_grip2, zero_vel=True):
    # ✅ 這版 robosuite binding：用 sim.data / sim.model
    data = sim.data

    # 1) 一次把所有 qpos 寫完
    for i, adr in enumerate(arm_qpos_idx):
        data.qpos[adr] = float(q_arm7[i])
    for i, adr in enumerate(grip_qpos_idx):
        data.qpos[adr] = float(q_grip2[i])

    # 2) 通常要把速度清掉，不然下一次 forward / renderer 看到的會怪
    if zero_vel:
        data.qvel[:] = 0.0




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
    args = ap.parse_args()        
    
    env = None
    f = None

    # video_path = "replay_angle.mp4"
    video_path = "replay_state.mp4"
    fps = int(args.control_freq * args.speed)
    W, H = 640, 480

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(video_path, fourcc, fps, (W, H))
    def write_frame(env):
        # 用 MuJoCo offscreen 拿圖（最穩）
        rgb = env.sim.render(width=W, height=H, camera_name="frontview")  # RGB uint8
        bgr = rgb[..., ::-1]
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        video.write(bgr)

    try:

        f, d, states, actions, joint_states, gripper_states = load_demo(args.hdf5, args.demo_idx)
        print("joint_states:", None if joint_states is None else joint_states.shape)
        print("gripper_states:", None if gripper_states is None else gripper_states.shape)

        # print(f"states.shape: {None if states is None else states.shape}")
        # print(f"actions.shape: {None if actions is None else actions.shape}")
        # if actions is not None:
        #     print("per-dim abs max:", np.max(np.abs(actions), axis=0))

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

        # 2) make env (onscreen vs offscreen)
        env_cls = ControlEnv if args.render else OffScreenRenderEnv

        env = env_cls(
            bddl_file_name=bddl_path,
            robots=["Panda"],
            controller="OSC_POSE",          # ★ demo actions(7D) 最可能對應這個
            gripper_types="default",
            has_renderer=args.render,
            has_offscreen_renderer=(not args.render),
            render_camera="frontview",
            control_freq=args.control_freq,
            horizon=1000,
            ignore_done=True,
            hard_reset=True,
            use_camera_obs=False,           # replay action 本身通常不需要影像 obs
        )

        # print_renderer_info(env)
        # dump_render_handles(env)
        base_env = get_base_env(env)
        # print("base_env =", type(base_env))
        # print("base_env.control_freq =", getattr(base_env, "control_freq", None))
        # print("base_env.has_renderer =", getattr(base_env, "has_renderer", None))
        # print("base_env.has_offscreen_renderer =", getattr(base_env, "has_offscreen_renderer", None))
        
        # # 3) print nq/nv/nu & actuator names
        # print_mujoco_model_info(env)

        # sim = env.sim
        sim = base_env.sim 
        print("[Debug] sim =", sim)
        print("[Debug] type(sim) =", type(sim))
        print("[Debug] has data/_data =", hasattr(sim, "data"), hasattr(sim, "_data"))
        raw_model, raw_data, mj_forward, qpos = unwrap_mj(env.sim)

        arm_qpos_idx = get_panda_arm_qpos_indices(sim)
        grip_qpos_idx = get_gripper_qpos_indices(sim)  # 可能 None
        print("[Info] arm_qpos_idx =", arm_qpos_idx)
        print("[Info] grip_qpos_idx =", grip_qpos_idx)
        # 4) reset once
        _ = env.reset()

        # 5) t=0 set initial mujoco state ONCE (if available)
        if states is not None:
            init_state = states[0]
            print(f"[Info] set init_state from demo states[0], dim={init_state.shape}")
            env.set_init_state(init_state)
        else:
            print("[Warn] demo has no states; will replay from env.reset() initial state.")


        dt = 1.0 / float(args.control_freq)
        sleep_dt = dt / max(args.speed, 1e-6)

        if states is not None:
            env.set_init_state(states[0])

        T = joint_states.shape[0]

        for t in range(T):
            
            sim = base_env.sim  # <- 每一帧都重新拿，避免拿到被替換/釋放的舊 sim
            # set_qpos(sim, arm_qpos_idx, grip_qpos_idx, joint_states[t], gripper_states[t])

            # 1) set full state (time + qpos + qvel)
            sim.set_state_from_flattened(states[t])

            # 2) forward once AFTER all writes
            sim.forward()


            if (t % 20) == 0:
                get_state, _, _ = resolve_mj_handles(sim)
                st_dbg = get_state()
                print(
                    f"[t={t:03d}] target_q0={joint_states[t][0]: .4f} "
                    f"live_q0={float(st_dbg.qpos[arm_qpos_idx[0]]): .4f}"
                )


            # if args.render:
            #     safe_render(env)
                

            # 4) 讓 OpenCV 視窗更新（你現在這版 viewer 是 OpenCVRenderer）
            if args.render:            
                safe_render(env)
                wait_ms = max(1, int(1000.0 * sleep_dt))
                key = cv2.waitKey(wait_ms) & 0xFF

                    # ESC / q 離開
                if key == 27 or key == ord("q"):
                    print("[Info] Quit (ESC/q pressed).")
                    break
            else:
                time.sleep(sleep_dt)
            write_frame(env) 

        pass
            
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
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
