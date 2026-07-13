#!/usr/bin/env python3
"""FK-level TCP analysis: determine whether TCP mismatch originates in
humanized joints (projection quality) or in sim physics (tracking error).

For each task we compute:
  FK(q_demo)  -> tcp_demo_fk   (original joints through forward kinematics)
  FK(q_human) -> tcp_human_fk  (humanized joints through FK)
  sim(q_human)-> tcp_sim       (what sim actually achieves, from sim NPZ ee_pos)
  ee_pos_hdf5                  (original demo's recorded EE pos)

Decomposition:
  projection_err = tcp_human_fk - tcp_demo_fk   (IK/projection quality)
  tracking_err   = tcp_sim      - tcp_human_fk   (sim can't follow joints)
  total_err      = tcp_sim      - tcp_demo_fk     = projection + tracking
"""

import numpy as np, os, sys, glob, h5py
_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, os.path.join(_SCRIPTS_DIR, '..'))

import mujoco
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

CHECK_DIR  = os.path.join(_SCRIPTS_DIR, 'result/check_v17/libero_10')
DATASET_DIR = os.path.join(_SCRIPTS_DIR, '..', 'libero', 'datasets', 'libero_10')

def get_env_for_task(tname, suite='libero_10'):
    bddl_file = os.path.join(get_libero_path('bddl_files'), suite, tname + '.bddl')
    env_args = {
        'bddl_file_name': bddl_file,
        'camera_heights': 256,
        'camera_widths': 256,
    }
    env = OffScreenRenderEnv(**env_args)
    env.reset()
    env.seed(0)
    return env

def fk_batch(env, joint_traj):
    """Compute TCP positions for a trajectory of joint angles using FK."""
    model = env.sim.model._model
    data  = env.sim.data._data
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_grip_site')
    
    T = len(joint_traj)
    tcp_pos = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:7] = joint_traj[t]
        mujoco.mj_forward(model, data)
        tcp_pos[t] = data.site_xpos[site_id].copy()
    return tcp_pos


def analyze_task(tname, suite='libero_10'):
    task_dir = os.path.join(CHECK_DIR, f'{tname}_demo_v17')
    demo_dirs = sorted(glob.glob(os.path.join(task_dir, 'humanized_demo', 'demo_*')))
    if not demo_dirs:
        return None
    
    demo_dir = demo_dirs[-1]
    demo_tag = os.path.basename(demo_dir)
    demo_idx = int(demo_tag.split('_')[1])
    
    npz_file = os.path.join(demo_dir, 'humanized.npz')
    sim_file = os.path.join(demo_dir, 'humanized_sim.npz')
    if not os.path.isfile(npz_file) or not os.path.isfile(sim_file):
        return None
    
    d = np.load(npz_file)
    s = np.load(sim_file, allow_pickle=True)
    
    q_demo  = d['joint_states_demo']
    q_human = d['joint_states_human']
    q_sim   = s['joint_states_sim']
    tcp_sim = s['ee_pos']
    success = bool(s['task_success'])
    
    T = min(len(q_demo), len(q_human), len(q_sim), len(tcp_sim))
    
    # Get original EE pos from HDF5
    hdf5_path = os.path.join(DATASET_DIR, f'{tname}_demo.hdf5')
    with h5py.File(hdf5_path, 'r') as f:
        dk = f'data/demo_{demo_idx}'
        for k in ['ee_pos', 'robot0_eef_pos']:
            if k in f[dk+'/obs']:
                ee_pos_hdf5 = np.array(f[dk+'/obs/'+k])
                break
    
    T = min(T, len(ee_pos_hdf5))
    
    # Compute FK
    env = get_env_for_task(tname, suite)
    tcp_demo_fk  = fk_batch(env, q_demo[:T])
    tcp_human_fk = fk_batch(env, q_human[:T])
    env.close()
    
    # Compute errors (mm)
    projection_err = np.linalg.norm(tcp_human_fk - tcp_demo_fk, axis=1) * 1000
    tracking_err   = np.linalg.norm(tcp_sim[:T] - tcp_human_fk, axis=1) * 1000
    total_err      = np.linalg.norm(tcp_sim[:T] - tcp_demo_fk, axis=1) * 1000
    fk_vs_hdf5     = np.linalg.norm(tcp_demo_fk - ee_pos_hdf5[:T], axis=1) * 1000  # sanity: should be ~0
    
    return {
        'name':    tname,
        'success': success,
        'T':       T,
        'demo_idx': demo_idx,
        'projection_err': projection_err,
        'tracking_err':   tracking_err,
        'total_err':      total_err,
        'fk_vs_hdf5':     fk_vs_hdf5,
        # Raw data for detailed analysis
        'tcp_demo_fk':  tcp_demo_fk,
        'tcp_human_fk': tcp_human_fk,
        'tcp_sim':      tcp_sim[:T],
        'ee_pos_hdf5':  ee_pos_hdf5[:T],
    }


if __name__ == '__main__':
    all_tasks = sorted([d.replace('_demo_v17','') for d in os.listdir(CHECK_DIR) 
                        if os.path.isdir(os.path.join(CHECK_DIR, d))])
    
    print("="*130)
    print(f"{'Task':55s} {'S':1s} {'T':>3s} | {'proj_max':>8s} {'proj_mean':>9s} | {'track_max':>9s} {'track_mean':>10s} | {'total_max':>9s} {'total_mean':>10s} | {'fk_sanity':>9s}")
    print("-"*130)
    
    results = []
    for tname in all_tasks:
        r = analyze_task(tname)
        if r is None:
            print(f"{tname[:55]:55s} --- no data ---")
            continue
        results.append(r)
        
        p = r['projection_err']
        tr = r['tracking_err']
        tot = r['total_err']
        fk_s = r['fk_vs_hdf5']
        mark = '✓' if r['success'] else '✗'
        
        print(f"{tname[:55]:55s} {mark:1s} {r['T']:3d} | {p.max():7.1f}  {p.mean():8.1f}  | {tr.max():8.1f}  {tr.mean():9.1f}  | {tot.max():8.1f}  {tot.mean():9.1f}  | {fk_s.max():8.1f}")
    
    print("="*130)
    
    # Summary statistics
    succ = [r for r in results if r['success']]
    fail = [r for r in results if not r['success']]
    
    print(f"\nSummary (mm):")
    print(f"  Successful ({len(succ)} tasks):")
    if succ:
        print(f"    projection:  max={np.mean([r['projection_err'].max() for r in succ]):.1f}  mean={np.mean([r['projection_err'].mean() for r in succ]):.1f}")
        print(f"    tracking:    max={np.mean([r['tracking_err'].max() for r in succ]):.1f}  mean={np.mean([r['tracking_err'].mean() for r in succ]):.1f}")
        print(f"    total:       max={np.mean([r['total_err'].max() for r in succ]):.1f}  mean={np.mean([r['total_err'].mean() for r in succ]):.1f}")
    
    print(f"  Failed ({len(fail)} tasks):")
    if fail:
        print(f"    projection:  max={np.mean([r['projection_err'].max() for r in fail]):.1f}  mean={np.mean([r['projection_err'].mean() for r in fail]):.1f}")
        print(f"    tracking:    max={np.mean([r['tracking_err'].max() for r in fail]):.1f}  mean={np.mean([r['tracking_err'].mean() for r in fail]):.1f}")
        print(f"    total:       max={np.mean([r['total_err'].max() for r in fail]):.1f}  mean={np.mean([r['total_err'].mean() for r in fail]):.1f}")
    
    # Detailed timeline for the 2 "real" failures 
    real_failures = [r for r in fail if r['name'].startswith(('LIVING_ROOM_SCENE6', 'STUDY_SCENE1'))]
    for r in real_failures:
        print(f"\n--- Detailed: {r['name'][:65]} (demo_{r['demo_idx']:02d}) ---")
        T = r['T']
        for frac in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            t = min(int(frac * T), T-1)
            proj = r['projection_err'][t]
            trk  = r['tracking_err'][t]
            tot  = r['total_err'][t]
            marker = ' *** CRITICAL' if tot > 30 else ''
            print(f"  t={t:3d}/{T}: proj={proj:6.1f}mm  track={trk:6.1f}mm  total={tot:6.1f}mm{marker}")
        
        # Cumulative speed comparison
        vel_demo = np.linalg.norm(np.diff(r['tcp_demo_fk'], axis=0), axis=1) * 1000
        vel_human = np.linalg.norm(np.diff(r['tcp_human_fk'], axis=0), axis=1) * 1000
        vel_sim  = np.linalg.norm(np.diff(r['tcp_sim'], axis=0), axis=1) * 1000
        
        cum_demo = np.cumsum(vel_demo)
        cum_human = np.cumsum(vel_human)
        cum_sim  = np.cumsum(vel_sim)
        
        print(f"  Speed analysis:")
        print(f"    FK demo   mean speed: {vel_demo.mean():.2f} mm/frame")
        print(f"    FK human  mean speed: {vel_human.mean():.2f} mm/frame  ratio={vel_human.mean()/vel_demo.mean():.3f}")
        print(f"    Sim       mean speed: {vel_sim.mean():.2f} mm/frame   ratio={vel_sim.mean()/vel_demo.mean():.3f}")
        
        # Where does projection error spike?
        proj_over10 = np.where(r['projection_err'] > 10)[0]
        proj_over20 = np.where(r['projection_err'] > 20)[0]
        print(f"  Projection >10mm: first at t={proj_over10[0] if len(proj_over10) else 'never'}, count={len(proj_over10)}")
        print(f"  Projection >20mm: first at t={proj_over20[0] if len(proj_over20) else 'never'}, count={len(proj_over20)}")
        
        trk_over10 = np.where(r['tracking_err'] > 10)[0]
        print(f"  Tracking >10mm: first at t={trk_over10[0] if len(trk_over10) else 'never'}, count={len(trk_over10)}")
