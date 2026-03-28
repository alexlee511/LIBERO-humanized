# Approach-Aware Human-Likeness Projection Pipeline

## Overview

The humanization pipeline transforms Franka Panda 7-DOF robot demonstration
trajectories into more human-like joint configurations while preserving
task success (TCP path fidelity).  It operates in three stages:

1. **Approach Detection** (`A_preprocess_human_demo_2.py`) — computes a
   per-frame *approach blend* schedule $\beta_t \in [0,1]$ that identifies
   manipulation-critical phases (grasping, placing, end-of-trajectory).

2. **Null-Space Projection** (`A_elbow_projector_17.py`) — per-frame
   constrained optimization that projects each demo configuration into the
   null space of the TCP constraint, driven by human-likeness objectives
   whose weights adapt to $\beta_t$.

3. **Post-Processing** (`A_preprocess_human_demo_2.py`, main loop) —
   trajectory-level smoothing (bidirectional EMA), orientation-aware IK
   correction, and jerk-minimizing anti-jerk passes.

---

## 1  Approach Detection

### 1.1  TCP Speed Signal

Given demo joint states $\mathbf{q}^{\text{demo}}_t$ for $t = 0, \ldots, T{-}1$,
we compute TCP positions via forward kinematics:

$$\mathbf{p}_t = \text{FK}_{\text{TCP}}(\mathbf{q}^{\text{demo}}_t)$$

Raw per-frame TCP speed:

$$v_t = \frac{\|\mathbf{p}_{t+1} - \mathbf{p}_t\|}{\Delta t}, \quad v_0 = v_1$$

Smoothed speed $\bar{v}_t$ is obtained via a centered moving average of
window size $W_{\text{speed}} = 11$ frames, with edge-padding (replicate
boundary values).

The adaptive speed threshold:

$$v_{\text{thresh}} = \max\!\bigl(\alpha_{\text{speed}} \cdot \max_t \bar{v}_t,\; v_{\text{abs}}\bigr)$$

where $\alpha_{\text{speed}} = 0.25$ is the speed threshold fraction and
$v_{\text{abs}} = 0.0015\;\text{m/frame}$ is an absolute floor.

The speed blend signal:

$$s_t = \text{clip}\!\Bigl(1 - \frac{\bar{v}_t}{v_{\text{thresh}}},\; 0,\; 1\Bigr)$$

A **first-activation gate** suppresses $s_t = 0$ for all frames before the
first frame where $s_t > 0$ becomes active, preventing false positives at
the start of trajectories that begin stationary.

### 1.2  Gripper Transition Signal

Let gripper command sign changes define transitions:

$$\mathcal{T} = \bigl\{(t_k, d_k) : \text{sign}(g_{t_k}) \ne \text{sign}(g_{t_k - 1}),\; d_k \in \{\text{close}, \text{open}\}\bigr\}$$

For each transition at frame $t_k$, the gripper blend uses a trapezoidal
window with asymmetric lead/lag:

$$g^{\text{blend}}_t = \max_k\!\begin{cases}
  1 - \dfrac{t_k - t}{L_{\text{lead}}} & \text{if } t_k - L_{\text{lead}} \le t < t_k \\[6pt]
  1 - \dfrac{t - t_k}{L_{\text{lag}}}  & \text{if } t_k \le t \le t_k + L_{\text{lag}} \\[6pt]
  0 & \text{otherwise}
\end{cases}$$

where $L_{\text{lead}} = 10$ frames (0.5 s) and $L_{\text{lag}} = 5$ frames (0.25 s).

### 1.3  Tail Boost Signal

A linear ramp covering the last fraction of the trajectory:

$$\tau_t = \begin{cases}
  \beta_{\text{tail,max}} \cdot \dfrac{t - t_{\text{tail}}}{T - 1 - t_{\text{tail}}} & \text{if } t \ge t_{\text{tail}} \\[6pt]
  0 & \text{otherwise}
\end{cases}$$

where $t_{\text{tail}} = \lfloor T (1 - f_{\text{tail}}) \rfloor$,
$f_{\text{tail}} = 0.05$ (last 5%), and $\beta_{\text{tail,max}} = 0.7$.

### 1.4  Blend Combination, Smoothing, and Deadzone

The raw combined blend:

$$\beta^{\text{raw}}_t = \max(s_t,\; g^{\text{blend}}_t,\; \tau_t)$$

Gaussian smoothing with $\sigma = 5.0$ frames:

$$\tilde{\beta}_t = (\beta^{\text{raw}} * \mathcal{G}_\sigma)_t, \quad \tilde{\beta}_t = \text{clip}(\tilde{\beta}_t, 0, 1)$$

**Deadzone** — small residual blend values (from Gaussian tails) are
zeroed to prevent spurious orientation constraint activation:

$$\beta_t = \begin{cases}
  0 & \text{if } \tilde{\beta}_t < \delta_{\text{dz}} \\
  \tilde{\beta}_t & \text{otherwise}
\end{cases}$$

where $\delta_{\text{dz}} = 0.3$.

### 1.5  Parameter Summary (Approach Detection)

| Symbol | Parameter | Default | Description |
|--------|-----------|---------|-------------|
| $W_{\text{speed}}$ | `SPEED_SMOOTH_WINDOW` | 11 | Moving-average window (frames) |
| $\alpha_{\text{speed}}$ | `SPEED_THRESH_FRACTION` | 0.25 | Fraction of max speed → "slow" |
| $v_{\text{abs}}$ | `SPEED_THRESH_ABS` | 0.0015 | Absolute speed floor (m/frame) |
| $L_{\text{lead}}$ | `GRIPPER_LEAD_FRAMES` | 10 | Frames before gripper transition |
| $L_{\text{lag}}$ | `GRIPPER_LAG_FRAMES` | 5 | Frames after gripper transition |
| $\sigma$ | `BLEND_SMOOTH_SIGMA` | 5.0 | Gaussian smoothing sigma (frames) |
| $\delta_{\text{dz}}$ | `BLEND_DEADZONE` | 0.3 | Deadzone threshold |
| $f_{\text{tail}}$ | `TAIL_BLEND_FRACTION` | 0.05 | Last fraction for tail boost |
| $\beta_{\text{tail,max}}$ | `TAIL_BLEND_MAX` | 0.7 | Max tail boost value |

---

## 2  Null-Space Projection (v17 Projector)

### 2.1  Problem Formulation

At each frame $t$, given demo configuration $\mathbf{q}^{\text{demo}}_t
\in \mathbb{R}^7$, we seek a humanized configuration
$\mathbf{q}^{*}_t$ that satisfies:

$$\text{FK}_{\text{TCP}}(\mathbf{q}^{*}_t) = \text{FK}_{\text{TCP}}(\mathbf{q}^{\text{demo}}_t) = \mathbf{p}^{\text{TCP}}_t$$

while maximizing human-likeness.  The Panda arm has 7 DOF and the TCP
position constraint is 3-dimensional, leaving a 4-dimensional null space
for human-likeness optimization.

### 2.2  Warm Start

Each frame is warm-started from the previous frame's output plus the
inter-frame demo delta:

$$\mathbf{q}^{(0)}_t = \mathbf{q}^{*}_{t-1} + \bigl(\mathbf{q}^{\text{demo}}_t - \mathbf{q}^{\text{demo}}_{t-1}\bigr)$$

### 2.3  Soechting Elbow Model

The Soechting regression maps shoulder-to-wrist geometry to
physiologically natural elbow elevation and yaw angles.  Given shoulder
position $\mathbf{S}$ and wrist position $\mathbf{W}$, we convert the
vector $\mathbf{W} - \mathbf{S}$ to spherical coordinates $(r, \phi, \chi)$
in a medial reference frame, then apply:

$$\theta_{\text{elbow}} = a_e + b_e \phi + c_e \chi$$
$$\psi_{\text{elbow}} = a_y + b_y \phi + c_y \chi$$

Default regression coefficients (from Soechting & Flanders, 1989):

| Parameter | $a$ | $b$ | $c$ |
|-----------|-----|-----|-----|
| Elevation $\theta$ | 5.5 | 1.20 | 0.17 |
| Yaw $\psi$ | −15.4 | 0.45 | 0.85 |

The target elbow position $\mathbf{E}^{\text{Soech}}$ is reconstructed
using the upper arm length $L_1 = 0.316\;\text{m}$ and these angles.

### 2.4  Human Joint Limits

Six physiological joint limits (degrees):

| Joint | Lower | Upper |
|-------|-------|-------|
| J1 (shoulder flexion) | −90° | 130° |
| J2 (shoulder abduction) | −60° | 60° |
| J3 (shoulder rotation) | −150° | 150° |
| J4 (elbow flexion) | −150° | 0° |
| J5 (forearm pronation) | −90° | 80° |
| J6 (wrist flexion) | −60° | 60° |

J7 uses robot limits.  Effective limits:

$$q^{\text{eff}}_{\text{lo},i} = \max(q^{\text{human}}_{\text{lo},i},\; q^{\text{robot}}_{\text{lo},i}), \quad
q^{\text{eff}}_{\text{hi},i} = \min(q^{\text{human}}_{\text{hi},i},\; q^{\text{robot}}_{\text{hi},i})$$

The limit gradient uses a log-barrier with margin $m = 5°$:

$$\nabla_{\text{limit},i} = \begin{cases}
  q^{\text{eff}}_{\text{lo},i} + m - q_i & \text{if } q_i < q^{\text{eff}}_{\text{lo},i} + m \\
  q^{\text{eff}}_{\text{hi},i} - m - q_i & \text{if } q_i > q^{\text{eff}}_{\text{hi},i} - m \\
  0 & \text{otherwise}
\end{cases}$$

### 2.5  Phase 1 — Null-Space Gradient Descent

For $k = 1, \ldots, N_{\text{iter}}$ ($N_{\text{iter}} = 500$):

1. Forward kinematics: compute $\mathbf{p}^{\text{TCP}}, \mathbf{S},
   \mathbf{E}, \mathbf{W}_6, \mathbf{W}_7$ and their Jacobians.

2. TCP error: $\mathbf{e}_{\text{TCP}} = \mathbf{p}^{\text{TCP}}_{\text{target}} -
   \mathbf{p}^{\text{TCP}}(\mathbf{q}^{(k)})$

3. **Approach-adaptive weights** (Section 2.6): compute effective weights
   $w^{\text{eff}}_{\text{elbow}}, w^{\text{eff}}_{\text{link7}},
   w^{\text{eff}}_{\text{ori}}, w^{\text{eff}}_{\text{posture}}$ and
   the per-joint preference mask $\mathbf{m}^{\text{eff}}$.

4. Assemble the human-likeness gradient:

$$\mathbf{g} = w^{\text{eff}}_{\text{elbow}} \, \mathbf{J}_E^\top (\mathbf{E}^{\text{Soech}} - \mathbf{E})
+ w^{\text{eff}}_{\text{link7}} \, \bigl(\mathbf{m}^{\text{eff}} \odot \mathbf{J}_{W7}^\top (\mathbf{W}^{\text{demo}}_7 - \mathbf{W}_7)\bigr)
+ w^{\text{eff}}_{\text{ori}} \, \mathbf{J}^{r\top}_{\text{TCP}} \, \mathbf{e}_{\text{ori}}
+ w_{\text{limit}} \, \nabla_{\text{limit}}$$
$$+ w^{\text{eff}}_{\text{posture}} \, (\mathbf{q}^{\text{demo}} - \mathbf{q}^{(k)})$$

5. Null-space projection:

$$\mathbf{J}^+ = \mathbf{J}^\top_{\text{TCP}} (\mathbf{J}_{\text{TCP}} \mathbf{J}^\top_{\text{TCP}} + \lambda \mathbf{I}_3)^{-1}$$
$$\mathbf{N} = \mathbf{I}_7 - \mathbf{J}^+ \mathbf{J}_{\text{TCP}}$$

6. Update:

$$\Delta\mathbf{q} = \mathbf{J}^+ \mathbf{e}_{\text{TCP}} + \mathbf{N} \mathbf{g}$$
$$\mathbf{q}^{(k+1)} = \text{clip}\bigl(\mathbf{q}^{(k)} + \text{clip}(\Delta\mathbf{q}, \pm\eta),\; \mathbf{q}_{\text{lo}},\; \mathbf{q}_{\text{hi}}\bigr)$$

where $\lambda = 10^{-6}$ (DLS damping) and $\eta = 0.05$ (step clip).

### 2.6  Approach-Adaptive Weights (v17)

Given the approach blend $\beta_t$ from Section 1:

$$w^{\text{eff}}_{\text{elbow}} = w_{\text{elbow}} \cdot \bigl(1 - (1 - \gamma_{\text{damp}}) \cdot \beta_t\bigr)$$

$$w^{\text{eff}}_{\text{link7}} = w_{\text{link7}} \cdot (1 + \kappa_{\text{link7}} \cdot \beta_t)$$

$$w^{\text{eff}}_{\text{ori}} = w_{\text{ori}} + \kappa_{\text{ori}} \cdot \beta_t$$

$$w^{\text{eff}}_{\text{posture}} = w_{\text{posture}} \cdot (1 + \kappa_{\text{posture}} \cdot \beta_t)$$

The per-joint preference mask for the link7 gradient:

$$m^{\text{eff}}_i = \begin{cases}
  \alpha_{14} + \kappa_{14} (1 - \alpha_{14}) \beta_t & i \in \{1,2,3,4\} \\
  \alpha_5 & i = 5 \\
  1.0 & i \in \{6,7\}
\end{cases}$$

The **orientation error** $\mathbf{e}_{\text{ori}}$ uses axis-angle
representation:

$$\mathbf{R}_{\text{err}} = \mathbf{R}^{\text{demo}}_{\text{TCP}} (\mathbf{R}^{\text{cur}}_{\text{TCP}})^{-1}, \quad
\theta = \arccos\!\left(\frac{\text{tr}(\mathbf{R}_{\text{err}}) - 1}{2}\right)$$
$$\mathbf{e}_{\text{ori}} = \frac{\theta}{2\sin\theta} \begin{pmatrix} R_{32} - R_{23} \\ R_{13} - R_{31} \\ R_{21} - R_{12} \end{pmatrix}$$

### 2.7  Phase 2 — Fine TCP Correction

For $k = 1, \ldots, 300$: damped least-squares IK with step clip 0.005
and tolerance $10^{-6}\;\text{m}$:

$$\Delta\mathbf{q} = \mathbf{J}^\top_{\text{TCP}} (\mathbf{J}_{\text{TCP}}\mathbf{J}^\top_{\text{TCP}} + \lambda \mathbf{I}_3)^{-1} \mathbf{e}_{\text{TCP}}$$

### 2.8  Parameter Summary (Projector)

| Symbol | Parameter | Default | Description |
|--------|-----------|---------|-------------|
| $N_{\text{iter}}$ | `max_iters` | 500 | Phase 1 iterations |
| $N_{\text{fine}}$ | `fine_iters` | 300 | Phase 2 iterations |
| $\lambda$ | `damping` | $10^{-6}$ | DLS damping |
| $\eta$ | `step_clip` | 0.05 | Max step per iteration |
| $w_{\text{elbow}}$ | `w_elbow` | 8.0 | Soechting elbow weight |
| $w_{\text{link7}}$ | `w_link7` | 6.0 | Link7 weight |
| $w_{\text{limit}}$ | `w_limit` | 20.0 | Joint limit barrier weight |
| $w_{\text{posture}}$ | `w_posture` | 0.05 | Stay-near-demo weight |
| $w_{\text{ori}}$ | `w_ori` | 0.0 | Baseline orientation weight |
| $\kappa_{\text{ori}}$ | `approach_ori_boost` | 8.0 | Orientation ramp at $\beta=1$ |
| $\kappa_{\text{link7}}$ | `approach_link7_boost` | 1.5 | Link7 ramp at $\beta=1$ |
| $\kappa_{14}$ | `approach_j14_restore` | 0.3 | J1–J4 damp restoration |
| $\kappa_{\text{posture}}$ | `approach_posture_boost` | 2.0 | Posture ramp at $\beta=1$ |
| $\gamma_{\text{damp}}$ | `approach_elbow_damp` | 0.8 | Elbow weight at $\beta=1$ |
| $\alpha_5$ | `link7_j5_boost` | 2.5 | J5 amplification |
| $\alpha_{14}$ | `link7_j14_damp` | 0.3 | J1–J4 dampening |

---

## 3  Post-Processing

### 3.1  Bidirectional Exponential Moving Average

To smooth temporal discontinuities from per-frame optimization:

$$\mathbf{q}^{\text{fwd}}_t = \alpha_s \, \mathbf{q}^{\text{fwd}}_{t-1} + (1 - \alpha_s) \, \mathbf{q}^{*}_t, \quad t = 0 \ldots T{-}1$$
$$\mathbf{q}^{\text{bwd}}_t = \alpha_s \, \mathbf{q}^{\text{bwd}}_{t+1} + (1 - \alpha_s) \, \mathbf{q}^{*}_t, \quad t = T{-}1 \ldots 0$$
$$\bar{\mathbf{q}}_t = \tfrac{1}{2}(\mathbf{q}^{\text{fwd}}_t + \mathbf{q}^{\text{bwd}}_t)$$

with $\alpha_s = 0.3$.  The process is repeated for up to
$N_{\text{pass}} = 5$ passes until $\max_t |\Delta q_{t,j}| <
\Delta_{\text{thresh}} = 5°$ for all joints $j$.

### 3.2  Orientation-Aware IK Correction

After each smoothing pass, TCP fidelity is restored using 6-DOF
damped least-squares IK.  The **orientation weight is scaled by the
approach blend**:

$$w^{\text{ori}}_t = w_{\text{ori,post}} \cdot \beta_t$$

where $w_{\text{ori,post}} = 1.0$.  This means free-motion frames
($\beta_t = 0$) use position-only IK (3-DOF), while manipulation
frames use full position+orientation IK (6-DOF).

The IK error vector:

$$\mathbf{e}_t = \begin{pmatrix} \mathbf{p}^{\text{target}} - \mathbf{p} \\
w^{\text{ori}}_t \cdot \mathbf{e}_{\text{ori}} \end{pmatrix} \in \mathbb{R}^6$$

with Jacobian $\mathbf{J}_6 = \begin{pmatrix} \mathbf{J}_p \\ w^{\text{ori}}_t \cdot \mathbf{J}_r \end{pmatrix}$.

### 3.3  Anti-Jerk Smoothing

Per-joint jerk is computed as:

$$j_{t,i} = |q_{t+1,i} - 2q_{t,i} + q_{t-1,i}|$$

For joints with $\max_t j_{t,i} > 5° \cdot (\pi/180)$, a centered
moving average (window = 5) is applied, followed by
partial-Jacobian 6-DOF IK with frozen stable joints.

An **amplification guard** checks whether each anti-jerk pass actually
reduced the max jerk.  If jerk increases by more than a factor of 1.2,
the pass is reverted:

$$\text{if } \max j^{\text{after}} > 1.2 \cdot \max j^{\text{before}}: \quad \text{revert}$$

Anti-jerk orientation weight:

$$w^{\text{ori,aj}}_t = w_{\text{ori,aj}} \cdot \beta_t$$

where $w_{\text{ori,aj}} = 0.5$.

### 3.4  Parameter Summary (Post-Processing)

| Symbol | Parameter | Default | Description |
|--------|-----------|---------|-------------|
| $\alpha_s$ | `SMOOTH_ALPHA` | 0.3 | EMA smoothing factor |
| $N_{\text{pass}}$ | `MAX_SMOOTH_PASSES` | 5 | Max smoothing iterations |
| $\Delta_{\text{thresh}}$ | `DELTA_THRESH_DEG` | 5.0° | Convergence threshold |
| $N_{\text{IK}}$ | `TCP_FIX_ITERS` | 80 | IK iterations per frame |
| $w_{\text{ori,post}}$ | `--ori_weight` | 1.0 | Post-process orientation weight |
| $w_{\text{ori,aj}}$ | `--ori_weight_antijerk` | 0.5 | Anti-jerk orientation weight |
| Jerk MA window | — | 5 | Anti-jerk smoothing window |
| Guard factor | — | 1.2 | Amplification revert threshold |

---

## 4  Evaluation Metrics

Five human-likeness metrics, each logistically normalized:

$$m_i = \frac{1}{1 + \exp\!\bigl(\tfrac{5}{x_{0,i}} (r_i - x_{0,i})\bigr)}$$

where $r_i$ is the raw metric value and $x_{0,i}$ is the inflection point.

| Metric | $x_{0,i}$ | Weight $w_i$ | Description |
|--------|-----------|---------------|-------------|
| HJL | 0.48 | 0.16 | Human Joint Limit adherence |
| MJE | 0.0002 | 0.48 | Minimum Jerk Error |
| SOAq | 0.34 | 0.12 | Soechting quaternion |
| SOAx | 0.20 | 0.12 | Soechting Cartesian (elbow position) |
| EEA | 0.30 | 0.12 | Elbow Elevation Angle |

Unified score:

$$H = \sum_{i=1}^{5} w_i \cdot m_i$$

noMJE score (for analysis):

$$H_{\text{noMJE}} = \frac{\sum_{i \ne \text{MJE}} w_i \cdot m_i}{\sum_{i \ne \text{MJE}} w_i}$$

---

## 5  File Structure

| File | Role |
|------|------|
| `A_preprocess_human_demo.py` | v1 preprocessor (no approach detection, 3-DOF IK) |
| `A_preprocess_human_demo_2.py` | v2 preprocessor (approach detection, 6-DOF IK) |
| `A_elbow_projector_16.py` | v16 projector (constant weights, no orientation) |
| `A_elbow_projector_17.py` | v17 projector (approach-adaptive weights + orientation) |
| `A_projector_check_task.py` | Per-task pipeline orchestrator (preprocess → replay → eval) |
| `A_human_likeness_evaluate.py` | Metric computation (5 metrics + unified score) |
| `A_libero_joint_replay.py` | MuJoCo joint replay with success checking |
