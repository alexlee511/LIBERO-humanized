# Approach-Aware Human-Likeness Projection Pipeline

## Overview

The humanization pipeline transforms Franka Panda 7-DOF robot demonstration
trajectories into more human-like joint configurations while preserving
task success (TCP path fidelity).  It operates in four stages:

0. **Input** — original HDF5 demo with 7-DOF joint states and gripper commands.
1. **Approach Detection** — computes a per-frame *approach blend*
   $\beta_t \in [0,1]$ identifying manipulation-critical phases.
2. **Null-Space Projection** — per-frame constrained optimization
   in the TCP null space, driven by human-likeness objectives.
3. **Post-Processing** — trajectory-level smoothing, orientation-aware
   IK correction, and jerk-minimizing anti-jerk passes.

Two system versions exist:

| Component | v1 system | v2 system |
|-----------|-----------|-----------|
| Preprocessor | `A_preprocess_human_demo.py` | `A_preprocess_human_demo_2.py` |
| Projector | `A_elbow_projector_16.py` | `A_elbow_projector_17.py` |
| Approach detection | None ($\beta_t = 0\;\forall t$) | Full (speed + gripper + tail) |
| IK DOF (projector) | 3-DOF position only | 3-DOF + 3-DOF orientation (adaptive) |
| IK DOF (post-process) | 3-DOF position only | 6-DOF position + orientation (adaptive) |

The v2 system is the recommended configuration and the focus of this document.

---

## 1  Kinematic Model and Reference Frames

### 1.1  Robot Model

The Franka Emika Panda is a 7-DOF revolute-joint serial manipulator.
The MuJoCo model exposes the following named bodies
(body index obtained via `mj_name2id`):

| Body name | Symbol | Kinematic role |
|-----------|--------|----------------|
| `robot0_link2` | $\mathbf{S}$ | Shoulder (rotation center of J1–J3) |
| `robot0_link4` | $\mathbf{E}$ | Elbow (joint 4 center) |
| `robot0_link6` | $\mathbf{W}_6$ | Wrist (Soechting wrist reference) |
| `robot0_link7` | $\mathbf{W}_7$ | Distal wrist (link7 soft-constraint target) |
| `gripper0_eef` | $\mathbf{p}^{\text{TCP}}$ | Tool center point (end-effector) |

The arm has two constant segment lengths:

$$L_1 = 0.316\;\text{m} \quad\text{(shoulder → elbow)}, \qquad
  L_2 = 0.384\;\text{m} \quad\text{(elbow → wrist)}$$

$$L_{\text{total}} = L_1 + L_2 = 0.700\;\text{m}$$

### 1.2  Coordinate Frame Convention

The Soechting model operates in a **medial** anatomical reference frame.
The MuJoCo world frame uses $(x, y, z)$ = (forward, left, up).
The mapping between frames:

$$\text{MuJoCo} \to \text{Medical}: \quad
\mathbf{v}^{\text{med}} = \begin{pmatrix} -v_y \\ v_x \\ v_z \end{pmatrix}$$

$$\text{Medical} \to \text{MuJoCo}: \quad
\mathbf{v}^{\text{muj}} = \begin{pmatrix} v_y^{\text{med}} \\ -v_x^{\text{med}} \\ v_z^{\text{med}} \end{pmatrix}$$

### 1.3  Human Joint Limits

Six physiological joint-angle limits constrain the first six joints
(J7 uses robot mechanical limits):

| Joint | Description | Lower (°) | Upper (°) |
|-------|-------------|-----------|-----------|
| J1 | Shoulder flexion/extension | −50 | 130 |
| J2 | Shoulder abduction | 0 | 101 |
| J3 | Shoulder rotation | 0 | 180 |
| J4 | Elbow flexion | −150 | 0 |
| J5 | Forearm pronation/supination | 10 | 170 |
| J6 | Wrist flexion/extension | 100 | 250 |

Effective per-joint limits combine human and robot mechanical limits:

$$q^{\text{eff}}_{\text{lo},i} = \max\!\bigl(q^{\text{human}}_{\text{lo},i},\; q^{\text{robot}}_{\text{lo},i}\bigr), \qquad
  q^{\text{eff}}_{\text{hi},i} = \min\!\bigl(q^{\text{human}}_{\text{hi},i},\; q^{\text{robot}}_{\text{hi},i}\bigr)$$

---

## 2  Approach Detection (v2 only)

The approach blend schedule $\beta_t \in [0,1]$ for $t = 0, \ldots, T{-}1$
identifies manipulation-critical frames where TCP orientation fidelity
is essential (grasping, placing, end-of-trajectory).

Three independent signals are computed and combined via element-wise maximum.

### 2.1  TCP Speed Signal

Given demo joint states $\mathbf{q}^{\text{demo}}_t$, TCP positions
via forward kinematics:

$$\mathbf{p}_t = \text{FK}_{\text{TCP}}\!\bigl(\mathbf{q}^{\text{demo}}_t\bigr)$$

Raw per-frame speed (in meters per frame at the demo control rate):

$$v_t = \|\mathbf{p}_{t} - \mathbf{p}_{t-1}\|, \qquad v_0 = 0$$

Smoothed speed $\bar{v}_t$ via centered moving average with window
$W_{\text{speed}}$, edge-padded (replicate boundary values):

$$\bar{v}_t = \frac{1}{W_{\text{speed}}} \sum_{k=-\lfloor W/2\rfloor}^{\lfloor W/2\rfloor} v_{\text{clamp}(t+k)}$$

The adaptive speed threshold:

$$v_{\text{thresh}} = \max\!\bigl(\alpha_{\text{speed}} \cdot \max_{t \ge 5} \bar{v}_t,\;\; v_{\text{abs}}\bigr)$$

The speed blend signal:

$$s_t = \text{clip}\!\Bigl(1 - \frac{\bar{v}_t}{v_{\text{thresh}}},\; 0,\; 1\Bigr)$$

A **first-activation gate** suppresses $s_t = 0$ for all frames before
the first frame where $\bar{v}_t > 0.5 \cdot v_{\text{thresh}}$,
preventing false positives from initially stationary robots.

### 2.2  Gripper Transition Signal

Gripper transitions are detected as sign changes in the gripper command:

$$\mathcal{T} = \bigl\{(t_k, d_k) : \text{sign}(g_{t_k}) \ne \text{sign}(g_{t_k-1}),\;
  d_k \in \{\text{close}, \text{open}\}\bigr\}$$

For each transition at frame $t_k$, a trapezoidal window with
asymmetric lead/lag:

$$g^{\text{blend}}_t = \max_k
\begin{cases}
  1 - \dfrac{t_k - t}{L_{\text{lead}}} & \text{if } t_k - L_{\text{lead}} \le t < t_k \\[6pt]
  1 - \dfrac{t - t_k}{L_{\text{lag}}}  & \text{if } t_k \le t \le t_k + L_{\text{lag}} \\[6pt]
  0 & \text{otherwise}
\end{cases}$$

### 2.3  Tail Boost Signal

A linear ramp covering the last fraction of the trajectory:

$$\tau_t =
\begin{cases}
  \beta_{\text{tail,max}} \cdot \dfrac{t - t_{\text{tail}}}{T - 1 - t_{\text{tail}}}
    & \text{if } t \ge t_{\text{tail}} \\[6pt]
  0 & \text{otherwise}
\end{cases}$$

where $t_{\text{tail}} = \lfloor T \,(1 - f_{\text{tail}}) \rfloor$.

### 2.4  Blend Combination, Smoothing, and Deadzone

The raw combined blend:

$$\beta^{\text{raw}}_t = \max\!\bigl(s_t,\; g^{\text{blend}}_t,\; \tau_t\bigr)$$

Gaussian smoothing with standard deviation $\sigma$:

$$\tilde{\beta}_t = \bigl(\beta^{\text{raw}} * \mathcal{G}_\sigma\bigr)_t, \qquad
  \tilde{\beta}_t \leftarrow \text{clip}\!\bigl(\tilde{\beta}_t,\; 0,\; 1\bigr)$$

where $\mathcal{G}_\sigma(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\bigl(-\frac{x^2}{2\sigma^2}\bigr)$
with kernel radius $3\sigma$.

**Deadzone** — suppress residual Gaussian tails:

$$\beta_t =
\begin{cases}
  0 & \text{if } \tilde{\beta}_t < \delta_{\text{dz}} \\
  \tilde{\beta}_t & \text{otherwise}
\end{cases}$$

### 2.5  Parameter Summary (Approach Detection)

| Symbol | Code constant | Default | Description |
|--------|---------------|---------|-------------|
| $W_{\text{speed}}$ | `SPEED_SMOOTH_WINDOW` | 11 | Moving-average window (frames) |
| $\alpha_{\text{speed}}$ | `SPEED_THRESH_FRACTION` | 0.25 | Fraction of max speed → "slow" |
| $v_{\text{abs}}$ | `SPEED_THRESH_ABS` | 0.0015 m/frame | Absolute speed floor |
| $L_{\text{lead}}$ | `GRIPPER_LEAD_FRAMES` | 10 | Lead frames before gripper event |
| $L_{\text{lag}}$ | `GRIPPER_LAG_FRAMES` | 5 | Lag frames after gripper event |
| $\sigma$ | `BLEND_SMOOTH_SIGMA` | 5.0 | Gaussian smoothing sigma (frames) |
| $\delta_{\text{dz}}$ | `BLEND_DEADZONE` | 0.3 | Deadzone threshold |
| $f_{\text{tail}}$ | `TAIL_BLEND_FRACTION` | 0.05 | Last fraction for tail boost |
| $\beta_{\text{tail,max}}$ | `TAIL_BLEND_MAX` | 0.7 | Maximum tail boost value |

---

## 3  Soechting Elbow Model

The Soechting regression (Soechting & Flanders, 1989) maps
shoulder-to-wrist geometry to a physiologically natural elbow position.

### 3.1  Spherical Parameterization

Given shoulder position $\mathbf{S}$ and Soechting wrist $\mathbf{W}_6$,
compute the shoulder-to-wrist vector in the medial frame:

$$\mathbf{d} = \mathbf{W}_6 - \mathbf{S}, \qquad
  \mathbf{d}^{\text{med}} = \text{muj2med}(\mathbf{d})$$

Spherical coordinates:

$$r = \|\mathbf{d}^{\text{med}}\|$$

$$\phi = \arctan2\!\bigl(d^{\text{med}}_y,\; -d^{\text{med}}_z\bigr) \quad\text{(degrees)}$$

$$\chi = \arcsin\!\Bigl(\frac{d^{\text{med}}_x}{r}\Bigr) \quad\text{(degrees)}$$

The reaching distance is normalized to a reference arm length of 60 cm:

$$r_{\text{cm}} = r \cdot \frac{60}{L_{\text{total}}}$$

### 3.2  Regression Equations

$$\theta_{\text{elbow}} = a_0 + a_1 \, r_{\text{cm}} + a_2 \, \phi \quad\text{(elevation, degrees)}$$

$$\psi_{\text{elbow}} = c_0 + c_1 \, \chi + c_2 \, \phi \quad\text{(yaw, degrees)}$$

Default regression coefficients:

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Elevation intercept | $a_0$ | −4.0 |
| Elevation × distance | $a_1$ | 1.10 |
| Elevation × $\phi$ | $a_2$ | 0.90 |
| Yaw intercept | $c_0$ | 13.2 |
| Yaw × $\chi$ | $c_1$ | 0.86 |
| Yaw × $\phi$ | $c_2$ | 0.11 |

### 3.3  Elbow Position Reconstruction

The upper-arm direction in the medial frame:

$$\hat{\mathbf{u}}^{\text{med}} = \begin{pmatrix}
  \sin\theta_e \, \sin\psi_e \\
  \sin\theta_e \, \cos\psi_e \\
  -\cos\theta_e
\end{pmatrix}$$

where $\theta_e = \theta_{\text{elbow}} \cdot \pi/180$ and
$\psi_e = \psi_{\text{elbow}} \cdot \pi/180$.

Transform to MuJoCo frame and compute the target elbow position:

$$\mathbf{E}^{\text{Soech}} = \mathbf{S} + L_1 \cdot \text{med2muj}\!\bigl(\hat{\mathbf{u}}^{\text{med}}\bigr)$$

---

## 4  Null-Space Projection

### 4.1  Problem Formulation

At each frame $t$, given demo configuration $\mathbf{q}^{\text{demo}}_t \in \mathbb{R}^7$,
we seek a humanized configuration $\mathbf{q}^*_t$ satisfying:

$$\text{FK}_{\text{TCP}}\!\bigl(\mathbf{q}^*_t\bigr) = \text{FK}_{\text{TCP}}\!\bigl(\mathbf{q}^{\text{demo}}_t\bigr) = \mathbf{p}^{\text{TCP}}_t$$

The Panda arm has 7 DOF and the TCP position constraint is 3-dimensional,
leaving a **4-dimensional null space** for human-likeness optimization.

In the v2 system, during manipulation phases ($\beta_t > 0$), a 3-DOF
TCP orientation constraint is also imposed (Sec. 4.6), reducing the
effective null-space dimension.

### 4.2  Warm Start

Each frame is warm-started from the previous frame's output plus the
inter-frame demo delta, ensuring temporal continuity:

$$\mathbf{q}^{(0)}_t = \mathbf{q}^*_{t-1} + \bigl(\mathbf{q}^{\text{demo}}_t - \mathbf{q}^{\text{demo}}_{t-1}\bigr)$$

$$\mathbf{q}^{(0)}_t \leftarrow \text{clip}\!\bigl(\mathbf{q}^{(0)}_t,\; \mathbf{q}^{\text{robot}}_{\text{lo}},\; \mathbf{q}^{\text{robot}}_{\text{hi}}\bigr)$$

For $t = 0$, the warm start is $\mathbf{q}^{(0)}_0 = \mathbf{q}^{\text{demo}}_0$.

> **Warm-start convergence**: empirical benchmarking shows that warm-starting
> reduces the required iterations dramatically. On a 50-frame test
> (KITCHEN_SCENE3, approach_blend=0 and 1), quality metrics (TCP error,
> elbow error, link7 error) are identical whether using 500+300, 200+100,
> 100+50, or 50+25 iterations (all below 1 μm TCP error). At
> approach_blend=1.0, 100+50 matches 500+300 perfectly while 50+25 shows
> minor degradation (5 μm vs 0.9 μm). The default is set to **100+50**
> (5× faster than 500+300, ~22 ms/frame).

### 4.3  Human-Likeness Gradient

The objective gradient $\mathbf{g} \in \mathbb{R}^7$ combines five terms:

$$\mathbf{g} = \mathbf{g}_{\text{elbow}} + \mathbf{g}_{\text{link7}} + \mathbf{g}_{\text{ori}} + \mathbf{g}_{\text{limit}} + \mathbf{g}_{\text{posture}}$$

Each term is detailed below.

#### 4.3.1  Soechting Elbow Term

Pulls the robot elbow toward the Soechting-predicted position (Sec. 3):

$$\mathbf{g}_{\text{elbow}} = w^{\text{eff}}_{\text{elbow}} \cdot \mathbf{J}_E^\top \bigl(\mathbf{E}^{\text{Soech}} - \mathbf{E}\bigr)$$

where $\mathbf{J}_E \in \mathbb{R}^{3 \times 7}$ is the translational
Jacobian of the elbow body.

#### 4.3.2  Link7 Soft Constraint

Keeps the distal wrist (link7) near the demo configuration's link7
position, preventing excessive wrist displacement:

$$\mathbf{g}_{\text{link7}} = w^{\text{eff}}_{\text{link7}} \cdot \bigl(\mathbf{m}^{\text{eff}} \odot \mathbf{J}_{W_7}^\top (\mathbf{W}^{\text{demo}}_7 - \mathbf{W}_7)\bigr)$$

where $\mathbf{m}^{\text{eff}} \in \mathbb{R}^7$ is a **per-joint
preference mask** that controls which joints satisfy the link7 constraint
(Sec. 4.5).

#### 4.3.3  Orientation Constraint (v17 only)

Pulls the TCP rotation matrix toward the demo's rotation:

$$\mathbf{g}_{\text{ori}} = w^{\text{eff}}_{\text{ori}} \cdot \mathbf{J}^r_{\text{TCP}}{}^\top \, \mathbf{e}_{\text{ori}}$$

where $\mathbf{J}^r_{\text{TCP}} \in \mathbb{R}^{3 \times 7}$ is the
rotational Jacobian of the TCP body.

The orientation error $\mathbf{e}_{\text{ori}} \in \mathbb{R}^3$ is the
axis-angle representation of the relative rotation:

$$\mathbf{R}_{\text{err}} = \mathbf{R}^{\text{demo}}_{\text{TCP}} \bigl(\mathbf{R}^{\text{cur}}_{\text{TCP}}\bigr)^\top$$

$$\theta = \arccos\!\Bigl(\text{clip}\!\bigl(\tfrac{\text{tr}(\mathbf{R}_{\text{err}}) - 1}{2},\;-1,\;1\bigr)\Bigr)$$

$$\mathbf{e}_{\text{ori}} = \frac{\theta}{\|\mathbf{w}\|}
\begin{pmatrix} R_{32} - R_{23} \\ R_{13} - R_{31} \\ R_{21} - R_{12} \end{pmatrix}
\qquad\text{where } \mathbf{w} = \text{vee}(\mathbf{R}_{\text{err}} - \mathbf{R}_{\text{err}}^\top)$$

If $\theta < 10^{-8}$, the error is zero (near-identity rotation).

In v16, $w^{\text{eff}}_{\text{ori}} = 0$ always (orientation is unconstrained).

#### 4.3.4  Human Joint Limit Barrier

A quadratic-margin barrier pushes joints toward physiological limits:

$$g_{\text{limit},i} =
\begin{cases}
  (q^{\text{eff}}_{\text{lo},i} - q_i) + 3(q^{\text{eff}}_{\text{lo},i} - q_i)^2
    & \text{if } q_i < q^{\text{eff}}_{\text{lo},i} \\[4pt]
  -\bigl[(q_i - q^{\text{eff}}_{\text{hi},i}) + 3(q_i - q^{\text{eff}}_{\text{hi},i})^2\bigr]
    & \text{if } q_i > q^{\text{eff}}_{\text{hi},i} \\[4pt]
  0.5 \cdot (q^{\text{eff}}_{\text{lo},i} + m - q_i)
    & \text{if } q_i < q^{\text{eff}}_{\text{lo},i} + m \\[4pt]
  -0.5 \cdot (q_i - q^{\text{eff}}_{\text{hi},i} + m)
    & \text{if } q_i > q^{\text{eff}}_{\text{hi},i} - m \\[4pt]
  0 & \text{otherwise}
\end{cases}$$

where $m = 5°$ is the soft margin.  The gradient applies only to
joints 1–6; J7 is unconstrained by human limits.

$$\mathbf{g}_{\text{limit}} = w_{\text{limit}} \cdot \nabla_{\text{limit}}$$

#### 4.3.5  Posture Prior

A gentle spring pulling toward the demo configuration:

$$\mathbf{g}_{\text{posture}} = w^{\text{eff}}_{\text{posture}} \cdot \bigl(\mathbf{q}^{\text{demo}} - \mathbf{q}^{(k)}\bigr)$$

#### 4.3.6  Temporal Continuity (optional)

When enabled ($w_{\text{temporal}} > 0$), penalizes deviation from the
previous frame's output with J5-weighted scaling:

$$\mathbf{g}_{\text{temporal}} = w_{\text{temporal}} \cdot \mathbf{m}_{\text{temp}} \odot \bigl(\mathbf{q}^*_{t-1} - \mathbf{q}^{(k)}\bigr)$$

where $\mathbf{m}_{\text{temp}} = (1, 1, 1, 1, \alpha_{5,\text{temp}}, 1, 1)$
with $\alpha_{5,\text{temp}} = 3.0$. Default weight $w_{\text{temporal}} = 0$.

### 4.4  Null-Space Projection and Update

At each iteration $k$:

**TCP Jacobian** (translational, $3 \times 7$):

$$\mathbf{J}_{\text{TCP}} = \frac{\partial \mathbf{p}^{\text{TCP}}}{\partial \mathbf{q}}\bigg|_{\mathbf{q}^{(k)}}$$

**Damped pseudo-inverse** (DLS):

$$\mathbf{J}^+ = \mathbf{J}_{\text{TCP}}^\top \bigl(\mathbf{J}_{\text{TCP}} \mathbf{J}_{\text{TCP}}^\top + \lambda \mathbf{I}_3\bigr)^{-1}$$

**Null-space projector**:

$$\mathbf{N} = \mathbf{I}_7 - \mathbf{J}^+ \mathbf{J}_{\text{TCP}}$$

**TCP position error**:

$$\mathbf{e}_{\text{TCP}} = \mathbf{p}^{\text{TCP}}_{\text{target}} - \mathbf{p}^{\text{TCP}}\!\bigl(\mathbf{q}^{(k)}\bigr)$$

**Update rule**:

$$\Delta\mathbf{q} = \mathbf{J}^+ \mathbf{e}_{\text{TCP}} + \mathbf{N}\,\mathbf{g}$$

$$\Delta\mathbf{q} \leftarrow \text{clip}(\Delta\mathbf{q},\; -\eta,\; +\eta)$$

$$\mathbf{q}^{(k+1)} = \text{clip}\!\bigl(\mathbf{q}^{(k)} + \Delta\mathbf{q},\;
  \mathbf{q}^{\text{robot}}_{\text{lo}},\; \mathbf{q}^{\text{robot}}_{\text{hi}}\bigr)$$

This is repeated for $N_{\text{iter}}$ iterations (Phase 1).

### 4.5  Per-Joint Preference Mask (Link7)

The link7 gradient is modulated by a per-joint mask that directs
the constraint satisfaction toward specific joints:

**v16 (constant)**:

$$\mathbf{m} = \bigl(\underbrace{\alpha_{14}, \alpha_{14}, \alpha_{14}, \alpha_{14}}_{\text{J1–J4}},\;
  \underbrace{\alpha_5}_{\text{J5}},\;
  \underbrace{1.0, 1.0}_{\text{J6–J7}}\bigr)$$

With $\alpha_{14} = 0.3$ and $\alpha_5 = 2.5$, J5 responds 8.3×
more strongly than J1–J4 to link7 errors, causing the optimizer
to satisfy link7 primarily through forearm pronation/supination.

**v17 (approach-adaptive)** — during manipulation, J1–J4 are
partially restored to allow global arm reconfiguration:

$$m^{\text{eff}}_i =
\begin{cases}
  \alpha_{14} + \kappa_{14} (1 - \alpha_{14})\, \beta_t & i \in \{1,2,3,4\} \\
  \alpha_5 & i = 5 \\
  1.0 & i \in \{6,7\}
\end{cases}$$

At $\beta_t = 0$: identical to v16.
At $\beta_t = 1$: $m_{1{-}4} = 0.3 + 0.3 \times 0.7 = 0.51$.

### 4.6  Approach-Adaptive Weights (v17 only)

Given the approach blend $\beta_t$ from Section 2:

**Elbow weight** — reduced during manipulation to deprioritize
Soechting when orientation matters:

$$w^{\text{eff}}_{\text{elbow}} = w_{\text{elbow}} \cdot \bigl(1 - (1 - \gamma_{\text{damp}}) \cdot \beta_t\bigr)$$

At $\beta_t = 0$: $w^{\text{eff}}_{\text{elbow}} = w_{\text{elbow}} = 8.0$.
At $\beta_t = 1$: $w^{\text{eff}}_{\text{elbow}} = 8.0 \times 0.8 = 6.4$.

**Link7 weight** — increased to lock the distal wrist during grasping:

$$w^{\text{eff}}_{\text{link7}} = w_{\text{link7}} \cdot (1 + \kappa_{\text{link7}} \cdot \beta_t)$$

At $\beta_t = 1$: $w^{\text{eff}}_{\text{link7}} = 6.0 \times 2.5 = 15.0$.

**Orientation weight** — zero in free motion, ramps during manipulation:

$$w^{\text{eff}}_{\text{ori}} = w_{\text{ori}} + \kappa_{\text{ori}} \cdot \beta_t$$

At $\beta_t = 0$: $w^{\text{eff}}_{\text{ori}} = 0$ (unconstrained, like v16).
At $\beta_t = 1$: $w^{\text{eff}}_{\text{ori}} = 0 + 8.0 = 8.0$.

**Posture weight** — stronger during manipulation to stay near demo:

$$w^{\text{eff}}_{\text{posture}} = w_{\text{posture}} \cdot (1 + \kappa_{\text{posture}} \cdot \beta_t)$$

At $\beta_t = 1$: $w^{\text{eff}}_{\text{posture}} = 0.05 \times 3.0 = 0.15$.

**v16 comparison** — all weights are constant (no $\beta_t$ dependency):

$$w^{\text{v16}}_{\text{elbow}} = 8.0, \quad
  w^{\text{v16}}_{\text{link7}} = 6.0, \quad
  w^{\text{v16}}_{\text{ori}} = 0, \quad
  w^{\text{v16}}_{\text{posture}} = 0.05$$

### 4.7  Phase 2 — Fine TCP Correction

After Phase 1, residual TCP position error is removed using
pure damped least-squares IK with a tighter step clip:

$$\Delta\mathbf{q} = \mathbf{J}^\top_{\text{TCP}} \bigl(\mathbf{J}_{\text{TCP}} \mathbf{J}^\top_{\text{TCP}} + \lambda \mathbf{I}_3\bigr)^{-1} \mathbf{e}_{\text{TCP}}$$

$$\Delta\mathbf{q} \leftarrow \text{clip}(\Delta\mathbf{q},\; -0.005,\; +0.005)$$

Early termination when $\|\mathbf{e}_{\text{TCP}}\| < 10^{-6}\;\text{m}$.

This runs for up to $N_{\text{fine}}$ iterations.

### 4.8  Parameter Summary (Projector)

| Symbol | Code parameter | Default | Description |
|--------|----------------|---------|-------------|
| $N_{\text{iter}}$ | `max_iters` | **100** | Phase 1 null-space iterations |
| $N_{\text{fine}}$ | `fine_iters` | **50** | Phase 2 TCP correction iterations |
| $\lambda$ | `damping` | $10^{-6}$ | DLS damping factor |
| $\eta$ | `step_clip` | 0.05 rad | Max step per Phase 1 iteration |
| $w_{\text{elbow}}$ | `w_elbow` | 8.0 | Soechting elbow weight |
| $w_{\text{link7}}$ | `w_link7` | 6.0 | Link7 soft-constraint weight |
| $w_{\text{limit}}$ | `w_limit` | 20.0 | Joint limit barrier weight |
| $w_{\text{posture}}$ | `w_posture` | 0.05 | Stay-near-demo weight |
| $w_{\text{ori}}$ | `w_ori` | 0.0 | Baseline orientation weight |
| $\kappa_{\text{ori}}$ | `approach_ori_boost` | 8.0 | Orientation ramp at $\beta=1$ |
| $\gamma_{\text{damp}}$ | `approach_elbow_damp` | 0.8 | Elbow fraction at $\beta=1$ |
| $\kappa_{\text{link7}}$ | `approach_link7_boost` | 1.5 | Link7 multiplier increase |
| $\kappa_{14}$ | `approach_j14_restore` | 0.3 | J1–J4 damp restoration factor |
| $\kappa_{\text{posture}}$ | `approach_posture_boost` | 2.0 | Posture multiplier increase |
| $\alpha_5$ | `link7_j5_boost` | 2.5 | J5 amplification in link7 mask |
| $\alpha_{14}$ | `link7_j14_damp` | 0.3 | J1–J4 dampening in link7 mask |
| $w_{\text{temporal}}$ | `w_temporal` | 0.0 | Temporal continuity (off by default) |

---

## 5  Post-Processing

After per-frame projection, three trajectory-level passes restore
smoothness and TCP fidelity.

### 5.1  Bidirectional Exponential Moving Average (EMA)

To smooth temporal discontinuities from per-frame optimization:

**Forward pass**:

$$\mathbf{q}^{\text{fwd}}_t = \alpha_s \, \mathbf{q}_t + (1 - \alpha_s) \, \mathbf{q}^{\text{fwd}}_{t-1}, \qquad t = 0, \ldots, T{-}1$$

**Backward pass**:

$$\mathbf{q}^{\text{bwd}}_t = \alpha_s \, \mathbf{q}^{\text{fwd}}_t + (1 - \alpha_s) \, \mathbf{q}^{\text{bwd}}_{t+1}, \qquad t = T{-}1, \ldots, 0$$

**Averaging**:

$$\bar{\mathbf{q}}_t = \tfrac{1}{2}\bigl(\mathbf{q}^{\text{fwd}}_t + \mathbf{q}^{\text{bwd}}_t\bigr)$$

The first $S = 5$ settle frames are preserved unsmoothed.

The process repeats for up to $N_{\text{pass}}$ passes until convergence:

$$\max_{t > S,\, j} \bigl|q_{t+1,j} - q_{t,j}\bigr| < \Delta_{\text{thresh}}$$

### 5.2  Orientation-Aware IK Correction (v2 only)

After each EMA pass, TCP fidelity is restored.
In v1, this uses 3-DOF position-only IK.
In v2, the **orientation weight is scaled by the approach blend**:

$$w^{\text{ori}}_t = w_{\text{ori,post}} \cdot \beta_t$$

The 6-DOF error vector:

$$\mathbf{e}_t = \begin{pmatrix}
  \mathbf{p}^{\text{target}}_t - \mathbf{p}_t \\
  w^{\text{ori}}_t \cdot \mathbf{e}_{\text{ori},t}
\end{pmatrix} \in \mathbb{R}^6$$

The weighted Jacobian:

$$\mathbf{J}_6 = \begin{pmatrix}
  \mathbf{J}_p \\
  w^{\text{ori}}_t \cdot \mathbf{J}_r
\end{pmatrix}$$

DLS update:

$$\Delta\mathbf{q} = \mathbf{J}_6^\top \bigl(\mathbf{J}_6 \mathbf{J}_6^\top + \lambda_{\text{pp}} \mathbf{I}_6\bigr)^{-1} \mathbf{e}_t$$

$$\Delta\mathbf{q} \leftarrow \text{clip}(\Delta\mathbf{q},\; -0.005,\; +0.005)$$

This means:
- **Free-motion frames** ($\beta_t = 0$): position-only IK (3 effective DOF),
  allowing maximum freedom for human-likeness.
- **Manipulation frames** ($\beta_t = 1$): full 6-DOF IK,
  preserving the TCP orientation needed for grasps.

In v1 (no approach detection), only 3-DOF position IK is used everywhere.

### 5.3  Anti-Jerk Smoothing

Per-joint jerk magnitude:

$$j_{t,i} = |q_{t+1,i} - 2\,q_{t,i} + q_{t-1,i}|$$

Mean jerk norm:

$$\bar{j} = \frac{1}{T-3} \sum_t \|\mathbf{j}_t\|$$

If $\bar{j} > J_{\text{thresh}}$, identify high-jerk joints:

$$\mathcal{J}_{\text{high}} = \bigl\{i : \bar{j}_i > 1.5 \cdot \text{mean}_i(\bar{j}_i)\bigr\}$$

For each joint $i \in \mathcal{J}_{\text{high}}$, apply centered moving average
(window $2 W_{\text{MA}} + 1$):

$$q^{\text{smooth}}_{t,i} = \frac{1}{|[t-W_{\text{MA}},\;t+W_{\text{MA}}] \cap [S, T{-}1]|}
  \sum_{k \in [\ldots]} q_{t+k,i}$$

Afterwards, TCP is restored using **partial-Jacobian IK** where
columns corresponding to smoothed (frozen) joints are zeroed:

$$\tilde{\mathbf{J}}_{:,i} = 0 \quad\forall\;i \in \mathcal{J}_{\text{high}}$$

In v2, the anti-jerk IK also uses approach-scaled orientation:

$$w^{\text{ori,aj}}_t = w_{\text{ori,aj}} \cdot \beta_t$$

**Amplification guard** — if an anti-jerk pass increases the mean jerk
by more than a factor of 1.2, the pass is reverted:

$$\text{if } \bar{j}_{\text{after}} > 1.2 \cdot \bar{j}_{\text{before}}: \quad \text{revert to backup}$$

Up to $N_{\text{jerk}}$ anti-jerk passes are applied.

### 5.4  Key Differences: v1 vs v2 Post-Processing

| Aspect | v1 | v2 |
|--------|----|----|
| EMA smoothing | Same ($\alpha_s = 0.3$) | Same ($\alpha_s = 0.3$) |
| Max smooth passes | 10 | 5 |
| TCP fix IK | 3-DOF position, 200 iters/frame | 6-DOF pos+ori, 80 iters/frame |
| Orientation weight | N/A (position only) | $w_{\text{ori,post}} \cdot \beta_t$ |
| Anti-jerk IK | 3-DOF position, frozen-joint | 6-DOF pos+ori, frozen-joint |
| Anti-jerk guard | None | 1.2× amplification revert |

### 5.5  Parameter Summary (Post-Processing)

| Symbol | Code parameter | Default | Description |
|--------|----------------|---------|-------------|
| $\alpha_s$ | `SMOOTH_ALPHA` | 0.3 | EMA smoothing factor |
| $N_{\text{pass}}$ | `MAX_SMOOTH_PASSES` | 5 (v2) / 10 (v1) | Max EMA iterations |
| $\Delta_{\text{thresh}}$ | `DELTA_THRESH_DEG` | 5.0° | EMA convergence threshold |
| $S$ | `SETTLE_FRAMES` | 5 | Initial frames preserved unsmoothed |
| $N_{\text{IK,pp}}$ | `TCP_FIX_ITERS` | 80 (v2) / 200 (v1) | IK iterations per frame per pass |
| $\lambda_{\text{pp}}$ | IK damping | $10^{-5}$ (v2) / $10^{-6}$ (v1) | Post-process DLS damping |
| $w_{\text{ori,post}}$ | `--ori_weight` | 1.0 | EMA-pass orientation weight |
| $w_{\text{ori,aj}}$ | `--ori_weight_antijerk` | 0.5 | Anti-jerk orientation weight |
| $J_{\text{thresh}}$ | `JERK_THRESH` | 0.01 | Anti-jerk activation threshold |
| $N_{\text{jerk}}$ | `JERK_PASSES` | 3 | Max anti-jerk passes |
| $W_{\text{MA}}$ | `MA_WINDOW` | 5 | Anti-jerk MA half-window |
| Guard factor | — | 1.2 | Amplification revert threshold |

---

## 6  Evaluation Metrics

Five human-likeness metrics, each logistically normalized:

$$m_i = \frac{1}{1 + \exp\!\bigl(\tfrac{5}{x_{0,i}}\,(r_i - x_{0,i})\bigr)}$$

where $r_i$ is the raw metric value and $x_{0,i}$ is the inflection
point (metric value where the logistic evaluates to 0.5).

| Metric | Symbol | $x_{0,i}$ | Weight $w_i$ | Description |
|--------|--------|-----------|---------------|-------------|
| Human Joint Limits | HJL | 0.48 | 0.16 | Fraction of trajectory within human limits |
| Minimum Jerk Error | MJE | 0.0002 | 0.48 | Deviation from minimum-jerk trajectory |
| Soechting Quaternion | SOAq | 0.34 | 0.12 | Elbow rotation alignment (orientation) |
| Soechting Cartesian | SOAx | 0.20 | 0.12 | Elbow position error (mm) |
| Elbow Elevation Angle | EEA | 0.30 | 0.12 | Elbow elevation angle accuracy |

### 6.1  Unified Score

$$H = \sum_{i=1}^{5} w_i \cdot m_i$$

### 6.2  noMJE Score (for analysis)

Since MJE dominates ($w_{\text{MJE}} = 0.48$), a secondary score
excludes it for structural analysis:

$$H_{\text{noMJE}} = \frac{\sum_{i \ne \text{MJE}} w_i \cdot m_i}{\sum_{i \ne \text{MJE}} w_i}$$

---

## 7  Iteration Count Optimization

### 7.1  Empirical Convergence Analysis

Warm-starting (Sec. 4.2) enables rapid convergence. Benchmarked on
KITCHEN_SCENE3 demo_0 (50 frames), all quality metrics are
indistinguishable across iteration counts:

**Free motion ($\beta_t = 0$):**

| Phase 1 + 2 iters | TCP max (μm) | Elbow (mm) | Link7 (mm) | Time/frame |
|--------------------|-------------|------------|------------|-----------|
| 500 + 300 | 0.8 | 100.67 | 129.09 | 103 ms |
| 200 + 100 | 0.6 | 101.33 | 128.93 | 42 ms |
| **100 + 50** | **0.7** | **99.68** | **129.81** | **22 ms** |
| 50 + 25 | 0.9 | 101.20 | 129.05 | 12 ms |

**Full approach ($\beta_t = 1$):**

| Phase 1 + 2 iters | TCP max (μm) | Ori mean (°) | Elbow (mm) | Time/frame |
|--------------------|-------------|-------------|------------|-----------|
| 500 + 300 | 0.9 | 10.45 | 205.76 | 82 ms |
| 200 + 100 | 1.0 | 10.57 | 206.36 | 34 ms |
| **100 + 50** | **0.9** | **10.47** | **206.25** | **17 ms** |
| 50 + 25 | 5.1 | 10.48 | 207.01 | 9 ms |

### 7.2  Chosen Default

**100 + 50** is the default (formerly 500 + 300).  This provides
identical quality at **4.8× speedup** (22 ms vs 103 ms per frame).
At 50 + 25, minor TCP degradation appears under full approach
constraint (5.1 μm), making 100 + 50 the safer choice.

---

## 8  Pipeline Orchestration

The pipeline orchestrator (`A_projector_check_task.py`) runs per-task:

```
For each demo_idx in [0..4]:
  1. Precheck: replay original demo → verify task success
     • 3 retries per demo; save video on failure
  2. Preprocess: run A_preprocess_human_demo_2.py → humanized .npz
  3. Replay: A_libero_joint_replay.py → verify humanized demo succeeds
  4. Evaluate: A_human_likeness_evaluate.py → compute 5 metrics
```

### 8.1  Success Verification

Original demo replay with 3 retries compensates for MuJoCo simulation
stochasticity.  If all retries fail, the task is flagged as having
a broken original demo (not a humanization failure).

### 8.2  Heartbeat Monitoring

Long-running phases print heartbeat messages every 60 seconds to
prevent the calling process from assuming a hang.

---

## 9  File Structure

| File | Version | Role |
|------|---------|------|
| `A_preprocess_human_demo.py` | v1 | Preprocessor: no approach, 3-DOF IK |
| `A_preprocess_human_demo_2.py` | v2 | Preprocessor: approach detection, 6-DOF IK |
| `A_elbow_projector_16.py` | v16 | Projector: constant weights, position only |
| `A_elbow_projector_17.py` | v17 | Projector: approach-adaptive + orientation |
| `A_projector_check_task.py` | — | Pipeline orchestrator (preprocess → replay → eval) |
| `A_human_likeness_evaluate.py` | — | 5-metric evaluation + unified score |
| `A_libero_joint_replay.py` | — | MuJoCo replay with success checking |
| `A_human_likeness_evaluate_g.py` | — | Grouped multi-demo evaluation |

---

## 10  System Flow Diagram

```
                          ┌─────────────────────────┐
                          │    Original HDF5 Demo    │
                          │  q_demo[T,7] + gripper   │
                          └────────────┬────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   Phase 0: Approach      │
                          │   Detection (v2 only)    │
                          │                          │
                          │  speed → s_t             │
                          │  gripper → g_t           │
                          │  tail → τ_t              │
                          │  β_t = max(s,g,τ)        │
                          │  β_t = G_σ * β → deadzone│
                          └────────────┬────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   Phase 1: Per-Frame     │
                          │   Null-Space Projection  │
                          │                          │
                          │  Warm start from q*_{t-1}│
                          │  100 iters: N·g + TCP    │
                          │  50 iters: fine TCP fix  │
                          │  → q_human_raw[T,7]      │
                          └────────────┬────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   Phase 2: Smoothing     │
                          │                          │
                          │  Bidir EMA (≤5 passes)   │
                          │  + 6-DOF IK per frame    │
                          │  (ori weight ∝ β_t)      │
                          └────────────┬────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │   Phase 3: Anti-Jerk     │
                          │                          │
                          │  Detect high-jerk joints │
                          │  MA smooth + frozen-IK   │
                          │  Amplification guard 1.2×│
                          │  ≤3 passes               │
                          └────────────┬────────────┘
                                       │
                          ┌────────────▼────────────┐
                          │      Output .npz         │
                          │  q_human[T,7] + gripper  │
                          │  + approach_blend[T]     │
                          └─────────────────────────┘
```
