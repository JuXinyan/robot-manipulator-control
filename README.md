# Robot Manipulator Control

A C++20 FR3 research stack for constrained Cartesian control and whole-arm obstacle avoidance in MuJoCo.

**PoE kinematics → Cartesian control → constrained QP → HOCBF safety → experiments**

| Stage | Implementation |
|---|---|
| PoE | SE(3) exponentials, adjoints, spatial/geometric Jacobians, analytical $\dot J$ |
| Cartesian control | 6D impedance tracking and damped nullspace joint centering |
| QP | Acceleration-level inverse dynamics with joint and torque limits |
| HOCBF | Relative-degree-2 clearance constraints over conservative whole-arm geometry |
| Experiments | Interactive/headless ablations, structured logs, plots, and offscreen video replay |

> [!NOTE]
> This branch targets MuJoCo simulation. It does not contain an FR3 hardware driver, and the HOCBF implementation is not an unconditional collision-free guarantee.

## HOCBF obstacle-avoidance showcase

The showcase tracks the same rotated elliptical arc with two static obstacles: one crosses the distal forearm/wrist sweep and one sits near the proximal upper-arm/elbow swept volume. Every link is represented by a conservative union of collision spheres; constraints are not limited to the end effector.

The checked-in result uses `dual_sphere_showcase_scene.xml`. The separate
`dual_sphere_scene.xml` and `dual_sphere_scene_ideal.xml` files remain free for
interactive obstacle-position tuning without changing the reproducible media.

![Baseline QP and QP plus HOCBF comparison](docs/media/hocbf/baseline_vs_hocbf.gif)

[Baseline QP video](docs/media/hocbf/baseline_qp.mp4) · [QP + HOCBF video](docs/media/hocbf/hocbf_qp.mp4) · [side-by-side video](docs/media/hocbf/baseline_vs_hocbf.mp4)

The checked-in showcase run uses a 20 mm safety distance and produces:

| Controller | Position RMSE | Minimum clearance | Fallbacks |
|---|---:|---:|---:|
| Baseline inverse-dynamics QP | 37.7 mm | **−4.8 mm** | 0 |
| Inverse-dynamics QP + HOCBF | 44.6 mm | **29.5 mm** | 0 |

The baseline intersects the distal obstacle approximation. With HOCBF constraints enabled, the optimizer changes the redundant joint configuration while retaining the Cartesian task and keeps the measured clearance above the configured margin. These numbers describe this deterministic simulation scenario, not a formal safety certificate.

![Cartesian tracking comparison](docs/media/hocbf/hocbf_ablation_task_performance.png)

![Clearance and HOCBF diagnostics](docs/media/hocbf/hocbf_ablation_safety.png)

### Ellipse-arc + central pillar

The original capsule-pillar experiment remains available as a separate
scenario. The FR3 traverses the configured ellipse arc to one endpoint and
then reverses along the same arc. This preserves the original 120°/s
trajectory and central capsule placement while keeping the dual-sphere
whole-arm showcase independent.

![Ellipse-arc pillar avoidance](docs/media/hocbf/ellipse_pillar/baseline_vs_hocbf.gif)

[Baseline pillar video](docs/media/hocbf/ellipse_pillar/baseline_qp.mp4) · [HOCBF pillar video](docs/media/hocbf/ellipse_pillar/hocbf_qp.mp4) · [side-by-side pillar video](docs/media/hocbf/ellipse_pillar/baseline_vs_hocbf.mp4)

The pillar recording uses a fixed camera looking along the horizontal
$y=x$ direction with a modest top-down elevation.

## Quick start

Requirements: MuJoCo **3.11.0**, Eigen3, GLFW, OSQP, OsqpEigen, CMake 3.16+, and a C++20 compiler. CMake searches `$HOME/libraries/osqp/install` and `$HOME/libraries/osqp-eigen/install`; pass alternate prefixes through `CMAKE_PREFIX_PATH` when needed.

```bash
cmake -S higher_dof_control -B higher_dof_control/build \
  -DCMAKE_PREFIX_PATH="$HOME/.mujoco/mujoco-3.11.0"
cmake --build higher_dof_control/build -j

# Interactive ellipse-arc and central-pillar experiment.
./higher_dof_control/build/fr3_hocbf_demo
```

Interactive applications require a working OpenGL display:

```bash
./higher_dof_control/build/fr3_control
./higher_dof_control/build/fr3_qp_demo
./higher_dof_control/build/fr3_hocbf_demo
```

Logs are written below `higher_dof_control/logs/` and are intentionally ignored by git.

To render the checked-in showcase logs as figures and videos:

```bash
python3 higher_dof_control/scripts/plot_hocbf_ablation.py \
  --baseline-csv higher_dof_control/logs/showcase/baseline_inverse_dynamics_qp.csv \
  --hocbf-csv higher_dof_control/logs/showcase/inverse_dynamics_qp_hocbf.csv \
  --output-dir docs/media/hocbf --analysis-start 0 --no-show

MUJOCO_GL=egl python3 higher_dof_control/scripts/render_hocbf_showcase.py

MUJOCO_GL=egl python3 higher_dof_control/scripts/render_hocbf_showcase.py \
  --log-dir higher_dof_control/logs/ellipse_showcase \
  --model higher_dof_control/models/franka_fr3/obstacle_scene.xml \
  --output-dir docs/media/hocbf/ellipse_pillar \
  --camera-azimuth 45 --camera-elevation -28 --camera-distance 1.65
```

The plotting scripts require NumPy, pandas, Matplotlib, and the MuJoCo Python package. Video generation additionally requires an EGL-capable MuJoCo installation and `ffmpeg` on `PATH`.

## Architecture

The control mathematics remain independent of MuJoCo:

```text
app/                         executable configuration and mode selection
  └─ experiments/            trajectories, controllers, lifecycle, logs
       ├─ simulation/         viewer and mj_step1/mj_step2 loops
       ├─ fr3/                MuJoCo state, dynamics, and model adapter
       └─ robot_control_core  tasks, QP, HOCBF, geometry, diagnostics
                              (Eigen + OsqpEigen; no MuJoCo dependency)
```

CMake exposes five libraries: `robot_control_core`, `mujoco_adapter_fr3`, `mujoco_viewer`, `simulation_runner`, and `experiment_support`. Scenario parameters belong in applications and experiments; reusable controller and geometry logic belongs in the core.

## Mathematical model

### Product-of-Exponentials kinematics

At the zero configuration, the adapter constructs the revolute screw axes

$$
S_i=\begin{bmatrix}\omega_i & -\omega_i\times r_i\end{bmatrix}^{\!T},
$$

and evaluates the end-effector pose as

$$
T(q)=e^{[S_1]q_1}e^{[S_2]q_2}\cdots e^{[S_7]q_7}M.
$$

The repository implements SO(3)/SE(3) exponentials, adjoint propagation, the spatial and end-effector point Jacobians, and $\dot J(q,\dot q)$. Cartesian vectors use

$$
J=\begin{bmatrix}J_\omega\\J_v\end{bmatrix}
\quad\text{(angular rows first, linear rows second).}
$$

MuJoCo supplies state and dynamics quantities; the operational Jacobian used by the controller is independently implemented rather than obtained from MuJoCo's Jacobian API.

### Cartesian control and redundancy

The 6D task combines translational error with the rotation-matrix error

$$
e_R=\operatorname{vee}\!\left(\frac{R_dR^T-RR_d^T}{2}\right).
$$

The impedance controller maps this task through $J^T$ and adds MuJoCo bias compensation. Redundant motion uses a normalized joint-centering objective projected with a damped least-squares pseudoinverse. Damping improves conditioning near singular configurations, although the resulting projector is not an exact orthogonal nullspace projector.

### Constrained inverse-dynamics QP

The optimization variable is $z=\ddot q\in\mathbb{R}^7$. From

$$
\ddot x=J\ddot q+\dot J\dot q,
\qquad
b=\ddot x_d+K_pe+K_d\dot e-\dot J\dot q,
$$

the controller solves

$$
\min_{\ddot q}\;
\frac12\lVert J\ddot q-b\rVert_W^2
+\frac{\lambda_q}{2}\lVert\ddot q-\ddot q_{\mathrm{pref}}\rVert^2.
$$

Hard constraints combine acceleration limits, one-step position/velocity feasibility, braking viability near joint limits, torque limits through $\tau=M\ddot q+h+\hat\tau_{\mathrm{res}}$, and optional HOCBF inequalities.

The nominal and safety-fallback objectives use separate warm-started OSQP instances so a failed nominal solve cannot pollute the fallback solver state. A solution is accepted only after a $10^{-5}$ post-solve constraint check. The fallback retains all hard constraints and replaces tracking with a braking objective; failure of both QPs returns a controlled zero command.

### Whole-arm geometry and HOCBF

Each link capsule is covered by spheres with at most 80 mm centerline spacing. For spacing $\Delta s$, each sphere is conservatively inflated to

$$
r_s=\sqrt{r_{\mathrm{capsule}}^2+(\Delta s/2)^2}.
$$

The adapter enumerates every MuJoCo geometry named `static_obstacle*`. Each active link-sphere/obstacle pair can contribute one constraint. The geometry layer supports sphere, capsule, oriented-box, and plane obstacles, with signed clearance, closest points, gradients, and local second-order derivatives.

For $h(q)$ equal to clearance minus the safety distance,

$$
\dot h=\nabla_qh\,\dot q,
\qquad
\ddot h=\nabla_qh\,\ddot q+d_h(q,\dot q).
$$

With $\psi_1=\dot h+k_1h$, the relative-degree-2 condition

$$
\phi_2=\nabla_qh\,\ddot q+d_h+(k_1+k_2)\dot h+k_1k_2h\ge0
$$

enters the QP as

$$
-\nabla_qh\,\ddot q\le d_h+(k_1+k_2)\dot h+k_1k_2h.
$$

Broad-phase and activation thresholds limit the active set. Residual-torque compensation is filtered and, when enabled, remains independent of geometric clearance; it is applied once to the nominal inverse-dynamics torque while the QP accounts for it in the torque bounds.

## Executables

Paths below are relative to `higher_dof_control/build/`.

| Executable | Purpose | Modes |
|---|---|---|
| `fr3_control` | 6D Cartesian impedance tracking | interactive |
| `fr3_redundancy_demo` | DLS nullspace joint centering | interactive |
| `fr3_qp_demo` | impedance versus constrained inverse-dynamics QP | default/`--analysis`, `--analysis-headless`, `--ci` |
| `fr3_hocbf_demo` | baseline, residual, and HOCBF ablations | default/`--analysis`, `--dual-sphere`, `--analysis-headless`, `--ci` |
| `fr3_cartesian_pd_tuning` | headless gain/scenario evaluation | `--help` for options |

No flag is equivalent to interactive `--analysis` and loads the ellipse-arc
central-pillar scene. `--dual-sphere` runs the tunable dual-sphere scene with
the viewer. The explicit `--analysis-headless` mode records detailed data
without a viewer, while `--ci` writes compact summary logs.

## Logs and validation

Analysis logs include Cartesian errors, joint states, commanded/measured accelerations and torques, solver success and fallback activation, nominal/fallback timings, minimum clearance, active link/sphere counts, per-link $h$, $\psi_1$, $\phi_2$, maximum HOCBF inequality violation, and residual-compensation state.

Standalone validation programs cover trajectory derivatives, FR3 kinematics against MuJoCo, HOCBF sign conventions, conservative sphere coverage, clearance derivatives, QP fallback behavior, and offline analysis contracts. They live under `higher_dof_control/tests/`, but are currently not registered with CMake or CTest; some are exploratory diagnostics rather than assertion-based unit tests.

## Scope

- The backend is MuJoCo simulation; there is no real-time hardware transport or certified FR3 safety interface.
- Discrete-time HOCBF behavior depends on control period, model accuracy, geometry, activation thresholds, and QP feasibility.
- Collision spheres conservatively approximate the links; they are not exact mesh collision detection.
- Residual compensation is a lumped model correction, not contact estimation or a hardware safety mechanism.
- Safety has priority over tracking: lower Cartesian RMSE does not outweigh violating the configured HOCBF safe set ($h < 0$).

## Attribution and license

The FR3 assets are modified derivatives of the Franka Research 3 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3). Upstream Apache-2.0/BSD notices remain with the model, and modified XML files identify the local changes. The viewer retains the upstream MuJoCo sample notice.

Project-authored code is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the model's [license file](higher_dof_control/models/franka_fr3/LICENSE) for third-party terms.
