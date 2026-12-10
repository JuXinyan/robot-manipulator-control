# robot-manipulator-control

A C++/MuJoCo learning project to build a reusable robot manipulator control stack, starting from a minimal 2-DOF validation sandbox and extending to a 7-DOF Franka Research 3 (FR3).

The main focus of the FR3 project is task-space control, redundancy resolution, constrained inverse dynamics, and collision avoidance using high-order control barrier functions (HOCBFs).

## 1. FR3 Manipulator Control

The robot model is based on the Franka Research 3 model from MuJoCo Menagerie. See [FR3 Kinematic Configuration](https://frankarobotics.github.io/docs/robot_specifications.html#kinematic-configuration).

### 1.1 Control Methods

The following control methods are implemented:

- Cartesian task-space PD control
- Redundancy resolution and null-space stabilization
- Inverse dynamics QP
- Collision avoidance using HOCBF constraints
- Residual torque compensation for controller–plant model mismatch

### 1.2 Inverse Dynamics QP

The inverse dynamics QP computes joint accelerations and torques for Cartesian trajectory tracking under the robot dynamics and control constraints.

The nominal rigid-body dynamics are written as

```math
M(q)\ddot{q}+b(q,\dot{q})=\tau
```

The QP formulation allows additional constraints, such as HOCBF constraints, to be included in the control problem.

### 1.3 Collision Avoidance using HOCBFs

Robot links are approximated by a set of collision spheres. The distance between each collision sphere and the obstacle is calculated from their geometry.

Two barrier functions are implemented:

- Normalized squared-distance:

```math
h(q)=\frac{\rho(q)^2-m^2}{2m}
```

- Clearance:

```math
h(q)=\rho(q)-m
```

where $\rho$ is the distance from the collision sphere center to the obstacle center or centerline, and $m$ includes the corresponding radii and the required safety distance.

Both barrier functions define the same geometric safety set, $h(q)\geq0$. The clearance form directly represents the remaining safety distance, while the squared-distance form avoids taking the square root when calculating the derivatives from the squared distance.

The HOCBF constraints are constructed as

```math
\psi_1=\dot{h}+k_1h
```

```math
\phi_2=\dot{\psi}_1+k_2\psi_1
=\ddot{h}+(k_1+k_2)\dot{h}+k_1k_2h
```

Since $\ddot{h}$ depends on the joint acceleration, the condition $\phi_2\geq0$ can be included as an inequality constraint in the inverse dynamics QP.

The squared-distance form is used by default. The barrier form can be changed through `hocbf_barrier_form` in `HocbfExperimentConfig`.

### 1.4 Model Mismatch and Residual Torque Compensation

During the HOCBF experiments, a difference was observed between the joint accelerations calculated by the QP and those realized in MuJoCo.

The acceleration realization error is defined as

```math
e_{\ddot{q}}=\ddot{q}_{\mathrm{actual}}-\ddot{q}_{\mathrm{cmd}}
```

Even when the commanded acceleration satisfies the HOCBF constraints, the actual acceleration may violate them due to controller–plant model mismatch.

The residual torque is calculated from the difference between the applied torque and the nominal inverse dynamics evaluated at the actual joint acceleration:

```math
r=\tau_{\mathrm{applied}}-
\left(M(q)\ddot{q}_{\mathrm{actual}}+b(q,\dot{q})\right)
```

An exponential moving average (EMA) is used to update the residual estimate:

```math
\hat{r}_k=(1-\alpha)\hat{r}_{k-1}+\alpha r_k
```

The residual estimate is included in the subsequent control step to reduce the acceleration realization error. The current experiments use $\alpha=0.1$.

## 2. HOCBF Experiments

### 2.1 Experimental Setup

The FR3 tracks an elliptical arc trajectory in the presence of a static capsule-shaped obstacle.

Three control configurations are compared:

| Configuration | HOCBF | Residual compensation |
|---|---|---|
| Baseline inverse dynamics QP | Off | Off |
| HOCBF QP | On | Off |
| HOCBF QP with residual compensation | On | On |

The first two configurations are used to compare trajectory tracking with and without collision avoidance constraints.

The last two configurations are used to evaluate the effect of residual torque compensation on the HOCBF control.

### 2.2 Acceleration Realization Error

The joint-acceleration realization RMSE is calculated after the first 5 seconds of the experiment.

| HOCBF formulation | Residual off (rad/s²) | Residual on (rad/s²) |
|---|---:|---:|
| Squared-distance | 10.883 | 1.381 |
| Clearance (earlier experiment) | 10.864 | 1.384 |

Residual torque compensation reduces the acceleration realization RMSE by approximately 87% in both experiments.

### 2.3 HOCBF State Diagnostics

The commanded and actual values of $\phi_2$, together with $\psi_1$ and $h$, are compared to investigate how the acceleration realization error affects the HOCBF constraints.

- Residual off: persistent deviations in the actual second-order barrier dynamics lead to violations of the safety boundary.
- Residual on: the acceleration realization error is reduced, and the barrier state stays close to or above the required safety boundary in the experiment.

## 3. Project Structure

```text
robot-manipulator-control/
├── two_dof_validation/       # 2-DOF kinematics and dynamics validation
└── higher_dof_control/       # 7-DOF FR3 control
    ├── app/                  # Control demos
    ├── include/              # Headers
    ├── src/                  # Implementations
    ├── tests/                # Validation and tests
    ├── scripts/              # Offline plotting utilities
    ├── models/               # FR3 MuJoCo models and assets
    └── CMakeLists.txt
```

## 4. Environment and Running Procedure

### 4.1 Environment

- MuJoCo 3.11.0
- Eigen3
- GLFW
- OSQP
- C++20

### 4.2 Build

```bash
cd higher_dof_control/
cmake -S . -B build \
    -DCMAKE_PREFIX_PATH="$HOME/.mujoco/mujoco-3.11.0"
cmake --build build
```

### 4.3 Control Demos

```bash
./build/fr3_control
./build/fr3_redundancy_demo
./build/fr3_qp_demo
./build/fr3_hocbf_demo
```

The HOCBF demo runs the three experimental configurations and saves the results in `logs/hocbf/`.

The metadata records the experimental parameters, including the selected barrier formulation.

### 4.4 Inspect the Model with MuJoCo

```bash
~/.mujoco/mujoco-3.11.0/bin/simulate
```

Then drag the desired `.xml` file into the `simulate` window.

## 5. Two-DOF Robot Arm Validation and Simple Control

The 2-DOF model is used as a compact C++/MuJoCo learning and validation sandbox.

The main goals are to verify basic manipulator kinematics and dynamics, become familiar with MuJoCo's low-level C API, and implement a minimal task-space control loop.

The validation includes:

- Forward kinematics
- Jacobian
- Gravity torque
- Cartesian task-space PD control with gravity feedforward

This part was developed with MuJoCo 3.7.0.

See [Two-DOF validation](two_dof_validation/README.md) for the implementation details and validation notes.

## References

- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- [Franka Research 3 Specifications](https://frankarobotics.github.io/docs/robot_specifications.html)