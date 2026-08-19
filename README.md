# robot-manipulator-control

A C++/MuJoCo learning project to build a reusable robot manipulator control stack, starting from a minimal 2-DOF validation sandbox and extending to a higher-DOF manipulator.

The 2-DOF validation sandbox was developed with MuJoCo 3.7.0, while the higher-DOF FR3 project uses MuJoCo 3.11.0.

## Table of Contents
- [Project Structure](#project-structure)
- [1. Two-DOF Robot Arm Validation and Simple Control](#1-two-dof-robot-arm-validation-and-simple-control)
  - [1.1 Overview and Setup](#11-overview-and-setup)
  - [1.2 Validation](#12-validation)
    - [1.2.1 Forward Kinematics](#121-forward-kinematics)
    - [1.2.2 Jacobian](#122-jacobian)
    - [1.2.3 Dynamics Validation](#123-dynamics-validation-partial)
  - [1.3 Task-Space PD Control](#13-task-space-pd-control)
- [2. Higher-DOF Manipulator Control](#2-higher-dof-manipulator-control)
  - [2.1 Overview and Setup](#21-overview-and-setup)

## Project Structure
```text
robot-manipulator-control/
├── two_dof_validation/
│   ├── models/
│   │   └── arm2dof.xml
│   ├── include/
│   │   └── trajectory.hpp
│   ├── src/
│   │   ├── arm2dof.cpp
│   │   └── trajectory.cpp
│   └── CMakeLists.txt
│
└── higher_dof_control/        # 7-DOF FR3 control
    ├── app/
    │   └── main.cpp
    │
    ├── include/
    │   ├── fr3/
    │   │   ├── cartesian_controller.hpp
    │   │   ├── fr3_mujoco.hpp
    │   │   └── fr3_types.hpp
    │   ├── math/
    │   │   ├── se3.hpp
    │   │   └── so3.hpp
    │   └── ellipse_trajectory.hpp
    │
    ├── src/
    │   ├── fr3/
    │   │   ├── cartesian_controller.cpp
    │   │   └── fr3_mujoco.cpp
    │   └── ellipse_trajectory.cpp
    │
    ├── tests/
    │   └── kinematics_test.cpp
    │
    ├── scripts/
    │   ├── plot_cartesian_orientation.py
    │   └── plot_cartesian_position.py
    │
    ├── models/
    │   └── franka_fr3/
    │       ├── assets/
    │       ├── fr3.png
    │       ├── fr3.xml
    │       ├── fr3_torque.xml
    │       ├── scene.xml
    │       ├── scene_torque.xml
    │       ├── README.md
    │       ├── CHANGELOG.md
    │       └── LICENSE
    │
    └── CMakeLists.txt
```

## 1. Two-DOF Robot Arm Validation and Simple Control
This 2-DOF model is used as a compact C++/MuJoCo learning and validation sandbox. 

The main goals are to verify basic manipulator kinematics and dynamics, become familiar with MuJoCo's low-level C API, and implement a minimal task-space control loop.

**Running procedure:**
```bash
cd two_dof_validation/
cmake -S . -B build
cmake --build build
./build/arm2dof
```

### 1.1 Overview and Setup
Built a simple 2-DOF planar robot arm in MuJoCo. 

**Goals**
- Validate FK, Jacobian, and basic dynamics.
- Implement Cartesian task-space PD tracking with gravity feedforward.
- Become familiar with MuJoCo's low-level C API.


**Model:**
- Model file: `models/arm2dof.xml`.
- The model is built by modifying [jax-double-pendulum model](https://github.com/tud-phi/ics-pa-sv/tree/main/jax_double_pendulum) used in [TU Delft RO47021 project](https://github.com/tud-phi/ics-pa-sv/tree/main) with rules [MuJoCo: XML reference](https://docs.mujoco.cn/en/stable/XMLreference.html#body-geom-fromto).
- Both joints are revolute joints (`hinge` in MuJoCo) around the z-axis.
- Joint state: Joint positions can be changed through `d->qpos` in `src/arm2dof.cpp` file.

**C++ source**
- `src/arm2dof.cpp` is based on MuJoCo's [`basic.cc`](https://github.com/google-deepmind/mujoco/blob/main/sample/basic.cc) example.
- Two changes were needed:
    - The model is loaded directly from `models/arm2dof.xml`, so the original command-line model loading code was removed.
    - For MuJoCo 3.7.0, `mjv_moveCamera()` also needs `&scn` before `&cam`.
- The GLFW mouse, keyboard, camera, and rendering code from `basic.cc` is kept for simple visualization.

**MuJoCo path**
- The local MuJoCo path is set manually in `CMakeLists.txt`.
    ```cmake
    set(MUJOCO_DIR "$ENV{HOME}/.mujoco/mujoco-3.7.0")
    ```

### 1.2 Validation
#### 1.2.1 Forward Kinematics
Validation: Compare the analytical FK result with MuJoCo `site_xpos`.

- Analytical FK
    - Read the current joint angles $\theta_1, \theta_2$ from `d->qpos`.
    - Compute the end-effector $(x,y)$ position using the analytical FK of the 2-DOF planar arm.

    ```math
    x = L_1 \cos{\theta_1} + L_2 \cos{\theta_1 + \theta_2}\\
    y = L_1 \sin{\theta_1} + L_2 \sin{\theta_1 + \theta_2}
    ```

- MuJoCo reference
    - After `mj_step()`, some derived quantities may not yet be synchronized with the latest qpos.
    - Call `mj_forward(m, d)` to recompute the derived quantities from the current state.
    - Read the MuJoCo-computed world-frame end-effector position from `d->site_xpos`.

#### 1.2.2 Jacobian
- Analytical Jacobian
    - Take partial derivative manually for the end-effector's position and store in a `Eigen::Matrix2d`.
- MuJoCo reference
    - Use API function 
        ```c++
        mj_jacSite(m, d, mjtNum* jacp, mjtNum* jacr, site_id)
        ```
        to calculate jacobian directly. 
    - Before previous step, create a storage area (here we use a vector whose size is `3 * n->nv`) to store `jacp` (position jacobian), then pass its pointer to `mj_jacSite`.

#### 1.2.3 Dynamics Validation (partial)
P.s. $\dot{q}$ is set to 0 as MuJoCo doesn't have direct gravity torque calculation method.
- Analytical Dynamics
    - Computational Dynamics

      ```math
      \tau_{g1} = m_1 g l_{c1}\cos\theta_1 + m_2 g \left( l_1\cos\theta_1 + l_{c2}\cos(\theta_1+\theta_2) \right)\\
      \tau_{g2} = m_2 g l_{c2}\cos(\theta_1+\theta_2)
      ```

- MuJoCo `qfrc_bias`
    - As we set $\dot{q}=0$, the velocity-dependent bias terms vanish, the `qfrc_bias` in MuJoCo `mjData` can represent corresponding gravitational torque.

### 1.3 Task-Space PD Control
Referenced [ellipse trajectory](https://github.com/tud-phi/ics-pa-sv/tree/main/jax_double_pendulum/motion_planning) and [gravity compensation & PD control](https://github.com/tud-phi/ics-pa-sv/blob/main/assignment/problem_2/task_2a-2_pd_plus_gravity_compensation_control.ipynb) in [TU Delft RO47021 project](https://github.com/tud-phi/ics-pa-sv/tree/main).
- End-effector Reference PD Control

    ```math
    \dot{p} = J(q) \dot{q}\\
    F_{\text{fb}} = K_p (p_{\text{ref}} - p_{\text{ee}}) + K_d (\dot{p_{\text{ref}}} - \dot{p_{\text{ee}}} )\\
    \tau_{\text{fb}} = J^T F_{\text{fb}} 
    ```

    Note: Distinguish difference with torque and force, Joint-space and Cartesian-space.
- Gravity Feedforward Compensation: same as Dynamics Validation part.
- Total Control Input:

  ```math
  \tau_{\text{cmd}} = \tau_{\text{fb}} + g(q)
  ```

## 2. Higher-DOF Manipulator Control

This part uses the Franka Research 3 (FR3) model from MuJoCo Menagerie and is developed with MuJoCo 3.11.0.

**Environment**
- MuJoCo 3.11.0
- Eigen3
- GLFW
- C++20

**Running procedure:**
```bash
cd higher_dof_control/
cmake -S . -B build \
    -DCMAKE_PREFIX_PATH="$HOME/.mujoco/mujoco-3.11.0"
cmake --build build
./build/fr3_control
```

### 2.1 Overview and Setup

**Robot model:** 

Franka Research 3 (FR3), 7-DOF serial manipulator. See [FR3 Kinematic Configuration](https://frankarobotics.github.io/docs/robot_specifications.html#kinematic-configuration).

**Inspect the model with MuJoCo `simulate`:**
```bash
~/.mujoco/mujoco-3.11.0/bin/simulate
```
Then drag the desired `.xml` file into the `simulate` window.
