# robot-manipulator-control

A C++/MuJoCo learning project to build a reusable robot manipulator control stack, starting from a minimal 2-DOF validation sandbox and extending to a higher-DOF manipulator.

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
└── higher_dof_control/        # TODO
    ├── models/
    ├── include/
    ├── src/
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

### 1.1 Learning goal
Built a simple 2-DOF planar robot arm in MuJoCo. 

- **Validation:** use this model to verify FK, Jacobian, dynamics.
- **Cartesian (Task space) PD end-effector tracking:** model-based gravity feedforward task-space PD tracking.


**Model:**
- Model file: `models/arm2dof.xml`.
- The model is built by modifying [TU Delft RO47021 project's jax-double-pendulum model](https://github.com/tud-phi/ics-pa-sv/tree/main/jax_double_pendulum) with modify rules [MuJoCo: XML reference](https://docs.mujoco.cn/en/stable/XMLreference.html#body-geom-fromto).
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
    $$
    x = L_1 \cos{\theta_1} + L_2 \cos{\theta_1 + \theta_2}\\
    y = L_1 \sin{\theta_1} + L_2 \sin{\theta_1 + \theta_2}
    $$
- MuJoCo reference
    - After `mj_step()`, some derived quantities may not yet be synchronized with the latest qpos.
    - Call `mj_forward(m, d)` to recompute the derived quantities from the current state.
    - Read the MuJoCo-computed world-frame end-effector position from `d->site_xpos`.

#### 1.2.2 Jacobian
- Analytical Jacobian
    - Take partial derivitave manually for the end-effector's position and store in a `Eigen::Matrix2d`.
- MuJoCo reference
    - Use API function 
        ```c++
        mj_jacSite(m, d, mjtNum* jacp, mjtNum* jacr, site_id)
        ```
        to calculate jacobian directly. 
    - Before previous step, create a storage area (here we use a vector whose size is `3 * n->nv`) to store `jacp` (position jacobian), then pass its pointer to `mj_jacSite`.

#### 1.2.3 Dynamics validation (partial)
P.s. $\dot{q}$ is set to 0 as MuJoCo doesn't have direct gravity torque calculation method.
- Analytical Dynamics
    - Computational Dynamics
        $$
        \tau_{g1} = m_1 g l_{c1}\cos\theta_1 + m_2 g \left( l_1\cos\theta_1 + l_{c2}\cos(\theta_1+\theta_2) \right)\\
        \tau_{g2} = m_2 g l_{c2}\cos(\theta_1+\theta_2)
        $$
- MuJoCo `qfrc_bias`
    - As we set $\dot{q}=0$, the velocity-dependent bias terms vanish, the `qfrc_bias` in MuJoCo `mjData` can represent corresponding gravitational torque.


### 1.3 Easy Control
- End-effector Reference PD Control
    $$    
    \dot{p} = J(q) \dot{q}\\
    F_{\text{fb}} = K_p (p_{\text{ref}} - p_{\text{ee}}) + K_d (\dot{p_{\text{ref}}} - \dot{p_{\text{ee}}} )\\
    \tau_{\text{fb}} = J^T F_{\text{fb}} 
    $$
    Note: Distinguish difference with torque and force, Joint-space and Cartisian-space.
- Gravity Feedforward Compensation: same as Dynamics Validation part.
- Total Control Input:
$$
\tau_{\text{cmd}} = \tau_{\text{fb}} + g(q)
$$

## 2. Higher-DOF Manipulator Control
