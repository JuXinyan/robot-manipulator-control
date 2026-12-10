# Two-DOF Robot Arm Validation and Simple Control
This 2-DOF model is used as a compact C++/MuJoCo learning and validation sandbox. 

The main goals are to verify basic manipulator kinematics and dynamics, become familiar with MuJoCo's low-level C API, and implement a minimal task-space control loop.

**Running procedure:**
```bash
cd two_dof_validation/
cmake -S . -B build
cmake --build build
./build/arm2dof
```

## Overview and Setup
Built a simple 2-DOF planar robot arm in MuJoCo. 

**Goals**
- Validate FK, Jacobian, and basic dynamics.
- Implement Cartesian task-space PD tracking with gravity feedforward.
- Become familiar with MuJoCo's low-level C API.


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

## Validation
### Forward Kinematics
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

### Jacobian
- Analytical Jacobian
    - Take partial derivative manually for the end-effector's position and store in a `Eigen::Matrix2d`.
- MuJoCo reference
    - Use API function 
        ```c++
        mj_jacSite(m, d, mjtNum* jacp, mjtNum* jacr, site_id)
        ```
        to calculate jacobian directly. 
    - Before previous step, create a storage area (here we use a vector whose size is `3 * n->nv`) to store `jacp` (position jacobian), then pass its pointer to `mj_jacSite`.

### Dynamics Validation (partial)
P.s. $\dot{q}$ is set to 0 as MuJoCo doesn't have direct gravity torque calculation method.
- Analytical Dynamics
    - Computational Dynamics

      ```math
      \tau_{g1} = m_1 g l_{c1}\cos\theta_1 + m_2 g \left( l_1\cos\theta_1 + l_{c2}\cos(\theta_1+\theta_2) \right)\\
      \tau_{g2} = m_2 g l_{c2}\cos(\theta_1+\theta_2)
      ```

- MuJoCo `qfrc_bias`
    - As we set $\dot{q}=0$, the velocity-dependent bias terms vanish, the `qfrc_bias` in MuJoCo `mjData` can represent corresponding gravitational torque.

## Task-Space PD Control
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
