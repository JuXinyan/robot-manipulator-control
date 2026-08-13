# robot-manipulator-control

## 1. Two-DOF Robot Arm Validation and Simple Control
This 2-DOF model is mainly used as a learning and validation sandbox, not as the final robot model.

**Running procedure:**
```bash
cd two_dof_validation/
cmake -S . -B build
cmake --build build
./build/arm2dof
```

### 1.1 Learning goal
Built a simple 2-DOF planar robot arm in MuJoCo. 

The final goal is to use this model to verify FK, Jacobian, and later dynamics.

**Model:**
- Model file: `models/arm2dof.xml`.
- The model is built by modifying [TU Delft RO47021 project's jax-double-pendulum model](https://github.com/tud-phi/ics-pa-sv/tree/main/jax_double_pendulum) with modify rules [MuJoCo: XML reference](https://docs.mujoco.cn/en/stable/XMLreference.html#body-geom-fromto).
- Both joints are revolute joints (`hinge` in MuJoCo) around the y-axis.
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
- MuJoCo reference
    - After `mj_step()`, some derived quantities may not yet be synchronized with the latest qpos.
    - Call `mj_forward(m, d)` to recompute the derived quantities from the current state.
    - Read the MuJoCo-computed world-frame end-effector position from `d->site_xpos`.

#### 1.2.2 Jacobian
Validation: Compare analytical with MuJoCo.

- Analytical Jacobian
    - Take partial derivitave manually for the end-effector's position and store in a `Eigen::Matrix2d`.
- MuJoCo reference
    - Use API function `mj_jacSite(m, d, mjtNum* jacp, mjtNum* jacr, site_id)` to calculate jacobian directly. 
    - Before previous step, create a storage area (here we use a vector whose size is `3 * n->nv`) to store `jacp` (position jacobian), then pass its pointer to `mj_jacSite`.

#### 1.2.3 Minimal dynamics validation

- 目的不是验证“MuJoCo 的积分器有没有写对”——这没什么项目价值。
- 而是验证你理解的 2R dynamics 和 XML 模型是不是同一个物理系统。
- 最值得验证的是 gravity torque，或者 M(q)、bias force 这类量中的一个。


### 1.3 Easy Control
- joint-space PD position control。
- 先让两个 joint 跟踪简单 reference。
- 然后再考虑 gravity compensation / computed torque，区别就会非常直观。