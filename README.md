# robot-manipulator-control

## 1. Two-DOF Robot Arm Validation
This 2-DOF model is mainly used as a learning and validation sandbox, not as the final robot model.

### 1.1 Learning goal
Built a simple 2-DOF planar robot arm in MuJoCo. 

The final goal is to use this model to verify FK, Jacobian, and later dynamics.

**Model:**
- Model file: `models/arm2dof.xml`.
- The model is built according to [MuJoCo: XML reference](https://docs.mujoco.cn/en/stable/XMLreference.html#body-geom-fromto).
- Both joints are revolute joints around the z-axis. (Defining `<joint name="joint1" axis="0 0 1"/>` in the model file.)
- Joint state: Joint positions can be changed through `d->qpos` in `src/arm2dof.cpp` file.

**C++ source**
- `src/arm2dof.cpp` is based on MuJoCo's [`basic.cc`](https://github.com/google-deepmind/mujoco/blob/main/sample/basic.cc) example.
- Two changes were needed:
    - The model is loaded directly from models/arm2dof.xml, so the original command-line model loading code was removed.
    - For MuJoCo 3.7.0, mjv_moveCamera() also needs &scn before &cam.
- The GLFW mouse, keyboard, camera, and rendering code from `basic.cc` is kept for simple visualization.

**MuJoCo path**
- The local MuJoCo path is set manually in `CMakeLists.txt`.
    ```cmake
    set(MUJOCO_DIR "$ENV{HOME}/.mujoco/mujoco-3.7.0")
    ```


### 1.2 Run procedure
```bash
cd two_dof_validation/
cmake -S . -B build
cmake --build build
./build/arm2dof
```

