# 2-DOF validation guidance

- This is a self-contained planar MuJoCo validation sandbox. Keep it minimal; do not pull in FR3 abstractions unless the task explicitly requests integration.
- Start with the named file among `src/arm2dof.cpp`, `include/trajectory.hpp`, and `src/trajectory.cpp`. Read `models/arm2dof.xml` only for joint, geometry, actuator, or site behavior.
- Use `CMakeLists.txt` as the build source of truth. It currently targets MuJoCo 3.7.0 through a local path documented in `../README.md`.
- Build from this directory with `cmake -S . -B build` and `cmake --build build --target arm2dof`.
- Do not edit generated `build/` output.
