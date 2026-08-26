---
name: project-context
description: Route robot-manipulator-control tasks to the smallest relevant file set before code inspection. Use for implementation, debugging, review, testing, build, model, or analysis work in this repository; do not use for generic questions unrelated to the repository.
---

# Project Context

Minimize context before solving the task. Do not recursively read the repository.

## Route the task

1. Check `git status --short` so existing user work is not mistaken for task changes.
2. Classify the request before opening code: project/build, 2-DOF validation, FR3 core, FR3 experiment/app, simulation, model, test, or offline analysis.
3. Locate named paths and symbols with targeted `rg -n` or `rg --files <subdirectory>`. Start with declarations, their matching implementation, and one direct caller or relevant test.
4. Expand only when a symbol is unresolved, the data flow remains ambiguous, or build/test evidence points outside that set. State the evidence that justifies expansion.
5. Stop gathering context once the change surface and verification path are clear.

Never inspect mesh/image assets or dump every source file by default. Read XML models only for tasks involving names, joints, actuators, geometry, limits, or scene composition.

## Smallest starting sets

- Project intent or setup: `README.md`; add the relevant subsystem `CMakeLists.txt` only for build facts.
- Build target or dependency: the relevant `CMakeLists.txt`, then the named `app/*.cpp` entry point. CMake is canonical for target membership.
- 2-DOF behavior: `two_dof_validation/CMakeLists.txt` and the named file among `src/arm2dof.cpp`, `include/trajectory.hpp`, and `src/trajectory.cpp`; add `models/arm2dof.xml` only for model semantics.
- FR3 controller, task, trajectory, kinematics, objective, or math behavior: the matching `higher_dof_control/include/<area>/...` header and `src/<area>/...` implementation; use `rg` to find one affected experiment or test.
- QP or safety constraint: the named controller pair under `include/controllers` and `src/controllers`; add `math/osqp_solver`, the QP/HOCBF experiment pair, or collision geometry only when the task crosses that boundary.
- Experiment behavior or logging: the named `app` entry point plus its `include/experiments` and `src/experiments` pair. Read `experiment_support` only for shared lifecycle, logging, metadata, or overlays.
- MuJoCo state/kinematics mapping: `include/fr3/fr3_mujoco.hpp` and `src/fr3/fr3_mujoco.cpp`; add `fr3_types.hpp`, joint limits, or one named XML model as required.
- Simulation loop or UI: the relevant file pair under `simulation`; add the app or experiment that calls it, not every demo.
- Plotting or PD tuning: the named script plus the app/experiment that produces its CSV. Add CMake only when the executable contract or dependency is involved.
- Tests: start with the named test and the production header/implementation it exercises. Check `higher_dof_control/CMakeLists.txt` before assuming a test is registered.

Follow the closest `AGENTS.md` for local invariants. Treat `README.md` as the canonical project overview and each subsystem's `CMakeLists.txt` as the canonical build graph; this skill is only a context router.
