# Repository instructions

## Context discipline

- Classify each task before exploring: project/build, 2-DOF validation, FR3 core, experiment/app, simulation, model, test, or offline analysis.
- Use the repo `project-context` skill, then search exact symbols or paths with `rg`. Open only the relevant declaration, implementation, caller, and test; expand when evidence is insufficient.
- Never recursively scan or read the whole repository by default. Do not inspect generated build/log files or model meshes/images unless the task requires them.

## Routing

- `two_dof_validation/`: isolated planar validation sandbox; follow its local `AGENTS.md`.
- `higher_dof_control/`: FR3 control stack, simulations, experiments, and analysis; follow its local `AGENTS.md`.
- `README.md` is the canonical project overview. Subsystem `CMakeLists.txt` files are canonical for dependencies, targets, and source membership.

## Permanent rules

- Preserve unrelated user changes and keep edits within the requested subsystem.
- Prefer focused verification for the touched target; do not claim tests are wired into CMake without checking.
- Keep AGENTS.md files as operational guidance. Put project explanations in canonical docs instead of duplicating them here.
