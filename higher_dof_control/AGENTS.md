# FR3 subsystem guidance

- Read `../README.md` only when project intent or setup is needed; use `CMakeLists.txt` as the source of truth for target composition and dependencies.
- Keep `robot_control_core` independent of MuJoCo. MuJoCo-specific state/model access belongs in `fr3/`; viewer and run-loop behavior belongs in `simulation/`; scenario wiring and logging belong in `experiments/` and `app/`.
- For a behavior change, begin with the matching public header under `include/` and implementation under `src/`, then locate the nearest caller or test with `rg`. Do not read every demo or experiment.
- Add new implementation files to the correct CMake target. Keep executable-specific configuration in its `app/*.cpp` entry point.
- Treat `models/franka_fr3` as model/vendor data: inspect or edit only the named XML/asset required by the task.
- Build from this directory with `cmake -S . -B build` and `cmake --build build --target <target>`. Dependencies and MuJoCo 3.11.0 setup are documented in `../README.md` and `CMakeLists.txt`.
- `tests/` contains standalone/local programs and is not currently registered with CTest in `CMakeLists.txt`; choose verification from the actual target wiring.
- Keep generated `build/`, `logs/`, plots, CSV files, and Python caches out of source edits.
