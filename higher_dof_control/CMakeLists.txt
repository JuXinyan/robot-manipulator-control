cmake_minimum_required(VERSION 3.16)

project(robot-manipulator-control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(
    PREPEND
    CMAKE_PREFIX_PATH
    "$ENV{HOME}/libraries/osqp/install"
    "$ENV{HOME}/libraries/osqp-eigen/install"
)

# find Eigen and MuJoCo
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(mujoco 3.11.0 EXACT CONFIG REQUIRED)
find_package(OsqpEigen CONFIG REQUIRED)

# ==== library0: robot_control_core
add_library(robot_control_core
    src/robot/robot_state.cpp
    src/tasks/cartesian_task.cpp
    src/trajectory/cartesian_trajectory.cpp
    src/controllers/cartesian_controller.cpp
    src/constraints/joint_acceleration_bounds.cpp
    src/constraints/hocbf_constraint.cpp
    src/controllers/inverse_dynamics_qp_controller.cpp
    src/kinematics/nullspace.cpp
    src/diagnostics/jacobian_diagnostics.cpp
    src/objectives/joint_objectives.cpp
    src/math/collision_geometry.cpp
    src/math/osqp_solver.cpp
)
target_include_directories(robot_control_core
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(robot_control_core
    PUBLIC
    Eigen3::Eigen
    OsqpEigen::OsqpEigen
)

# ==== library1: mujoco_adapter_fr3
add_library(mujoco_adapter_fr3
    src/fr3/fr3_mujoco.cpp
)
target_include_directories(mujoco_adapter_fr3
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mujoco_adapter_fr3
    PUBLIC
    mujoco::mujoco
    robot_control_core
)

# ==== library2: mujoco_viewer
add_library(mujoco_viewer
    src/simulation/mujoco_viewer.cpp
)
target_include_directories(mujoco_viewer
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mujoco_viewer
    PUBLIC
    mujoco::mujoco
    glfw
)

# ==== library3: simulation_runner
add_library(simulation_runner
    src/simulation/simulation_runner.cpp
)
target_include_directories(simulation_runner
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(simulation_runner
    PUBLIC
    mujoco::mujoco
    mujoco_viewer
)

# ==== library4: experiment_support
add_library(experiment_support
    src/experiments/experiment_support.cpp
)
target_include_directories(experiment_support
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(experiment_support
    PUBLIC
    robot_control_core
    mujoco_adapter_fr3
    mujoco::mujoco
)

# ============== Executable Program 1 ==============
add_executable(fr3_control
    app/main.cpp
    src/experiments/cartesian_tracking_experiment.cpp
)

target_link_libraries(fr3_control
    PRIVATE
    robot_control_core
    mujoco_adapter_fr3
    mujoco_viewer
    simulation_runner
    experiment_support
    mujoco::mujoco
)

target_compile_definitions(fr3_control
    PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)


# ============== Executable Program 2 ==============
add_executable(fr3_redundancy_demo
    app/redundancy_demo.cpp
    src/experiments/redundancy_experiment.cpp
)

target_link_libraries(fr3_redundancy_demo
    PRIVATE
    robot_control_core
    mujoco_adapter_fr3
    mujoco_viewer
    simulation_runner
    experiment_support
    mujoco::mujoco
)

target_compile_definitions(fr3_redundancy_demo
    PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)


# ============== Executable Program 3 ==============
add_executable(fr3_qp_demo
    app/qp_demo.cpp
    src/experiments/qp_experiment.cpp
    src/experiments/redundancy_experiment.cpp
)

target_link_libraries(fr3_qp_demo
    PRIVATE
    robot_control_core
    mujoco_adapter_fr3
    mujoco_viewer
    simulation_runner
    experiment_support
    mujoco::mujoco
)

target_compile_definitions(fr3_qp_demo
    PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)


# ============== Executable Program 4 ==============
add_executable(fr3_hocbf_demo
    app/hocbf_demo.cpp
    src/experiments/hocbf_experiment.cpp
)

target_link_libraries(fr3_hocbf_demo
    PRIVATE
    robot_control_core
    mujoco_adapter_fr3
    mujoco_viewer
    simulation_runner
    experiment_support
    mujoco::mujoco
)

target_compile_definitions(fr3_hocbf_demo
    PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)


# ============== Executable Program 5 ==============
add_executable(fr3_cartesian_pd_tuning
    app/cartesian_pd_tuning.cpp
    src/experiments/cartesian_pd_tuning_experiment.cpp
)

target_link_libraries(fr3_cartesian_pd_tuning
    PRIVATE
    robot_control_core
    mujoco_adapter_fr3
    simulation_runner
    experiment_support
    mujoco::mujoco
)

target_compile_definitions(fr3_cartesian_pd_tuning
    PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
