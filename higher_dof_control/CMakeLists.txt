cmake_minimum_required(VERSION 3.16)

project(robot-manipulator-control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# find Eigen
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(mujoco 3.11.0 EXACT CONFIG REQUIRED)

add_executable(fr3_control
    # src/cartesian_trajectory.cpp
    # app/main.cpp
    # app/redundancy_demo.cpp
    src/fr3/redundancy.cpp
    # tests/kinematics_test.cpp
    # tests/redundancy_test.cpp
    src/fr3/fr3_mujoco.cpp
    src/fr3/cartesian_controller.cpp
)

target_link_libraries(fr3_control
    PRIVATE
    mujoco::mujoco
    Eigen3::Eigen
    glfw
)

target_include_directories(fr3_control
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(fr3_control PRIVATE
    PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)