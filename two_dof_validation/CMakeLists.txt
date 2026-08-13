cmake_minimum_required(VERSION 3.16)

project(robot-manipulator-control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# find Eigen
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# TODO: find_package(mujoco REQUIRED)
# Setting local MuJoCo path
set(MUJOCO_DIR "$ENV{HOME}/.mujoco/mujoco-3.7.0")
include_directories("${MUJOCO_DIR}/include")
link_directories("${MUJOCO_DIR}/lib")

add_executable(arm2dof
    src/arm2dof.cpp
    src/trajectory.cpp
)

target_link_libraries(arm2dof
    PRIVATE
    mujoco
    Eigen3::Eigen
    glfw
)

target_include_directories(arm2dof
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)