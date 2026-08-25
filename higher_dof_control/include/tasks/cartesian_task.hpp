#pragma once

#include <Eigen/Dense>

#include "robot/robot_state.hpp"
#include "trajectory/cartesian_trajectory.hpp"

namespace tasks {

struct CartesianError {
    Eigen::Vector3d position;
    Eigen::Vector3d linear_velocity;
    Eigen::Vector3d orientation;
    Eigen::Vector3d angular_velocity;
};

CartesianError computeCartesianError(
    const trajectory::CartesianReference& reference,
    const robot::CartesianState& state
);

}  // namespace tasks
