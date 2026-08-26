#pragma once

#include <Eigen/Dense>

#include "controllers/inverse_dynamics_qp_controller.hpp"

namespace constraints {

struct HocbfParameters {
    double safety_distance = 0.05;
    double k1 = 6.0;
    double k2 = 5.0;
};

struct HocbfInput {
    Eigen::Vector3d collision_point_position;
    Eigen::Matrix<double, 3, Eigen::Dynamic> collision_point_jacobian;
    Eigen::Vector3d jacobian_dot_times_velocity;
    Eigen::VectorXd joint_velocity;
    Eigen::Vector3d obstacle_position;
    double robot_radius = 0.0;
    double obstacle_radius = 0.0;
};

controllers::JointAccelerationLinearConstraint buildHocbfConstraint(
    const HocbfInput& input,
    const HocbfParameters& parameters
);

}  // namespace constraints
