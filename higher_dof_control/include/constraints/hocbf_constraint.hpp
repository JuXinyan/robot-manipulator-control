#pragma once

#include <Eigen/Dense>

#include "controllers/inverse_dynamics_qp_controller.hpp"

namespace constraints {

struct HocbfParameters {
    double safety_distance = 0.02;
    double k1 = 3.0;
    double k2 = 5.0;
};

struct HocbfInput {
    Eigen::Matrix<double, 3, Eigen::Dynamic> collision_point_jacobian;
    Eigen::Vector3d jacobian_dot_times_velocity;
    Eigen::VectorXd joint_velocity;
    Eigen::Vector3d normal;
    double clearance = 0.0;
};

controllers::JointAccelerationLinearConstraint buildHocbfConstraint(
    const HocbfInput& input,
    const HocbfParameters& parameters
);

}  // namespace constraints
