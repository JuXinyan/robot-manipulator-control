#pragma once

#include <Eigen/Dense>

#include "controllers/inverse_dynamics_qp_controller.hpp"

namespace constraints {

struct HocbfParameters {
    double safety_distance = 0.02;
    double k1 = 5.0;
    double k2 = 5.0;
};

struct HocbfInput {
    Eigen::Matrix<double, 1, Eigen::Dynamic> h_gradient;
    double h = 0.0;
    double h_dot = 0.0;
    double second_order_drift = 0.0;
};

controllers::JointAccelerationLinearConstraint buildHocbfConstraint(
    const HocbfInput& input,
    const HocbfParameters& parameters
);

}  // namespace constraints
