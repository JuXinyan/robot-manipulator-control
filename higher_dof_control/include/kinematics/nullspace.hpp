#pragma once

#include <Eigen/Dense>

namespace kinematics {

Eigen::MatrixXd nullSpaceProjector(
    const Eigen::Ref<const Eigen::MatrixXd>& jacobian,
    double moore_penrose_relative_tolerance
);

Eigen::MatrixXd dampedNullSpaceProjector(
    const Eigen::Ref<const Eigen::MatrixXd>& jacobian,
    double damped_least_squares_damping_factor
);

} // namespace kinematics