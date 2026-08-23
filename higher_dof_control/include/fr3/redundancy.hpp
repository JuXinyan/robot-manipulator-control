#pragma once

#include "fr3/fr3_types.hpp"

namespace redundancy{

double jointCenteringCost(
    const fr3::JointVector& q, 
    const fr3::JointLimits& joint_limits);

fr3::JointVector jointCenteringCostGradient(
    const fr3::JointVector& q, const fr3::JointLimits& joint_limits
);

Eigen::Matrix<double, fr3::kDof, fr3::kDof> nullSpaceProjector(
    const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>& J,
    const double moore_penrose_relative_tolerance
);

Eigen::Matrix<double, fr3::kDof, fr3::kDof> dampedNullSpaceProjector(
    const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>& J,
    const double damped_least_squares_damping_factor
);

} // namespace redundancy