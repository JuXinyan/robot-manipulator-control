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
    const fr3::CartesianJacobian& J_c,
    const double relative_tolerance
);

} // namespace redundancy