#include <Eigen/Dense>

#include "fr3/fr3_types.hpp"
#include "fr3/redundancy.hpp"
#include "math/linear_algebra.hpp"

namespace redundancy{

double jointCenteringCost(const fr3::JointVector& q, const fr3::Fr3Mujoco::JointLimits& joint_limits){
    const fr3::JointVector half_range = 0.5 * (joint_limits.upper - joint_limits.lower);
    const fr3::JointVector q_mid = 0.5 * (joint_limits.upper + joint_limits.lower);
    const fr3::JointVector normalized_offset = (q - q_mid).cwiseQuotient(half_range);

    return normalized_offset.squaredNorm();
}

fr3::JointVector jointCenteringCostGradient(
    const fr3::JointVector& q, const fr3::Fr3Mujoco::JointLimits& joint_limits
){
    const fr3::JointVector half_range = 0.5 * (joint_limits.upper - joint_limits.lower);
    const fr3::JointVector q_mid = 0.5 * (joint_limits.upper + joint_limits.lower);
    const fr3::JointVector normalized_offset = (q - q_mid).cwiseQuotient(half_range);

    const fr3::JointVector gradient = 2 * normalized_offset.cwiseQuotient(half_range);

    return gradient;
}

Eigen::Matrix<double, fr3::kDof, fr3::kDof> nullSpaceProjector(
    const fr3::CartesianJacobian& J_c,
    const double relative_tolerance
){
    Eigen::Matrix<double, fr3::kDof, fr3::kDof> N;
    N = Eigen::Matrix<double, fr3::kDof, fr3::kDof>::Identity()
        - linalg::pseudoInverse(J_c, relative_tolerance) * J_c;
    return N;
}

} // namespace redundancy