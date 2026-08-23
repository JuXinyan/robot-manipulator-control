#include <Eigen/Dense>

#include "math/linear_algebra.hpp"
#include "fr3/fr3_types.hpp"
#include "fr3/redundancy.hpp"

namespace redundancy{

double jointCenteringCost(const fr3::JointVector& q, const fr3::JointLimits& joint_limits){
    const fr3::JointVector half_range = 0.5 * (joint_limits.upper - joint_limits.lower);
    const fr3::JointVector q_mid = 0.5 * (joint_limits.upper + joint_limits.lower);
    const fr3::JointVector normalized_offset = (q - q_mid).cwiseQuotient(half_range);

    return normalized_offset.squaredNorm();
}

fr3::JointVector jointCenteringCostGradient(
    const fr3::JointVector& q, const fr3::JointLimits& joint_limits
){
    const fr3::JointVector half_range = 0.5 * (joint_limits.upper - joint_limits.lower);
    const fr3::JointVector q_mid = 0.5 * (joint_limits.upper + joint_limits.lower);
    const fr3::JointVector normalized_offset = (q - q_mid).cwiseQuotient(half_range);

    const fr3::JointVector gradient = 2 * normalized_offset.cwiseQuotient(half_range);

    return gradient;
}

Eigen::Matrix<double, fr3::kDof, fr3::kDof> nullSpaceProjector(
    const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>& J,
    const double moore_penrose_relative_tolerance
){
    Eigen::Matrix<double, fr3::kDof, fr3::kDof> N;
    N = Eigen::Matrix<double, fr3::kDof, fr3::kDof>::Identity()
        - linalg::pseudoInverse(J, moore_penrose_relative_tolerance) * J;
    return N;
}

Eigen::Matrix<double, fr3::kDof, fr3::kDof> dampedNullSpaceProjector(
    const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>& J,
    const double damped_least_squares_damping_factor
){
    Eigen::Matrix<double, fr3::kDof, fr3::kDof> N;
    N = Eigen::Matrix<double, fr3::kDof, fr3::kDof>::Identity()
        - linalg::dampedPseudoInverse(J, damped_least_squares_damping_factor) * J;
    return N;
}

} // namespace redundancy