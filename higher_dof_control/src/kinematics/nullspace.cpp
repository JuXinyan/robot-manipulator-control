#include <Eigen/Dense>

#include "math/linear_algebra.hpp"
#include "kinematics/nullspace.hpp"

namespace kinematics{

Eigen::MatrixXd nullSpaceProjector(
    const Eigen::Ref<const Eigen::MatrixXd>& jacobian,
    const double moore_penrose_relative_tolerance
){
    return Eigen::MatrixXd::Identity(jacobian.cols(), jacobian.cols())
        - math::linalg::pseudoInverse(
            jacobian,
            moore_penrose_relative_tolerance
        )
            * jacobian;
}

Eigen::MatrixXd dampedNullSpaceProjector(
    const Eigen::Ref<const Eigen::MatrixXd>& jacobian,
    const double damped_least_squares_damping_factor
){
    return Eigen::MatrixXd::Identity(jacobian.cols(), jacobian.cols())
        - math::linalg::dampedPseudoInverse(
            jacobian,
            damped_least_squares_damping_factor
        ) * jacobian;
}

} // namespace kinematics
