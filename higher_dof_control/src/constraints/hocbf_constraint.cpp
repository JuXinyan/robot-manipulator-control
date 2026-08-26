#include "constraints/hocbf_constraint.hpp"

#include <cmath>
#include <stdexcept>

namespace constraints {

controllers::JointAccelerationLinearConstraint buildHocbfConstraint(
    const HocbfInput& input,
    const HocbfParameters& parameters
) {
    const Eigen::Index joint_count = input.joint_velocity.size();
    if (
        joint_count <= 0 ||
        input.collision_point_jacobian.cols() != joint_count
    ) {
        throw std::invalid_argument(
            "HOCBF inputs have inconsistent joint dimensions."
        );
    }
    if (
        !input.collision_point_jacobian.allFinite() ||
        !input.jacobian_dot_times_velocity.allFinite() ||
        !input.joint_velocity.allFinite() ||
        !input.normal.allFinite() ||
        !std::isfinite(input.clearance)
    ) {
        throw std::invalid_argument(
            "HOCBF inputs must contain only finite values."
        );
    }
    if (
        std::abs(input.normal.norm() - 1.0) > 1e-9
    ) {
        throw std::invalid_argument(
            "The HOCBF collision normal must have unit length."
        );
    }
    if (
        !std::isfinite(parameters.safety_distance) ||
        parameters.safety_distance < 0.0 ||
        !std::isfinite(parameters.k1) ||
        parameters.k1 <= 0.0 ||
        !std::isfinite(parameters.k2) ||
        parameters.k2 <= 0.0
    ) {
        throw std::invalid_argument(
            "HOCBF parameters must be finite with non-negative safety distance and positive gains."
        );
    }

    const Eigen::Vector3d collision_point_velocity =
        input.collision_point_jacobian * input.joint_velocity;
    const double h = input.clearance - parameters.safety_distance;
    const double h_dot = input.normal.dot(
        collision_point_velocity
    );

    controllers::JointAccelerationLinearConstraint constraint;
    constraint.coefficients = -input.normal.transpose()
        * input.collision_point_jacobian;
    // The omitted signed-distance curvature term is non-negative outside a
    // static convex obstacle, so this local form is conservative.
    constraint.upper_bound =
        input.normal.dot(input.jacobian_dot_times_velocity)
        + (parameters.k1 + parameters.k2) * h_dot
        + parameters.k1 * parameters.k2 * h;

    if (
        !constraint.coefficients.allFinite() ||
        !std::isfinite(constraint.upper_bound)
    ) {
        throw std::runtime_error(
            "HOCBF constraint computation produced a non-finite value."
        );
    }

    return constraint;
}

}  // namespace constraints
