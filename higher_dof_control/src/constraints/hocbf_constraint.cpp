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
        !input.collision_point_position.allFinite() ||
        !input.collision_point_jacobian.allFinite() ||
        !input.jacobian_dot_times_velocity.allFinite() ||
        !input.joint_velocity.allFinite() ||
        !input.obstacle_position.allFinite()
    ) {
        throw std::invalid_argument(
            "HOCBF inputs must contain only finite values."
        );
    }
    if (
        !std::isfinite(input.robot_radius) ||
        input.robot_radius < 0.0 ||
        !std::isfinite(input.obstacle_radius) ||
        input.obstacle_radius <= 0.0
    ) {
        throw std::invalid_argument(
            "Collision radii must be finite with non-negative robot radius and positive obstacle radius."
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

    const Eigen::Vector3d relative_position =
        input.collision_point_position - input.obstacle_position;
    const Eigen::Vector3d collision_point_velocity =
        input.collision_point_jacobian * input.joint_velocity;
    const double minimum_distance =
        input.robot_radius
        + input.obstacle_radius
        + parameters.safety_distance;

    const double h = relative_position.squaredNorm()
        - minimum_distance * minimum_distance;
    const double h_dot = 2.0 * relative_position.dot(
        collision_point_velocity
    );

    controllers::JointAccelerationLinearConstraint constraint;
    constraint.coefficients = -2.0 * relative_position.transpose()
        * input.collision_point_jacobian;
    constraint.upper_bound =
        2.0 * collision_point_velocity.squaredNorm()
        + 2.0 * relative_position.dot(
            input.jacobian_dot_times_velocity
        )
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
