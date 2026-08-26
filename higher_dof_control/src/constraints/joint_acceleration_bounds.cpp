#include "constraints/joint_acceleration_bounds.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

void validateInput(
    const robot::JointState& joint_state,
    const robot::JointLimits& joint_limits,
    const double control_timestep
)
{
    const Eigen::Index joint_count = joint_state.position.size();
    if (
        joint_count <= 0 ||
        joint_state.velocity.size() != joint_count ||
        joint_limits.position.lower.size() != joint_count ||
        joint_limits.position.upper.size() != joint_count ||
        joint_limits.velocity.lower.size() != joint_count ||
        joint_limits.velocity.upper.size() != joint_count ||
        joint_limits.acceleration.lower.size() != joint_count ||
        joint_limits.acceleration.upper.size() != joint_count
    ) {
        throw std::invalid_argument(
            "Joint state and acceleration-bound inputs have inconsistent dimensions."
        );
    }
    if (
        !joint_state.position.allFinite() ||
        !joint_state.velocity.allFinite() ||
        !joint_limits.position.lower.allFinite() ||
        !joint_limits.position.upper.allFinite() ||
        !joint_limits.velocity.lower.allFinite() ||
        !joint_limits.velocity.upper.allFinite() ||
        !joint_limits.acceleration.lower.allFinite() ||
        !joint_limits.acceleration.upper.allFinite()
    ) {
        throw std::invalid_argument(
            "Acceleration-bound inputs must contain only finite values."
        );
    }
    if (
        (joint_limits.position.lower.array()
            > joint_limits.position.upper.array()).any() ||
        (joint_limits.velocity.lower.array()
            > joint_limits.velocity.upper.array()).any() ||
        (joint_limits.acceleration.lower.array()
            > joint_limits.acceleration.upper.array()).any()
    ) {
        throw std::invalid_argument(
            "An acceleration-bound lower limit exceeds its upper limit."
        );
    }
    if (!std::isfinite(control_timestep) || control_timestep <= 0.0) {
        throw std::invalid_argument(
            "The control timestep must be finite and positive."
        );
    }
}

}  // namespace

namespace constraints {

bool JointAccelerationBounds::isFeasible() const
{
    return combined.lower.size() > 0
        && combined.lower.size() == combined.upper.size()
        && (combined.lower.array() <= combined.upper.array()).all();
}

JointAccelerationBounds buildJointAccelerationBounds(
    const robot::JointState& joint_state,
    const robot::JointLimits& joint_limits,
    const double control_timestep
)
{
    validateInput(joint_state, joint_limits, control_timestep);

    const Eigen::VectorXd& joint_position = joint_state.position;
    const Eigen::VectorXd& joint_velocity = joint_state.velocity;
    const double timestep_squared = control_timestep * control_timestep;

    JointAccelerationBounds bounds;
    bounds.position_based.lower = 2.0 * (joint_limits.position.lower
        - joint_position - control_timestep * joint_velocity) / timestep_squared;
    bounds.position_based.upper = 2.0 * (joint_limits.position.upper
        - joint_position - control_timestep * joint_velocity) / timestep_squared;

    const Eigen::VectorXd distance_to_lower =
        (joint_position - joint_limits.position.lower).cwiseMax(0.0);
    const Eigen::VectorXd distance_to_upper =
        (joint_limits.position.upper - joint_position).cwiseMax(0.0);

    const Eigen::VectorXd lower_braking_acceleration =
        joint_limits.acceleration.upper.cwiseMax(0.0);
    const Eigen::VectorXd upper_braking_acceleration =
        (-joint_limits.acceleration.lower).cwiseMax(0.0);

    bounds.safe_velocity.lower = joint_limits.velocity.lower.cwiseMax(
        -(2.0 * lower_braking_acceleration.array()
            * distance_to_lower.array()).sqrt().matrix()
    );
    bounds.safe_velocity.upper = joint_limits.velocity.upper.cwiseMin(
        (2.0 * upper_braking_acceleration.array()
            * distance_to_upper.array()).sqrt().matrix()
    );

    // Keep the next state inside v^2 <= 2 * a_brake * distance.
    // Solving the discrete update for joint acceleration gives these roots.
    const Eigen::VectorXd lower_braking_root =
        (lower_braking_acceleration.array()
            * (8.0 * distance_to_lower.array()
                + 4.0 * control_timestep * joint_velocity.array()
                + lower_braking_acceleration.array() * timestep_squared))
        .cwiseMax(0.0).sqrt().matrix();
    const Eigen::VectorXd upper_braking_root =
        (upper_braking_acceleration.array()
            * (8.0 * distance_to_upper.array()
                - 4.0 * control_timestep * joint_velocity.array()
                + upper_braking_acceleration.array() * timestep_squared))
        .cwiseMax(0.0).sqrt().matrix();

    bounds.braking_based.lower =
        (-2.0 * joint_velocity
            + control_timestep * lower_braking_acceleration
            - lower_braking_root) / (2.0 * control_timestep);
    bounds.braking_based.upper =
        (-2.0 * joint_velocity
            - control_timestep * upper_braking_acceleration
            + upper_braking_root) / (2.0 * control_timestep);

    bounds.hardware_velocity_based.lower =
        (joint_limits.velocity.lower - joint_velocity) / control_timestep;
    bounds.hardware_velocity_based.upper =
        (joint_limits.velocity.upper - joint_velocity) / control_timestep;

    bounds.velocity_based.lower = bounds.hardware_velocity_based.lower.cwiseMax(
        bounds.braking_based.lower
    );
    bounds.velocity_based.upper = bounds.hardware_velocity_based.upper.cwiseMin(
        bounds.braking_based.upper
    );

    bounds.combined.lower = joint_limits.acceleration.lower
        .cwiseMax(bounds.position_based.lower)
        .cwiseMax(bounds.velocity_based.lower);
    bounds.combined.upper = joint_limits.acceleration.upper
        .cwiseMin(bounds.position_based.upper)
        .cwiseMin(bounds.velocity_based.upper);

    return bounds;
}

void throwIfJointAccelerationBoundsInfeasible(
    const JointAccelerationBounds& bounds,
    const robot::JointState& joint_state,
    const robot::JointLimits& joint_limits,
    const double control_timestep
)
{
    if (bounds.isFeasible()) {
        return;
    }

    for (Eigen::Index index = 0;
         index < bounds.combined.lower.size();
         ++index) {
        if (bounds.combined.lower(index) <= bounds.combined.upper(index)) {
            continue;
        }

        std::cerr << std::setprecision(17)
                  << "Infeasible acceleration interval for joint "
                  << index + 1 << ":\n"
                  << "  q = " << joint_state.position(index) << " rad\n"
                  << "  dq = " << joint_state.velocity(index) << " rad/s\n"
                  << "  position limits = ["
                  << joint_limits.position.lower(index) << ", "
                  << joint_limits.position.upper(index) << "] rad\n"
                  << "  velocity limits = ["
                  << joint_limits.velocity.lower(index) << ", "
                  << joint_limits.velocity.upper(index) << "] rad/s\n"
                  << "  safe velocity limits = ["
                  << bounds.safe_velocity.lower(index) << ", "
                  << bounds.safe_velocity.upper(index) << "] rad/s\n"
                  << "  acceleration limits = ["
                  << joint_limits.acceleration.lower(index) << ", "
                  << joint_limits.acceleration.upper(index) << "] rad/s^2\n"
                  << "  position-based acceleration limits = ["
                  << bounds.position_based.lower(index) << ", "
                  << bounds.position_based.upper(index) << "] rad/s^2\n"
                  << "  hardware velocity-based acceleration limits = ["
                  << bounds.hardware_velocity_based.lower(index) << ", "
                  << bounds.hardware_velocity_based.upper(index) << "] rad/s^2\n"
                  << "  braking-based acceleration limits = ["
                  << bounds.braking_based.lower(index) << ", "
                  << bounds.braking_based.upper(index) << "] rad/s^2\n"
                  << "  combined velocity-based acceleration limits = ["
                  << bounds.velocity_based.lower(index) << ", "
                  << bounds.velocity_based.upper(index) << "] rad/s^2\n"
                  << "  merged acceleration limits = ["
                  << bounds.combined.lower(index) << ", "
                  << bounds.combined.upper(index) << "] rad/s^2\n"
                  << "  dt = " << control_timestep << " s\n";
    }

    throw std::runtime_error(
        "The position, velocity, and acceleration limits "
        "produce an infeasible acceleration interval."
    );
}

}  // namespace constraints
