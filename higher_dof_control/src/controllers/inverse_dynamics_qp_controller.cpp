#include "controllers/inverse_dynamics_qp_controller.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "math/osqp_solver.hpp"
#include "math/so3.hpp"
#include "objectives/joint_objectives.hpp"
#include "robot/joint_limits.hpp"


namespace {

void validateJointLimits(
    const robot::JointLimits& joint_limits
) {
    const Eigen::Index joint_count =
        joint_limits.position.lower.size();

    if (joint_count <= 0) {
        throw std::invalid_argument(
            "Joint limits must contain at least one joint."
        );
    }
    if (
        joint_limits.position.upper.size() != joint_count ||
        joint_limits.velocity.lower.size() != joint_count ||
        joint_limits.velocity.upper.size() != joint_count ||
        joint_limits.acceleration.lower.size() != joint_count ||
        joint_limits.acceleration.upper.size() != joint_count ||
        joint_limits.torque.lower.size() != joint_count ||
        joint_limits.torque.upper.size() != joint_count
    ) {
        throw std::invalid_argument(
            "All joint-limit vectors must have the same dimension."
        );
    }
    if (
        !joint_limits.position.lower.allFinite() ||
        !joint_limits.position.upper.allFinite() ||
        !joint_limits.velocity.lower.allFinite() ||
        !joint_limits.velocity.upper.allFinite() ||
        !joint_limits.acceleration.lower.allFinite() ||
        !joint_limits.acceleration.upper.allFinite() ||
        !joint_limits.torque.lower.allFinite() ||
        !joint_limits.torque.upper.allFinite()
    ) {
        throw std::invalid_argument(
            "Joint limits must contain only finite values."
        );
    }
    if (
        (
            joint_limits.position.lower.array() >
            joint_limits.position.upper.array()
        ).any()
    ) {
        throw std::invalid_argument(
            "A joint position lower bound exceeds its upper bound."
        );
    }
    if (
        (
            joint_limits.velocity.lower.array() >
            joint_limits.velocity.upper.array()
        ).any()
    ) {
        throw std::invalid_argument(
            "A joint velocity lower bound exceeds its upper bound."
        );
    }
    if (
        (
            joint_limits.acceleration.lower.array() >
            joint_limits.acceleration.upper.array()
        ).any()
    ) {
        throw std::invalid_argument(
            "A joint acceleration lower bound exceeds its upper bound."
        );
    }
    if (
        (
            joint_limits.torque.lower.array() >
            joint_limits.torque.upper.array()
        ).any()
    ) {
        throw std::invalid_argument(
            "A joint torque lower bound exceeds its upper bound."
        );
    }
}

void validateControllerInput(
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& joint_velocity,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian_dot,
    const Eigen::Ref<const Eigen::MatrixXd>& mass_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& bias_torque,
    const Eigen::Index expected_joint_count,
    const double control_timestep,
    const double damping_factor
) {
    if (
        joint_position.size() != expected_joint_count ||
        joint_velocity.size() != expected_joint_count ||
        cartesian_jacobian.cols() != expected_joint_count ||
        cartesian_jacobian_dot.cols() != expected_joint_count ||
        mass_matrix.rows() != expected_joint_count ||
        mass_matrix.cols() != expected_joint_count ||
        bias_torque.size() != expected_joint_count
    ) {
        throw std::invalid_argument(
            "Controller inputs have inconsistent joint dimensions."
        );
    }
    if (
        !joint_position.allFinite() ||
        !joint_velocity.allFinite() ||
        !cartesian_jacobian.allFinite() ||
        !cartesian_jacobian_dot.allFinite() ||
        !mass_matrix.allFinite() ||
        !bias_torque.allFinite()
    ) {
        throw std::invalid_argument(
            "Controller inputs must contain only finite values."
        );
    }
    if (
        !std::isfinite(control_timestep) ||
        control_timestep <= 0.0
    ) {
        throw std::invalid_argument(
            "The control timestep must be finite and positive."
        );
    }
    if (
        !std::isfinite(damping_factor) ||
        damping_factor < 0.0
    ) {
        throw std::invalid_argument(
            "The damping factor must be finite and non-negative."
        );
    }
    if (
        !mass_matrix.isApprox(
            mass_matrix.transpose(),
            1e-10
        )
    ) {
        throw std::invalid_argument(
            "The joint-space mass matrix must be symmetric."
        );
    }
}

} // namespace

namespace controllers{

InverseDynamicsQpController::InverseDynamicsQpController(
    const Eigen::Matrix3d& position_stiffness,
    const Eigen::Matrix3d& position_damping,
    const Eigen::Matrix3d& orientation_stiffness,
    const Eigen::Matrix3d& orientation_damping,
    double position_task_weight,
    double orientation_task_weight,
    const robot::JointLimits& joint_limits,
    double centering_gain,
    double nullspace_damping
)
    : position_stiffness_(position_stiffness),
      position_damping_(position_damping),
      orientation_stiffness_(orientation_stiffness),
      orientation_damping_(orientation_damping),
      position_task_weight_(position_task_weight),
      orientation_task_weight_(orientation_task_weight),
      joint_limits_(joint_limits),
      centering_gain_(centering_gain),
      nullspace_damping_(nullspace_damping),
      qp_solver_()
{
    if (!position_stiffness_.allFinite() ||
        !position_damping_.allFinite() ||
        !orientation_stiffness_.allFinite() ||
        !orientation_damping_.allFinite())
    {
        throw std::invalid_argument(
            "Controller gains must contain only finite values."
        );
    }
    if (!std::isfinite(position_task_weight_) ||
        !std::isfinite(orientation_task_weight_) ||
        position_task_weight_ <= 0.0 ||
        orientation_task_weight_ <= 0.0)
    {
        throw std::invalid_argument(
            "Cartesian task weights must be finite and positive."
        );
    }
    if (!std::isfinite(centering_gain_) ||
        !std::isfinite(nullspace_damping_) ||
        centering_gain_ < 0.0 ||
        nullspace_damping_ < 0.0)
    {
        throw std::invalid_argument(
            "Joint-centering gains must be finite and non-negative."
        );
    }
    validateJointLimits(joint_limits_);
}

InverseDynamicsQpResult InverseDynamicsQpController::computeTaskTorque(
    const Eigen::Vector3d& desired_position,
    const Eigen::Vector3d& desired_velocity,
    const Eigen::Vector3d& desired_acceleration,
    const Eigen::Matrix3d& desired_orientation,
    const Eigen::Vector3d& desired_angular_velocity,
    const Eigen::Vector3d& desired_angular_acceleration,
    const Eigen::Vector3d& current_position,
    const Eigen::Vector3d& current_velocity,
    const Eigen::Matrix3d& current_orientation,
    const Eigen::Vector3d& current_angular_velocity,
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& joint_velocity,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian_dot,
    const Eigen::Ref<const Eigen::MatrixXd>& mass_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& bias_torque,
    double control_timestep,
    double damping_factor
){
    const Eigen::Index joint_count =
        joint_limits_.position.lower.size();

    validateControllerInput(
        joint_position, joint_velocity,
        cartesian_jacobian, cartesian_jacobian_dot,
        mass_matrix,
        bias_torque,
        joint_count,
        control_timestep,
        damping_factor
    );

    const Eigen::Vector3d position_error = desired_position - current_position;
    const Eigen::Vector3d velocity_error = desired_velocity - current_velocity;
    const Eigen::Vector3d orientation_error = math::so3::vee(
        0.5 * (desired_orientation * current_orientation.transpose()
            - current_orientation * desired_orientation.transpose())
    );
    const Eigen::Vector3d angular_velocity_error =
        desired_angular_velocity - current_angular_velocity;

    // Cartesian Jacobian and task vectors use [angular; linear] ordering.
    Eigen::Matrix<double, 6, 1> commanded_acceleration;
    commanded_acceleration.head<3>() = desired_angular_acceleration
        + orientation_stiffness_ * orientation_error
        + orientation_damping_ * angular_velocity_error;
    commanded_acceleration.tail<3>() = desired_acceleration
        + position_stiffness_ * position_error
        + position_damping_ * velocity_error;

    const Eigen::Matrix<double, 6, 1> task_target = commanded_acceleration
        - cartesian_jacobian_dot * joint_velocity;

    Eigen::Matrix<double, 6, 1> task_weights;
    task_weights.head<3>().setConstant(orientation_task_weight_);
    task_weights.tail<3>().setConstant(position_task_weight_);

    const Eigen::VectorXd centering_gradient =
        objectives::jointCenteringCostGradient(
            joint_position,
            joint_limits_.position.lower,
            joint_limits_.position.upper
        );
    const Eigen::VectorXd preferred_joint_acceleration =
        -centering_gain_ * centering_gradient
        -nullspace_damping_ * joint_velocity;

    const double regularization = damping_factor * damping_factor;

    // 1. Hessian
    const Eigen::MatrixXd hessian = cartesian_jacobian.transpose()
            * task_weights.asDiagonal() * cartesian_jacobian
            + regularization * Eigen::MatrixXd::Identity(joint_count, joint_count);

    // 2. Gradient
    const Eigen::VectorXd gradient = -cartesian_jacobian.transpose()
            * task_weights.asDiagonal() * task_target
            - regularization * preferred_joint_acceleration;

    // 3. Constraint matrices, two Bounds
    const double timestep_squared = control_timestep * control_timestep;

    const Eigen::VectorXd position_based_lower = 2.0 * (joint_limits_.position.lower
            - joint_position - control_timestep * joint_velocity) / timestep_squared;
    const Eigen::VectorXd position_based_upper = 2.0 * (joint_limits_.position.upper
            - joint_position - control_timestep * joint_velocity) / timestep_squared;

    const Eigen::VectorXd distance_to_lower =
        (joint_position - joint_limits_.position.lower).cwiseMax(0.0);
    const Eigen::VectorXd distance_to_upper =
        (joint_limits_.position.upper - joint_position).cwiseMax(0.0);

    const Eigen::VectorXd lower_braking_acceleration =
        joint_limits_.acceleration.upper.cwiseMax(0.0);
    const Eigen::VectorXd upper_braking_acceleration =
        (-joint_limits_.acceleration.lower).cwiseMax(0.0);

    const Eigen::VectorXd safe_velocity_lower =
        joint_limits_.velocity.lower.cwiseMax(
            -(2.0 * lower_braking_acceleration.array()
                * distance_to_lower.array()).sqrt().matrix()
        );
    const Eigen::VectorXd safe_velocity_upper =
        joint_limits_.velocity.upper.cwiseMin(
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

    const Eigen::VectorXd braking_based_lower =
        (-2.0 * joint_velocity
            + control_timestep * lower_braking_acceleration
            - lower_braking_root) / (2.0 * control_timestep);
    const Eigen::VectorXd braking_based_upper =
        (-2.0 * joint_velocity
            - control_timestep * upper_braking_acceleration
            + upper_braking_root) / (2.0 * control_timestep);

    const Eigen::VectorXd hardware_velocity_based_lower =
        (joint_limits_.velocity.lower - joint_velocity) / control_timestep;
    const Eigen::VectorXd hardware_velocity_based_upper =
        (joint_limits_.velocity.upper - joint_velocity) / control_timestep;

    const Eigen::VectorXd velocity_based_lower =
        hardware_velocity_based_lower.cwiseMax(braking_based_lower);
    const Eigen::VectorXd velocity_based_upper =
        hardware_velocity_based_upper.cwiseMin(braking_based_upper);

    // l = max(l(acc), l(vel), l(pos)). u the same
    const Eigen::VectorXd acceleration_lower = joint_limits_.acceleration.lower
            .cwiseMax(position_based_lower).cwiseMax(velocity_based_lower);
    const Eigen::VectorXd acceleration_upper = joint_limits_.acceleration.upper
            .cwiseMin(position_based_upper).cwiseMin(velocity_based_upper);

    if ((acceleration_lower.array() > acceleration_upper.array()).any()) 
    {
        for (Eigen::Index index = 0; index < joint_count; ++index) {
            if (acceleration_lower(index) <= acceleration_upper(index)) {
                continue;
            }

            std::cerr << std::setprecision(17)
                      << "Infeasible acceleration interval for joint "
                      << index + 1 << ":\n"
                      << "  q = " << joint_position(index) << " rad\n"
                      << "  dq = " << joint_velocity(index) << " rad/s\n"
                      << "  position limits = ["
                      << joint_limits_.position.lower(index) << ", "
                      << joint_limits_.position.upper(index) << "] rad\n"
                      << "  velocity limits = ["
                      << joint_limits_.velocity.lower(index) << ", "
                      << joint_limits_.velocity.upper(index) << "] rad/s\n"
                      << "  safe velocity limits = ["
                      << safe_velocity_lower(index) << ", "
                      << safe_velocity_upper(index) << "] rad/s\n"
                      << "  acceleration limits = ["
                      << joint_limits_.acceleration.lower(index) << ", "
                      << joint_limits_.acceleration.upper(index) << "] rad/s^2\n"
                      << "  position-based acceleration limits = ["
                      << position_based_lower(index) << ", "
                      << position_based_upper(index) << "] rad/s^2\n"
                      << "  hardware velocity-based acceleration limits = ["
                      << hardware_velocity_based_lower(index) << ", "
                      << hardware_velocity_based_upper(index) << "] rad/s^2\n"
                      << "  braking-based acceleration limits = ["
                      << braking_based_lower(index) << ", "
                      << braking_based_upper(index) << "] rad/s^2\n"
                      << "  combined velocity-based acceleration limits = ["
                      << velocity_based_lower(index) << ", "
                      << velocity_based_upper(index) << "] rad/s^2\n"
                      << "  merged acceleration limits = ["
                      << acceleration_lower(index) << ", "
                      << acceleration_upper(index) << "] rad/s^2\n"
                      << "  dt = " << control_timestep << " s\n";
        }

        throw std::runtime_error(
            "The position, velocity, and acceleration limits "
            "produce an infeasible acceleration interval."
        );
    }

    Eigen::MatrixXd constraint_matrix(2 * joint_count, joint_count);
    constraint_matrix.topRows(joint_count) = Eigen::MatrixXd::Identity(joint_count, joint_count);
    constraint_matrix.bottomRows(joint_count) = mass_matrix;

    Eigen::VectorXd lower_bound(2 * joint_count);
    Eigen::VectorXd upper_bound(2 * joint_count);

    lower_bound.head(joint_count) = acceleration_lower;
    lower_bound.tail(joint_count) = joint_limits_.torque.lower - bias_torque;

    upper_bound.head(joint_count) = acceleration_upper;
    upper_bound.tail(joint_count) = joint_limits_.torque.upper - bias_torque;

    const Eigen::VectorXd optimal_joint_acceleration =
        qp_solver_.solve(
            hessian,
            gradient,
            constraint_matrix,
            lower_bound,
            upper_bound
        );

    InverseDynamicsQpResult result;

    result.joint_acceleration = optimal_joint_acceleration;
    result.torque = mass_matrix * optimal_joint_acceleration + bias_torque;
    result.solver_succeeded = true;
    return result;
}

}// namespace controllers
