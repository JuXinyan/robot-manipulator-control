#include "controllers/inverse_dynamics_qp_controller.hpp"
#include "kinematics/nullspace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

#include "constraints/joint_acceleration_bounds.hpp"
#include "math/osqp_solver.hpp"
#include "objectives/joint_objectives.hpp"
#include "robot/joint_limits.hpp"
#include "tasks/cartesian_task.hpp"


namespace {

constexpr double kConstraintResidualTolerance = 1e-5;
constexpr double kSafetyFallbackBrakingGain = 10.0;

struct QpSolveAttempt {
    Eigen::VectorXd joint_acceleration;
    double solve_time_us = 0.0;
    double max_constraint_violation =
        std::numeric_limits<double>::infinity();
    bool succeeded = false;
};

double maximumConstraintViolation(
    const Eigen::Ref<const Eigen::MatrixXd>& constraint_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& lower_bound,
    const Eigen::Ref<const Eigen::VectorXd>& upper_bound,
    const Eigen::Ref<const Eigen::VectorXd>& solution
) {
    if (!solution.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }

    const Eigen::VectorXd constraint_value =
        constraint_matrix * solution;
    if (!constraint_value.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }

    double maximum_violation = 0.0;
    for (Eigen::Index index = 0;
         index < constraint_value.size();
         ++index) {
        maximum_violation = std::max(
            maximum_violation,
            lower_bound(index) - constraint_value(index)
        );
        maximum_violation = std::max(
            maximum_violation,
            constraint_value(index) - upper_bound(index)
        );
    }
    return std::max(0.0, maximum_violation);
}

QpSolveAttempt solveAndCheck(
    math::qp::OsqpSolver& solver,
    const Eigen::Ref<const Eigen::MatrixXd>& hessian,
    const Eigen::Ref<const Eigen::VectorXd>& gradient,
    const Eigen::Ref<const Eigen::MatrixXd>& constraint_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& lower_bound,
    const Eigen::Ref<const Eigen::VectorXd>& upper_bound
) {
    QpSolveAttempt attempt;
    const auto solve_start = std::chrono::steady_clock::now();
    try {
        attempt.joint_acceleration = solver.solve(
            hessian,
            gradient,
            constraint_matrix,
            lower_bound,
            upper_bound
        );
        attempt.max_constraint_violation = maximumConstraintViolation(
            constraint_matrix,
            lower_bound,
            upper_bound,
            attempt.joint_acceleration
        );
        attempt.succeeded =
            attempt.max_constraint_violation
            <= kConstraintResidualTolerance;
    } catch (const std::exception&) {
        attempt.succeeded = false;
    }
    const auto solve_end = std::chrono::steady_clock::now();
    attempt.solve_time_us = std::chrono::duration<double, std::micro>(
        solve_end - solve_start
    ).count();
    return attempt;
}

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
    const double joint_acceleration_weight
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
        !std::isfinite(joint_acceleration_weight) ||
        joint_acceleration_weight < 0.0
    ) {
        throw std::invalid_argument(
            "The joint acceleration weight must be finite and non-negative."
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

void validateAdditionalConstraints(
    const std::optional<
        controllers::JointAccelerationLinearConstraints
        >& constraints,
    const Eigen::Index expected_joint_count,
    const Eigen::Index constraint_capacity
) {
    if (!constraints.has_value()) {
        return;
    }
    if (
        constraints->coefficients.cols() != expected_joint_count ||
        constraints->upper_bounds.size()
            != constraints->coefficients.rows()
    ) {
        throw std::invalid_argument(
            "Additional joint-acceleration constraints have inconsistent dimensions."
        );
    }
    if (
        constraints->coefficients.rows() > constraint_capacity
    ) {
        throw std::invalid_argument(
            "Additional joint-acceleration constraints exceed the configured capacity."
        );
    }
    if (
        !constraints->coefficients.allFinite() ||
        !constraints->upper_bounds.allFinite()
    ) {
        throw std::invalid_argument(
            "Additional joint-acceleration constraints must be finite."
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
    double nullspace_damping,
    const Eigen::Index additional_constraint_capacity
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
      additional_constraint_capacity_(additional_constraint_capacity),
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
    if (additional_constraint_capacity_ < 0) {
        throw std::invalid_argument(
            "The additional constraint capacity must be non-negative."
        );
    }
    validateJointLimits(joint_limits_);
}

InverseDynamicsQpResult InverseDynamicsQpController::computeControl(
    const trajectory::CartesianReference& reference,
    const robot::CartesianState& cartesian_state,
    const robot::JointState& joint_state,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian_dot,
    const Eigen::Ref<const Eigen::MatrixXd>& mass_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& bias_torque,
    double control_timestep,
    double joint_acceleration_weight,
    const std::optional<JointAccelerationLinearConstraints>&
        additional_constraints,
    const std::optional<Eigen::VectorXd>& residual_torque,
    double damped_least_squares_damping_factor
){
    const Eigen::Index joint_count =
        joint_limits_.position.lower.size();
    const Eigen::VectorXd& joint_position = joint_state.position;
    const Eigen::VectorXd& joint_velocity = joint_state.velocity;

    validateControllerInput(
        joint_position, joint_velocity,
        cartesian_jacobian, cartesian_jacobian_dot,
        mass_matrix,
        bias_torque,
        joint_count,
        control_timestep,
        joint_acceleration_weight
    );
    validateAdditionalConstraints(
        additional_constraints,
        joint_count,
        additional_constraint_capacity_
    );
    if (residual_torque.has_value() &&
        (residual_torque->size() != joint_count || !residual_torque->allFinite())) {
        throw std::invalid_argument(
            "Residual torque must be a finite vector matching the joint count."
        );
    }
    if (!std::isfinite(damped_least_squares_damping_factor) ||
        damped_least_squares_damping_factor <= 0.0) {
        throw std::invalid_argument(
            "Damped least-squares damping factor must be positive."
        );
    }

    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, cartesian_state);

    // Cartesian Jacobian and task vectors [angular; linear]
    Eigen::Matrix<double, 6, 1> commanded_acceleration;
    commanded_acceleration.head<3>() = reference.angular_acceleration
        + orientation_stiffness_ * error.orientation
        + orientation_damping_ * error.angular_velocity;
    commanded_acceleration.tail<3>() = reference.linear_acceleration
        + position_stiffness_ * error.position
        + position_damping_ * error.linear_velocity;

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
    const Eigen::MatrixXd null_space_projector =
        kinematics::dampedNullSpaceProjector(
            cartesian_jacobian,
            damped_least_squares_damping_factor
        );
    const Eigen::VectorXd preferred_joint_acceleration =
        null_space_projector * (
            -centering_gain_ * centering_gradient
            -nullspace_damping_ * joint_velocity
        );

    // 1. Hessian
    const Eigen::MatrixXd hessian = cartesian_jacobian.transpose()
            * task_weights.asDiagonal() * cartesian_jacobian
            + joint_acceleration_weight
                * Eigen::MatrixXd::Identity(joint_count, joint_count);

    // 2. Gradient
    const Eigen::VectorXd gradient = -cartesian_jacobian.transpose()
            * task_weights.asDiagonal() * task_target
            - joint_acceleration_weight * preferred_joint_acceleration;

    // 3. Joint acceleration bounds
    const constraints::JointAccelerationBounds acceleration_bounds =
        constraints::buildJointAccelerationBounds(
            joint_state,
            joint_limits_,
            control_timestep
        );

    Eigen::MatrixXd constraint_matrix(
        2 * joint_count + additional_constraint_capacity_,
        joint_count
    );
    constraint_matrix.topRows(joint_count) = Eigen::MatrixXd::Identity(joint_count, joint_count);
    constraint_matrix.middleRows(joint_count, joint_count) = mass_matrix;

    Eigen::VectorXd lower_bound(constraint_matrix.rows());
    Eigen::VectorXd upper_bound(constraint_matrix.rows());

    lower_bound.head(joint_count) = acceleration_bounds.combined.lower;
    const Eigen::VectorXd torque_offset =
        bias_torque + (residual_torque.has_value()
            ? residual_torque.value()
            : Eigen::VectorXd::Zero(joint_count));
    lower_bound.segment(joint_count, joint_count) =
        joint_limits_.torque.lower - torque_offset;

    upper_bound.head(joint_count) = acceleration_bounds.combined.upper;
    upper_bound.segment(joint_count, joint_count) =
        joint_limits_.torque.upper - torque_offset;

    if (additional_constraint_capacity_ > 0) {
        constraint_matrix.bottomRows(
            additional_constraint_capacity_
        ).setZero();
        lower_bound.tail(
            additional_constraint_capacity_
        ).setConstant(
            -OsqpEigen::INFTY
        );
        upper_bound.tail(
            additional_constraint_capacity_
        ).setConstant(
            OsqpEigen::INFTY
        );
    }
    if (additional_constraints.has_value()) {
        const Eigen::Index active_constraint_count =
            additional_constraints->coefficients.rows();
        constraint_matrix.middleRows(
            2 * joint_count,
            active_constraint_count
        ) = additional_constraints->coefficients;
        upper_bound.segment(
            2 * joint_count,
            active_constraint_count
        ) = additional_constraints->upper_bounds;
    }

    InverseDynamicsQpResult result;
    const QpSolveAttempt nominal_attempt = solveAndCheck(
        qp_solver_,
        hessian,
        gradient,
        constraint_matrix,
        lower_bound,
        upper_bound
    );
    result.nominal_solve_time_us = nominal_attempt.solve_time_us;
    result.nominal_max_constraint_violation =
        nominal_attempt.max_constraint_violation;

    if (nominal_attempt.succeeded) {
        result.joint_acceleration =
            nominal_attempt.joint_acceleration;
        result.torque = mass_matrix * result.joint_acceleration
            + bias_torque;
        result.solve_time_us = result.nominal_solve_time_us;
        result.max_constraint_violation =
            result.nominal_max_constraint_violation;
        result.fallback_activation_count =
            fallback_activation_count_;
        result.status = InverseDynamicsQpStatus::NominalSuccess;
        result.solver_succeeded = true;
        return result;
    }

    ++fallback_activation_count_;
    result.fallback_activated = true;
    result.fallback_activation_count = fallback_activation_count_;

    // 0.5 * ||qddot + K_brake * qdot||^2. All safety constraints
    // remain unchanged; only nominal and secondary objectives are removed.
    const Eigen::MatrixXd fallback_hessian =
        Eigen::MatrixXd::Identity(joint_count, joint_count);
    const Eigen::VectorXd fallback_gradient =
        kSafetyFallbackBrakingGain * joint_velocity;
    const QpSolveAttempt fallback_attempt = solveAndCheck(
        fallback_qp_solver_,
        fallback_hessian,
        fallback_gradient,
        constraint_matrix,
        lower_bound,
        upper_bound
    );
    result.fallback_solve_time_us = fallback_attempt.solve_time_us;
    result.fallback_max_constraint_violation =
        fallback_attempt.max_constraint_violation;
    result.solve_time_us = result.nominal_solve_time_us
        + result.fallback_solve_time_us;

    if (fallback_attempt.succeeded) {
        result.joint_acceleration =
            fallback_attempt.joint_acceleration;
        result.torque = mass_matrix * result.joint_acceleration
            + bias_torque;
        result.max_constraint_violation =
            result.fallback_max_constraint_violation;
        result.status =
            InverseDynamicsQpStatus::SafetyFallbackSuccess;
        result.solver_succeeded = true;
        return result;
    }

    result.joint_acceleration = Eigen::VectorXd::Zero(joint_count);
    result.torque = Eigen::VectorXd::Zero(joint_count);
    result.max_constraint_violation =
        result.fallback_max_constraint_violation;
    result.status = InverseDynamicsQpStatus::CompleteFailure;
    return result;
}

}// namespace controllers
