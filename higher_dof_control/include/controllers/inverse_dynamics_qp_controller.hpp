#pragma once
#include <cstddef>
#include <limits>
#include <optional>

#include <Eigen/Dense>

#include "math/osqp_solver.hpp"
#include "robot/joint_limits.hpp"
#include "robot/robot_state.hpp"
#include "tasks/cartesian_task.hpp"

namespace controllers{

struct JointAccelerationLinearConstraint {
    Eigen::RowVectorXd coefficients;
    double upper_bound = 0.0;
};

struct JointAccelerationLinearConstraints {
    Eigen::MatrixXd coefficients;
    Eigen::VectorXd upper_bounds;
};

enum class InverseDynamicsQpStatus {
    NominalSuccess,
    SafetyFallbackSuccess,
    CompleteFailure
};

struct InverseDynamicsQpResult {
    Eigen::VectorXd torque;
    Eigen::VectorXd joint_acceleration;
    double solve_time_us = 0.0;
    double nominal_solve_time_us = 0.0;
    double fallback_solve_time_us = 0.0;
    double max_constraint_violation =
        std::numeric_limits<double>::infinity();
    double nominal_max_constraint_violation =
        std::numeric_limits<double>::infinity();
    double fallback_max_constraint_violation =
        std::numeric_limits<double>::infinity();
    std::size_t fallback_activation_count = 0;
    InverseDynamicsQpStatus status =
        InverseDynamicsQpStatus::CompleteFailure;
    bool fallback_activated = false;
    bool solver_succeeded = false;
};

class InverseDynamicsQpController{
public:
    InverseDynamicsQpController(
        const Eigen::Matrix3d& position_stiffness,
        const Eigen::Matrix3d& position_damping,
        const Eigen::Matrix3d& orientation_stiffness,
        const Eigen::Matrix3d& orientation_damping,
        double position_task_weight,
        double orientation_task_weight,
        const robot::JointLimits& joint_limits,
        double centering_gain,
        double nullspace_damping,
        Eigen::Index additional_constraint_capacity = 0
    );

    InverseDynamicsQpResult computeControl(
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
            additional_constraints = std::nullopt,
        const std::optional<Eigen::VectorXd>& residual_torque = std::nullopt,
        double damped_least_squares_damping_factor = 0.3
    );

private:
    Eigen::Matrix3d position_stiffness_;
    Eigen::Matrix3d position_damping_;
    Eigen::Matrix3d orientation_stiffness_;
    Eigen::Matrix3d orientation_damping_;
    double position_task_weight_;
    double orientation_task_weight_;
    robot::JointLimits joint_limits_;
    double centering_gain_;
    double nullspace_damping_;
    Eigen::Index additional_constraint_capacity_;
    std::size_t fallback_activation_count_ = 0;
    math::qp::OsqpSolver qp_solver_;
    math::qp::OsqpSolver fallback_qp_solver_;
};

}// namespace controllers
