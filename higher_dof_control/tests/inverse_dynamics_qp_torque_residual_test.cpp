#include <cmath>
#include <iostream>
#include <stdexcept>

#include <Eigen/Dense>

#include "controllers/inverse_dynamics_qp_controller.hpp"

namespace {

void require(
    const bool condition,
    const char* message
)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

controllers::InverseDynamicsQpResult solve(
    controllers::InverseDynamicsQpController& controller,
    const robot::JointState& joint_state,
    const trajectory::CartesianReference& reference,
    const robot::CartesianState& cartesian_state,
    const Eigen::Matrix<double, 6, 7>& cartesian_jacobian,
    const Eigen::Matrix<double, 6, 7>& cartesian_jacobian_dot,
    const Eigen::Matrix<double, 7, 7>& mass_matrix,
    const Eigen::Matrix<double, 7, 1>& bias_torque,
    const std::optional<Eigen::VectorXd>& residual_torque
)
{
    return controller.computeControl(
        reference,
        cartesian_state,
        joint_state,
        cartesian_jacobian,
        cartesian_jacobian_dot,
        mass_matrix,
        bias_torque,
        0.002,
        0.01,
        std::nullopt,
        residual_torque,
        0.3
    );
}

}  // namespace

int main()
{
    constexpr Eigen::Index joint_count = 7;
    robot::JointLimits limits;
    limits.position.lower = Eigen::VectorXd::Constant(joint_count, -10.0);
    limits.position.upper = Eigen::VectorXd::Constant(joint_count, 10.0);
    limits.velocity.lower = Eigen::VectorXd::Constant(joint_count, -100.0);
    limits.velocity.upper = Eigen::VectorXd::Constant(joint_count, 100.0);
    limits.acceleration.lower = Eigen::VectorXd::Constant(joint_count, -100.0);
    limits.acceleration.upper = Eigen::VectorXd::Constant(joint_count, 100.0);
    limits.torque.lower = Eigen::VectorXd::Constant(joint_count, -2.0);
    limits.torque.upper = Eigen::VectorXd::Constant(joint_count, 2.0);

    const Eigen::Matrix3d zero = Eigen::Matrix3d::Zero();
    controllers::InverseDynamicsQpController controller(
        zero,
        zero,
        zero,
        zero,
        1.0,
        1.0,
        limits,
        0.0,
        0.0
    );

    robot::JointState joint_state;
    joint_state.position = Eigen::VectorXd::Zero(joint_count);
    joint_state.velocity = Eigen::VectorXd::Zero(joint_count);

    trajectory::CartesianReference reference;
    reference.position.setZero();
    reference.orientation.setIdentity();
    reference.linear_acceleration << 10.0, -10.0, 10.0;

    robot::CartesianState cartesian_state;
    cartesian_state.position.setZero();
    cartesian_state.linear_velocity.setZero();
    cartesian_state.orientation.setIdentity();
    cartesian_state.angular_velocity.setZero();

    Eigen::Matrix<double, 6, 7> cartesian_jacobian =
        Eigen::Matrix<double, 6, 7>::Zero();
    cartesian_jacobian(3, 0) = 1.0;
    cartesian_jacobian(4, 1) = 1.0;
    cartesian_jacobian(5, 2) = 1.0;
    const Eigen::Matrix<double, 6, 7> cartesian_jacobian_dot =
        Eigen::Matrix<double, 6, 7>::Zero();
    const Eigen::Matrix<double, 7, 7> mass_matrix =
        Eigen::Matrix<double, 7, 7>::Identity();
    const Eigen::Matrix<double, 7, 1> bias_torque =
        Eigen::Matrix<double, 7, 1>::Zero();
    Eigen::Matrix<double, 7, 1> residual_torque;
    residual_torque << 1.5, -1.5, 1.0, 0.0, 0.0, 0.0, 0.0;

    const auto without_residual = solve(
        controller,
        joint_state,
        reference,
        cartesian_state,
        cartesian_jacobian,
        cartesian_jacobian_dot,
        mass_matrix,
        bias_torque,
        std::nullopt
    );
    const auto with_residual = solve(
        controller,
        joint_state,
        reference,
        cartesian_state,
        cartesian_jacobian,
        cartesian_jacobian_dot,
        mass_matrix,
        bias_torque,
        residual_torque
    );
    require(without_residual.solver_succeeded, "Residual-off QP did not solve.");
    require(with_residual.solver_succeeded, "Residual-aware QP did not solve.");

    const Eigen::VectorXd applied_without_residual =
        without_residual.torque + residual_torque;
    require(
        (
            applied_without_residual.array() > limits.torque.upper.array()
        ).any()
        || (
            applied_without_residual.array() < limits.torque.lower.array()
        ).any(),
        "The test stimulus did not expose the residual torque offset."
    );

    const Eigen::VectorXd applied_with_residual =
        with_residual.torque + residual_torque;
    require(
        (
            applied_with_residual.array()
            >= limits.torque.lower.array() - 1e-4
        ).all()
        && (
            applied_with_residual.array()
            <= limits.torque.upper.array() + 1e-4
        ).all(),
        "Residual-aware QP did not keep final applied torque in bounds."
    );
    require(
        (with_residual.torque - without_residual.torque).cwiseAbs().maxCoeff()
            > 0.5,
        "Residual-aware torque bounds did not change the nominal solution."
    );

    std::cout << "inverse_dynamics_qp_torque_residual_test passed\n";
    return 0;
}
