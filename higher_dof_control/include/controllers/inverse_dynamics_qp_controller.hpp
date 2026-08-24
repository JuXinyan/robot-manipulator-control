#pragma once
#include <Eigen/Dense>

#include "math/osqp_solver.hpp"
#include "robot/joint_limits.hpp"

namespace controllers{

struct InverseDynamicsQpResult {
    Eigen::VectorXd torque;
    Eigen::VectorXd joint_acceleration;
    bool solver_succeeded = false;
};

class InverseDynamicsQpController{
public:
    InverseDynamicsQpController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping,
        const robot::JointLimits& joint_limits,
        double centering_gain,
        double nullspace_damping
    );

    InverseDynamicsQpResult computeTaskTorque(
        const Eigen::Vector3d& desired_position,
        const Eigen::Vector3d& desired_velocity,
        const Eigen::Vector3d& desired_acceleration,
        const Eigen::Vector3d& current_position,
        const Eigen::Vector3d& current_velocity,
        const Eigen::Ref<const Eigen::VectorXd>& joint_position,
        const Eigen::Ref<const Eigen::VectorXd>& joint_velocity,
        const Eigen::Ref<
            const Eigen::Matrix<double, 3, Eigen::Dynamic>
            >& position_jacobian,
        const Eigen::Ref<
            const Eigen::Matrix<double, 3, Eigen::Dynamic>
            >& position_jacobian_dot,
        const Eigen::Ref<const Eigen::MatrixXd>& mass_matrix,
        const Eigen::Ref<const Eigen::VectorXd>& bias_torque,
        double control_timestep,
        double damping_factor
    );

private:
    Eigen::Matrix3d stiffness_;
    Eigen::Matrix3d damping_;
    robot::JointLimits joint_limits_;
    double centering_gain_;
    double nullspace_damping_;
    math::qp::OsqpSolver qp_solver_;
};

}// namespace controllers
