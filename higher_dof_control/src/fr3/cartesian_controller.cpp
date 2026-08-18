#include "fr3/cartesian_controller.hpp"

namespace fr3{
// TODO Change to CartesianController after adding orientation
CartesianPositionController::CartesianPositionController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping
    )
    : stiffness_(stiffness),
      damping_(damping){
    }

JointVector CartesianPositionController::computeTaskTorque(
    const Eigen::Vector3d& desired_position,
    const Eigen::Vector3d& desired_velocity,
    const Eigen::Vector3d& current_position,
    const Eigen::Vector3d& current_velocity,
    const PositionJacobian& position_jacobian
) const{
    Eigen::Vector3d position_error = desired_position - current_position;
    Eigen::Vector3d velocity_error = desired_velocity - current_velocity;

    Eigen::Vector3d cartesian_force = stiffness_ * position_error + damping_ * velocity_error;
    JointVector task_torque = position_jacobian.transpose() * cartesian_force;
    return task_torque;
}

}// namespace