#include "controllers/cartesian_controller.hpp"

#include <cmath>
#include <stdexcept>

#include "math/so3.hpp"

namespace controllers{

CartesianPositionController::CartesianPositionController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping
    )
    : stiffness_(stiffness),
      damping_(damping){
    }

Eigen::VectorXd CartesianPositionController::computeTaskTorque(
    const Eigen::Vector3d& desired_position,
    const Eigen::Vector3d& desired_velocity,
    const Eigen::Vector3d& current_position,
    const Eigen::Vector3d& current_velocity,
    const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& position_jacobian
) const{
    Eigen::Vector3d position_error = desired_position - current_position;
    Eigen::Vector3d velocity_error = desired_velocity - current_velocity;

    Eigen::Vector3d cartesian_force = stiffness_ * position_error + damping_ * velocity_error;
    Eigen::VectorXd task_torque = position_jacobian.transpose() * cartesian_force;
    return task_torque;
}


CartesianController::CartesianController(
    const Eigen::Matrix3d& stiffness,
    const Eigen::Matrix3d& damping,
    const Eigen::Matrix3d& orientation_stiffness,
    const Eigen::Matrix3d& orientation_damping,
    double position_task_weight,
    double orientation_task_weight
    )
    : stiffness_(stiffness),
      damping_(damping),
      orientation_stiffness_(orientation_stiffness),
      orientation_damping_(orientation_damping),
      position_task_weight_(position_task_weight),
      orientation_task_weight_(orientation_task_weight){

        if (!std::isfinite(position_task_weight_) ||
            !std::isfinite(orientation_task_weight_) ||
            position_task_weight_ <= 0.0 ||
            orientation_task_weight_ <= 0.0) {
            throw std::invalid_argument(
                "Cartesian task weights must be finite and positive."
            );
        }

      }

Eigen::VectorXd CartesianController::computeTaskTorque(
    const Eigen::Vector3d& desired_position,
    const Eigen::Vector3d& desired_velocity,
    const Eigen::Vector3d& current_position,
    const Eigen::Vector3d& current_velocity,

    const Eigen::Matrix3d& desired_orientation,
    const Eigen::Vector3d& desired_angular_velocity,
    const Eigen::Matrix3d& current_orientation,
    const Eigen::Vector3d& current_angular_velocity,

    const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& position_jacobian,
    const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& angular_jacobian
)const {
    Eigen::Vector3d position_error = desired_position - current_position;
    Eigen::Vector3d velocity_error = desired_velocity - current_velocity;

    Eigen::Vector3d cartesian_force = stiffness_ * position_error + damping_ * velocity_error;
    Eigen::VectorXd task_torque = position_task_weight_
        * position_jacobian.transpose() * cartesian_force;

    Eigen::Vector3d orientation_error = 
        math::so3::vee(0.5 *(desired_orientation * current_orientation.transpose() -
            current_orientation * desired_orientation.transpose()));
    Eigen::Vector3d angular_velocity_error = 
        desired_angular_velocity - current_angular_velocity;

    Eigen::Vector3d cartesian_moment = orientation_stiffness_ * orientation_error 
                                        + orientation_damping_ * angular_velocity_error;
    task_torque += orientation_task_weight_
        * angular_jacobian.transpose() * cartesian_moment;

    return task_torque;
}

}// namespace
