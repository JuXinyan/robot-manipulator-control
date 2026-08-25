#include "controllers/cartesian_controller.hpp"

#include <cmath>
#include <stdexcept>

#include "tasks/cartesian_task.hpp"

namespace controllers{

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
    const trajectory::CartesianReference& reference,
    const robot::CartesianState& state,
    const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& position_jacobian,
    const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& angular_jacobian
)const {
    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, state);

    Eigen::Vector3d cartesian_force = stiffness_ * error.position
                                      + damping_ * error.linear_velocity;
    Eigen::VectorXd task_torque = position_task_weight_
        * position_jacobian.transpose() * cartesian_force;

    Eigen::Vector3d cartesian_moment = orientation_stiffness_ * error.orientation
                                        + orientation_damping_ * error.angular_velocity;
    task_torque += orientation_task_weight_
        * angular_jacobian.transpose() * cartesian_moment;

    return task_torque;
}

}// namespace
