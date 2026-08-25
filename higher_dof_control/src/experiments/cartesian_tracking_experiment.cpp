#include "experiments/cartesian_tracking_experiment.hpp"

#include <utility>

#include "robot/robot_state.hpp"
#include "tasks/cartesian_task.hpp"

namespace experiments {

CartesianTrackingExperiment::CartesianTrackingExperiment(
    fr3::Fr3Mujoco& robot,
    CartesianTrackingConfig config
)
    : robot_(robot),
      config_(std::move(config)),
      controller_(
          config_.position_kp.asDiagonal(), config_.position_kd.asDiagonal(),
          config_.orientation_kp.asDiagonal(), config_.orientation_kd.asDiagonal()),
      trajectory_(
          makeHomeCenteredEllipse(robot_,
              config_.home_configuration,
              config_.angular_frequency,
              config_.ellipse_axes_length,
              config_.ellipse_shift_distances,
              config_.ellipse_rotation_degrees)),
      overlay_(trajectory_),
      desired_orientation_(
          robot_.evaluateKinematics(
            config_.home_configuration
        ).T_ee.block<3, 3>(0, 0))
{
}

void CartesianTrackingExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);

    openFreshLog(position_log_, config_.position_log_path);
    openFreshLog(orientation_log_, config_.orientation_log_path);

    position_log_ << "time," << "desired_x,desired_y,desired_z," << "actual_x,actual_y,actual_z\n";
    orientation_log_ << "time," << "e_R_x,e_R_y,e_R_z," << "e_R_norm,"
        << "desired_wx,desired_wy,desired_wz," << "actual_wx,actual_wy,actual_wz\n";
}

void CartesianTrackingExperiment::onControlStep(
    double simulation_time
)
{
    const robot::JointState joint_state{robot_.q(), robot_.dq()};

    auto reference = trajectory_.sample(simulation_time);
    reference.orientation = desired_orientation_;
    reference.angular_velocity = desired_angular_velocity_;

    const auto kinematics = robot_.evaluateKinematics(joint_state.position);

    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        cartesian_jacobian,
        joint_state.velocity
    );

    robot_.setTorque(
        controller_.computeTaskTorque(
            reference, cartesian_state,
            position_jacobian, angular_jacobian
        )
        + robot_.biasCompensation()
    );
}

void CartesianTrackingExperiment::onFrame(double simulation_time)
{
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();

    auto reference = trajectory_.sample(simulation_time);
    reference.orientation = desired_orientation_;
    reference.angular_velocity = desired_angular_velocity_;

    const auto kinematics = robot_.evaluateKinematics(q);
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;

    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        cartesian_jacobian,
        dq
    );
    const tasks::CartesianError task_error =
        tasks::computeCartesianError(reference, cartesian_state);

    position_log_
        << simulation_time << ","
        << reference.position(0) << ","
        << reference.position(1) << ","
        << reference.position(2) << ","
        << cartesian_state.position(0) << ","
        << cartesian_state.position(1) << ","
        << cartesian_state.position(2)
        << "\n";

    orientation_log_
        << simulation_time << ","
        << task_error.orientation(0) << ","
        << task_error.orientation(1) << ","
        << task_error.orientation(2) << ","
        << task_error.orientation.norm() << ","
        << reference.angular_velocity(0) << ","
        << reference.angular_velocity(1) << ","
        << reference.angular_velocity(2) << ","
        << cartesian_state.angular_velocity(0) << ","
        << cartesian_state.angular_velocity(1) << ","
        << cartesian_state.angular_velocity(2)
        << "\n";
}

void CartesianTrackingExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}

}  // namespace experiments
