#include "experiments/cartesian_tracking_experiment.hpp"

#include <utility>

#include "math/so3.hpp"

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
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();

    const auto trajectory_reference = trajectory_.sample(simulation_time);
    const Eigen::Vector3d desired_position = trajectory_reference.position;
    const Eigen::Vector3d desired_velocity = trajectory_reference.velocity;

    const auto kinematics = robot_.evaluateKinematics(q);

    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const Eigen::Matrix4d transformation = kinematics.T_ee;
    const Eigen::Vector3d position = transformation.block<3, 1>(0, 3);
    const Eigen::Vector3d velocity = position_jacobian * dq;
    const Eigen::Matrix3d orientation = transformation.block<3, 3>(0, 0);
    const Eigen::Vector3d angular_velocity = angular_jacobian * dq;

    robot_.setTorque(
        controller_.computeTaskTorque(
            desired_position, desired_velocity,
            position, velocity,
            desired_orientation_, desired_angular_velocity_,
            orientation, angular_velocity,
            position_jacobian, angular_jacobian
        )
        + robot_.biasCompensation()
    );
}

void CartesianTrackingExperiment::onFrame(double simulation_time)
{
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();

    const Eigen::Vector3d desired_position = trajectory_.sample(simulation_time).position;

    const auto kinematics = robot_.evaluateKinematics(q);
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const Eigen::Matrix4d transformation = kinematics.T_ee;
    const Eigen::Vector3d actual_position = transformation.block<3, 1>(0, 3);
    const Eigen::Matrix3d actual_orientation = transformation.block<3, 3>(0, 0);

    const Eigen::Vector3d actual_angular_velocity = angular_jacobian * dq;

    const Eigen::Vector3d orientation_error = math::so3::vee(
        0.5 * (desired_orientation_ * actual_orientation.transpose()
        - actual_orientation * desired_orientation_.transpose()));

    position_log_
        << simulation_time << ","
        << desired_position(0) << ","
        << desired_position(1) << ","
        << desired_position(2) << ","
        << actual_position(0) << ","
        << actual_position(1) << ","
        << actual_position(2)
        << "\n";

    orientation_log_
        << simulation_time << ","
        << orientation_error(0) << ","
        << orientation_error(1) << ","
        << orientation_error(2) << ","
        << orientation_error.norm() << ","
        << desired_angular_velocity_(0) << ","
        << desired_angular_velocity_(1) << ","
        << desired_angular_velocity_(2) << ","
        << actual_angular_velocity(0) << ","
        << actual_angular_velocity(1) << ","
        << actual_angular_velocity(2)
        << "\n";
}

void CartesianTrackingExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}

}  // namespace experiments
