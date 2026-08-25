#include "experiments/qp_experiment.hpp"

#include <utility>

#include "diagnostics/jacobian_diagnostics.hpp"
#include "kinematics/nullspace.hpp"
#include "math/so3.hpp"
#include "objectives/joint_objectives.hpp"
namespace experiments {

QpExperiment::QpExperiment(
    fr3::Fr3Mujoco& robot,
    QpExperimentConfig config
)
    : robot_(robot),
      config_(std::move(config)),
      controller_(
          config_.position_kp.asDiagonal().toDenseMatrix(),
          config_.position_kd.asDiagonal().toDenseMatrix(),
          config_.orientation_kp.asDiagonal().toDenseMatrix(),
          config_.orientation_kd.asDiagonal().toDenseMatrix(),
          config_.position_task_weight,
          config_.orientation_task_weight,
          robot_.jointLimits(),
          config_.centering_gain,
          config_.nullspace_damping
      ),
      trajectory_(
          makeHomeCenteredEllipse(
              robot_,
              config_.home_configuration,
              config_.angular_frequency,
              config_.ellipse_axes_length,
              config_.ellipse_shift_distances,
              config_.ellipse_rotation_degrees)),
      overlay_(trajectory_)
{
}

void QpExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        robot_.q()
    ).T_ee.block<3, 3>(0, 0);
    openFreshLog(log_file_, config_.log_path);
    writeLogHeader();
}

void QpExperiment::writeLogHeader()
{
    log_file_ << "time";
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file_ << ",T_" << row << column;
        }
    }
    for (Eigen::Index index = 0;
         index < config_.home_configuration.size();
         ++index) {
        log_file_ << ",current_q" << index + 1;
    }
    for (Eigen::Index index = 0;
         index < config_.home_configuration.size();
         ++index) {
        log_file_ << ",current_dq" << index + 1;
    }
    for (Eigen::Index index = 0;
         index < config_.home_configuration.size();
         ++index) {
        log_file_ << ",current_ddq" << index + 1;
    }
    for (int index = 0; index < 3; ++index) {
        log_file_ << ",cartesian_target" << index + 1;
    }
    log_file_ << ",orientation_error_x"
              << ",orientation_error_y"
              << ",orientation_error_z"
              << ",orientation_error_norm";
    for (Eigen::Index index = 0;
         index < config_.home_configuration.size();
         ++index) {
        log_file_ << ",joint_acceleration" << index + 1;
    }
    for (Eigen::Index index = 0;
         index < config_.home_configuration.size();
         ++index) {
        log_file_ << ",torque" << index + 1;
    }
    log_file_ << ",solver_succeeded";

    // Jacobian Analysis
    log_file_ << ",min_singular_value" << ",max_singular_value"
            << ",condition_number" << ",manipulability\n";
}

void QpExperiment::onControlStep(double simulation_time)
{
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();

    const auto trajectory_reference = trajectory_.sample(simulation_time);
    const Eigen::Vector3d desired_position = trajectory_reference.position;
    const Eigen::Vector3d desired_velocity = trajectory_reference.velocity;
    const Eigen::Vector3d desired_acceleration = trajectory_reference.acceleration;

    const auto kinematics = robot_.evaluateKinematics(q, dq);

    const Eigen::Matrix4d transformation = kinematics.T_ee;
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian_dot =
        kinematics.cartesian_jacobian_dot.value();

    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const double regularization = 0.1;

    const Eigen::Vector3d position = transformation.block<3, 1>(0, 3);
    const Eigen::Vector3d velocity = position_jacobian * dq;
    const Eigen::Matrix3d orientation = transformation.block<3, 3>(0, 0);
    const Eigen::Vector3d angular_velocity = angular_jacobian * dq;

    const Eigen::MatrixXd mass_matrix = robot_.massMatrix();
    const Eigen::VectorXd bias_torque = robot_.biasCompensation();

    latest_control_result_ =
        controller_.computeTaskTorque(
            desired_position, desired_velocity, desired_acceleration,
            desired_orientation_,
            Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
            position, velocity,
            orientation, angular_velocity,
            q, dq,
            cartesian_jacobian,
            cartesian_jacobian_dot,
            mass_matrix,
            bias_torque,
            robot_.timeStep(),
            regularization);

    robot_.setTorque(latest_control_result_.torque);
}

void QpExperiment::onFrame(double simulation_time)
{
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();
    const Eigen::VectorXd ddq = robot_.ddq();

    const auto kinematics =robot_.evaluateKinematics(q);

    const Eigen::Vector3d cartesian_target = trajectory_.sample(simulation_time).position;
    const Eigen::Matrix3d orientation =
        kinematics.T_ee.block<3, 3>(0, 0);
    const Eigen::Vector3d orientation_error = math::so3::vee(
        0.5 * (desired_orientation_ * orientation.transpose()
            - orientation * desired_orientation_.transpose())
    );

    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const diagnostics::JacobianDiagnostics jacobian_diagnostics =
        diagnostics::analyzeJacobian(cartesian_jacobian,
                    config_.moore_penrose_relative_tolerance);

    log_file_ << simulation_time;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file_ << "," << kinematics.T_ee(row, column);
        }
    }
    for (Eigen::Index index = 0; index < q.size(); ++index) {
        log_file_ << "," << q(index);
    }
    for (Eigen::Index index = 0; index < dq.size(); ++index) {
        log_file_ << "," << dq(index);
    }
    for (Eigen::Index index = 0; index < ddq.size(); ++index) {
        log_file_ << "," << ddq(index);
    }
    for (int index = 0; index < 3; ++index) {
        log_file_ << "," << cartesian_target(index);
    }
    for (int index = 0; index < 3; ++index) {
        log_file_ << "," << orientation_error(index);
    }
    log_file_ << "," << orientation_error.norm();
    for (Eigen::Index index = 0;
         index < latest_control_result_.joint_acceleration.size();
         ++index) {
        log_file_ << "," << latest_control_result_.joint_acceleration(index);
    }
    for (Eigen::Index index = 0;
         index < latest_control_result_.torque.size();
         ++index) {
        log_file_ << "," << latest_control_result_.torque(index);
    }
    log_file_ << "," << latest_control_result_.solver_succeeded;

    log_file_ << "," << jacobian_diagnostics.min_singular_value;
    log_file_ << "," << jacobian_diagnostics.max_singular_value;
    log_file_ << "," << jacobian_diagnostics.condition_number;
    log_file_ << "," << jacobian_diagnostics.manipulability << "\n";
}

void QpExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}


}  // namespace experiments
