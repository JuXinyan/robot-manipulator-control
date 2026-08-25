#include "experiments/redundancy_experiment.hpp"

#include <utility>

#include "kinematics/nullspace.hpp"
#include "math/so3.hpp"
#include "objectives/joint_objectives.hpp"
#include "diagnostics/jacobian_diagnostics.hpp"

namespace experiments {

RedundancyExperiment::RedundancyExperiment(
    fr3::Fr3Mujoco& robot,
    RedundancyExperimentConfig config
)
    : robot_(robot),
      config_(std::move(config)),
      controller_(
          config_.position_kp.asDiagonal(),
          config_.position_kd.asDiagonal(),
          config_.orientation_kp.asDiagonal(),
          config_.orientation_kd.asDiagonal(),
          config_.position_task_weight,
          config_.orientation_task_weight),
      trajectory_(
          makeHomeCenteredEllipse(
              robot_,
              config_.home_configuration,
              config_.angular_frequency,
              config_.ellipse_axes_length,
              config_.ellipse_shift_distances,
              config_.ellipse_rotation_degrees)),
      overlay_(trajectory_),
      joint_limits_(robot_.jointLimits()){
}

void RedundancyExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        robot_.q()
    ).T_ee.block<3, 3>(0, 0);
    openFreshLog(log_file_, config_.log_path);
    writeLogHeader();
}

void RedundancyExperiment::writeLogHeader()
{
    switch (config_.redundancy_mode) {
    case experiments::RedundancyMode::Disabled:
        log_file_ << "# redundancy_mode=Disabled\n";
        break;

    case experiments::RedundancyMode::MoorePenrose:
        log_file_ << "# redundancy_mode=MoorePenrose\n";
        log_file_ << "# relative_tolerance="
                  << config_.moore_penrose_relative_tolerance << '\n';
        break;

    case experiments::RedundancyMode::DampedLeastSquares:
        log_file_ << "# redundancy_mode=DampedLeastSquares\n";
        log_file_ << "# damping_factor="
                  << config_.damped_least_squares_damping_factor << '\n';
        break;
    }

    log_file_ << "time";
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file_ << ",T_" << row << column;
        }
    }
    for (Eigen::Index index = 0;
         index < joint_limits_.position.lower.size();
         ++index) {
        log_file_ << ",current_q" << index + 1;
    }
    for (Eigen::Index index = 0;
         index < joint_limits_.position.lower.size();
         ++index) {
        log_file_ << ",current_dq" << index + 1;
    }
    for (Eigen::Index index = 0;
         index < joint_limits_.position.lower.size();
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
    log_file_ << ",centering_cost";
    
    // Jacobian Analysis
    log_file_ << ",min_singular_value" << ",max_singular_value"
            << ",condition_number" << ",manipulability\n";
}

void RedundancyExperiment::onControlStep(double simulation_time)
{
    const Eigen::VectorXd q = robot_.q();
    const Eigen::VectorXd dq = robot_.dq();

    const auto trajectory_reference = trajectory_.sample(simulation_time);
    const Eigen::Vector3d desired_position = trajectory_reference.position;
    const Eigen::Vector3d desired_velocity = trajectory_reference.velocity;

    const auto kinematics = robot_.evaluateKinematics(q);

    const Eigen::Matrix4d transformation = kinematics.T_ee;
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    // Cartesian Jacobian rows are ordered as [angular; linear].
    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const Eigen::Vector3d position = transformation.block<3, 1>(0, 3);
    const Eigen::Vector3d velocity = position_jacobian * dq;
    const Eigen::Matrix3d orientation = transformation.block<3, 3>(0, 0);
    const Eigen::Vector3d angular_velocity = angular_jacobian * dq;

    Eigen::VectorXd nullspace_torque = Eigen::VectorXd::Zero(q.size());
    Eigen::MatrixXd null_space_projector;

    switch (config_.redundancy_mode){
        case experiments::RedundancyMode::Disabled:
            break;

        case experiments::RedundancyMode::MoorePenrose:
        case experiments::RedundancyMode::DampedLeastSquares:{
            const Eigen::VectorXd gradient =
                objectives::jointCenteringCostGradient(
                    q,
                    joint_limits_.position.lower,
                    joint_limits_.position.upper
                );
            if (config_.redundancy_mode == experiments::RedundancyMode::MoorePenrose) {
                null_space_projector = kinematics::nullSpaceProjector(
                                cartesian_jacobian,
                                config_.moore_penrose_relative_tolerance);
            }
            else {
                null_space_projector = kinematics::dampedNullSpaceProjector(
                                cartesian_jacobian,
                                config_.damped_least_squares_damping_factor);
            }
            const Eigen::VectorXd secondary_torque =
                -config_.centering_gain * gradient
                - config_.nullspace_damping * dq;
            nullspace_torque = null_space_projector.transpose() * secondary_torque;

            break;
        }
    }

    robot_.setTorque(controller_.computeTaskTorque(
            desired_position, desired_velocity,
            position, velocity,
            desired_orientation_, Eigen::Vector3d::Zero(),
            orientation, angular_velocity,
            position_jacobian, angular_jacobian)
        + nullspace_torque
        + robot_.biasCompensation()
    );
}

void RedundancyExperiment::onFrame(double simulation_time)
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

    const double centering_cost =
        objectives::jointCenteringCost(
            q,
            joint_limits_.position.lower,
            joint_limits_.position.upper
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
    log_file_ << "," << centering_cost;

    log_file_ << "," << jacobian_diagnostics.min_singular_value;
    log_file_ << "," << jacobian_diagnostics.max_singular_value;
    log_file_ << "," << jacobian_diagnostics.condition_number;
    log_file_ << "," << jacobian_diagnostics.manipulability << "\n";
}

void RedundancyExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}

}  // namespace experiments
