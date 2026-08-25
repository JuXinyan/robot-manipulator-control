#include "experiments/redundancy_experiment.hpp"

#include <limits>
#include <utility>

#include "kinematics/nullspace.hpp"
#include "objectives/joint_objectives.hpp"
#include "robot/robot_state.hpp"

namespace experiments {

namespace {

const char* controllerName(const RedundancyMode mode)
{
    switch (mode) {
    case RedundancyMode::Disabled:
        return "Cartesian impedance";
    case RedundancyMode::MoorePenrose:
        return "Cartesian impedance + Moore-Penrose nullspace";
    case RedundancyMode::DampedLeastSquares:
        return "Cartesian impedance + damped nullspace";
    }
    throw std::invalid_argument("Unsupported redundancy mode.");
}

const char* redundancyModeName(const RedundancyMode mode)
{
    switch (mode) {
    case RedundancyMode::Disabled:
        return "Disabled";
    case RedundancyMode::MoorePenrose:
        return "MoorePenrose";
    case RedundancyMode::DampedLeastSquares:
        return "DampedLeastSquares";
    }
    throw std::invalid_argument("Unsupported redundancy mode.");
}

}  // namespace

RedundancyExperiment::RedundancyExperiment(
    fr3::Fr3Mujoco& robot,
    RedundancyExperimentConfig config
)
    : robot_(robot),
      config_(std::move(config)),
      joint_limits_(robot_.jointLimits()),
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
      log_(
          config_.log_path,
          config_.log_mode,
          joint_limits_
      ){
}

void RedundancyExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        robot_.q()
    ).T_ee.block<3, 3>(0, 0);
    log_.start();

    ExperimentMetadata metadata = makeCommonExperimentMetadata(
        config_,
        joint_limits_,
        desired_orientation_,
        controllerName(config_.redundancy_mode),
        robot_.timeStep()
    );
    metadata.insert(metadata.end(), {
        {"controller_type", "cartesian_impedance"},
        {"redundancy_mode", redundancyModeName(config_.redundancy_mode)},
        {"position_kp", metadataValue(config_.position_kp)},
        {"position_kd", metadataValue(config_.position_kd)},
        {"orientation_kp", metadataValue(config_.orientation_kp)},
        {"orientation_kd", metadataValue(config_.orientation_kd)},
        {"position_task_weight", metadataValue(config_.position_task_weight)},
        {"orientation_task_weight", metadataValue(config_.orientation_task_weight)},
        {"centering_gain", metadataValue(config_.centering_gain)},
        {"nullspace_damping", metadataValue(config_.nullspace_damping)},
        {"relative_tolerance", metadataValue(config_.jacobian_relative_tolerance)},
        {"damping_factor", metadataValue(config_.damped_least_squares_damping_factor)}
    });
    writeExperimentMetadata(config_.log_path, metadata);
}

void RedundancyExperiment::onControlStep(double simulation_time)
{
    const robot::JointState joint_state{robot_.q(), robot_.dq()};
    const Eigen::VectorXd& q = joint_state.position;
    const Eigen::VectorXd& dq = joint_state.velocity;

    auto reference = trajectory_.sample(simulation_time);
    reference.orientation = desired_orientation_;

    const auto kinematics = robot_.evaluateKinematics(q);

    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    // Cartesian Jacobian rows are ordered as [angular; linear].
    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();

    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        cartesian_jacobian,
        joint_state.velocity
    );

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
                                config_.jacobian_relative_tolerance);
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

    const Eigen::VectorXd commanded_torque = controller_.computeTaskTorque(
            reference, cartesian_state,
            position_jacobian, angular_jacobian)
        + nullspace_torque
        + robot_.biasCompensation();
    robot_.setTorque(commanded_torque);

    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, cartesian_state);
    log_.beginControlStep(
        simulation_time,
        joint_state,
        commanded_torque,
        unavailableJointValues(joint_state.position.size()),
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        error.position.norm(),
        error.orientation.norm()
    );
}

void RedundancyExperiment::onPhysicsStepCompleted(double)
{
    log_.completePhysicsStep(
        robot_.ddq(),
        robot_.actuatorTorque()
    );
}

void RedundancyExperiment::onFrame(double)
{
}

void RedundancyExperiment::onFinish()
{
    log_.finish();
}

void RedundancyExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}

}  // namespace experiments
