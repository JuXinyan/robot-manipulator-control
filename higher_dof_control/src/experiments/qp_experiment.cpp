#include "experiments/qp_experiment.hpp"

#include <utility>

#include "robot/robot_state.hpp"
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
      overlay_(trajectory_),
      log_(
          config_.log_path,
          config_.log_mode,
          robot_.jointLimits()
      )
{
}

void QpExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        robot_.q()
    ).T_ee.block<3, 3>(0, 0);
    log_.start();

    const robot::JointLimits joint_limits = robot_.jointLimits();
    ExperimentMetadata metadata = makeCommonExperimentMetadata(
        config_,
        joint_limits,
        desired_orientation_,
        "Constrained inverse-dynamics QP",
        robot_.timeStep()
    );
    metadata.insert(metadata.end(), {
        {"controller_type", "inverse_dynamics_qp"},
        {"solver_time_scope", "osqp_solve_only"},
        {"position_kp", metadataValue(config_.position_kp)},
        {"position_kd", metadataValue(config_.position_kd)},
        {"orientation_kp", metadataValue(config_.orientation_kp)},
        {"orientation_kd", metadataValue(config_.orientation_kd)},
        {"position_task_weight", metadataValue(config_.position_task_weight)},
        {"orientation_task_weight", metadataValue(config_.orientation_task_weight)},
        {"centering_gain", metadataValue(config_.centering_gain)},
        {"nullspace_damping", metadataValue(config_.nullspace_damping)},
        {"joint_acceleration_weight", metadataValue(config_.joint_acceleration_weight)}
    });
    writeExperimentMetadata(config_.log_path, metadata);
}

void QpExperiment::onControlStep(double simulation_time)
{
    const robot::JointState joint_state{robot_.q(), robot_.dq()};

    auto reference = trajectory_.sample(simulation_time);
    reference.orientation = desired_orientation_;

    const auto kinematics = robot_.evaluateKinematics(
        joint_state.position,
        joint_state.velocity
    );

    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian_dot =
        kinematics.cartesian_jacobian_dot.value();

    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        cartesian_jacobian,
        joint_state.velocity
    );

    const Eigen::MatrixXd mass_matrix = robot_.massMatrix();
    const Eigen::VectorXd bias_torque = robot_.biasCompensation();

    latest_control_result_ =
        controller_.computeControl(
            reference,
            cartesian_state,
            joint_state,
            cartesian_jacobian,
            cartesian_jacobian_dot,
            mass_matrix,
            bias_torque,
            robot_.timeStep(),
            config_.joint_acceleration_weight);

    robot_.setTorque(latest_control_result_.torque);

    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, cartesian_state);
    log_.beginControlStep(
        simulation_time,
        joint_state,
        latest_control_result_.torque,
        latest_control_result_.joint_acceleration,
        latest_control_result_.solve_time_us,
        latest_control_result_.solver_succeeded ? 1.0 : 0.0,
        error.position.norm(),
        error.orientation.norm()
    );
}

void QpExperiment::onPhysicsStepCompleted(double)
{
    log_.completePhysicsStep(
        robot_.ddq(),
        robot_.actuatorTorque()
    );
}

void QpExperiment::onFrame(double)
{
}

void QpExperiment::onFinish()
{
    log_.finish();
}

void QpExperiment::drawOverlay(mjvScene* scene)
{
    overlay_.draw(scene);
}


}  // namespace experiments
