#include "experiments/cartesian_pd_tuning_experiment.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <Eigen/Geometry>

#include "robot/robot_state.hpp"
#include "tasks/cartesian_task.hpp"

namespace experiments {

namespace {

CartesianPdTuningConfig validateConfig(
    CartesianPdTuningConfig config
)
{
    const bool valid_position_gains =
        config.position_kp.allFinite() &&
        config.position_kd.allFinite() &&
        (config.position_kp.array() > 0.0).all() &&
        (config.position_kd.array() >= 0.0).all();
    const bool valid_orientation_gains =
        config.orientation_kp.allFinite() &&
        config.orientation_kd.allFinite() &&
        (config.orientation_kp.array() > 0.0).all() &&
        (config.orientation_kd.array() >= 0.0).all();
    if (!valid_position_gains || !valid_orientation_gains) {
        throw std::invalid_argument(
            "Cartesian PD gains must be finite with positive Kp and non-negative Kd."
        );
    }
    if (
        !std::isfinite(config.position_task_weight) ||
        !std::isfinite(config.orientation_task_weight) ||
        config.position_task_weight <= 0.0 ||
        config.orientation_task_weight <= 0.0
    ) {
        throw std::invalid_argument(
            "Cartesian task weights must be finite and positive."
        );
    }
    if (
        !std::isfinite(config.cycle_period) ||
        config.cycle_period <= 0.0 ||
        !std::isfinite(config.simulation_duration) ||
        config.simulation_duration <= 0.0
    ) {
        throw std::invalid_argument(
            "Cycle period and simulation duration must be finite and positive."
        );
    }
    if (
        !std::isfinite(config.orientation_amplitude) ||
        !std::isfinite(config.orientation_cycle_period) ||
        !config.orientation_axis.allFinite() ||
        config.orientation_amplitude < 0.0 ||
        config.orientation_cycle_period <= 0.0 ||
        config.orientation_axis.isZero()
    ) {
        throw std::invalid_argument(
            "Orientation excitation must define a finite non-negative amplitude, positive period, and non-zero axis."
        );
    }
    config.orientation_axis.normalize();
    if (
        config.trajectory_type == CartesianPdTuningTrajectoryType::Linear &&
        (
            config.cycle_period <= 4.0 ||
            !config.linear_displacement.allFinite() ||
            config.linear_displacement.isZero()
        )
    ) {
        throw std::invalid_argument(
            "Linear tuning trajectory requires a period greater than four seconds and a finite non-zero displacement."
        );
    }
    if (
        !std::isfinite(config.maximum_position_error) ||
        !std::isfinite(config.torque_failure_scale) ||
        !std::isfinite(config.velocity_failure_scale) ||
        !std::isfinite(config.joint_limit_tolerance) ||
        config.maximum_position_error <= 0.0 ||
        config.torque_failure_scale <= 0.0 ||
        config.velocity_failure_scale <= 0.0 ||
        config.joint_limit_tolerance < 0.0
    ) {
        throw std::invalid_argument(
            "Tuning failure thresholds must be finite and positive."
        );
    }
    if (
        config.run_id.empty() ||
        config.scenario.empty() ||
        config.detailed_log_path.empty() ||
        config.summary_path.empty()
    ) {
        throw std::invalid_argument(
            "Tuning run identifiers and output paths must not be empty."
        );
    }

    if (config.trajectory_home_configuration.size() == 0) {
        config.trajectory_home_configuration = config.home_configuration;
    }
    if (
        config.trajectory_home_configuration.size() !=
            config.home_configuration.size() ||
        !config.trajectory_home_configuration.allFinite()
    ) {
        throw std::invalid_argument(
            "Trajectory home configuration must match the robot joint dimension."
        );
    }

    config.angular_frequency =
        2.0 * std::numbers::pi / config.cycle_period;
    return config;
}

trajectory::LinearOscillationTrajectory makeHomeStartedLine(
    const fr3::Fr3Mujoco& robot,
    const CartesianPdTuningConfig& config
)
{
    const Eigen::Vector3d start_position = robot.evaluateKinematics(
        config.trajectory_home_configuration
    ).T_ee.block<3, 1>(0, 3);
    return trajectory::LinearOscillationTrajectory(
        config.cycle_period,
        start_position,
        start_position + config.linear_displacement
    );
}

trajectory::HoldPoseTrajectory makeHomeHold(
    const fr3::Fr3Mujoco& robot,
    const CartesianPdTuningConfig& config
)
{
    const Eigen::Matrix4d home_pose = robot.evaluateKinematics(
        config.trajectory_home_configuration
    ).T_ee;
    return trajectory::HoldPoseTrajectory(
        home_pose.block<3, 1>(0, 3),
        home_pose.block<3, 3>(0, 0)
    );
}

CartesianPdTuningTrajectory makeTrajectory(
    fr3::Fr3Mujoco& robot,
    const CartesianPdTuningConfig& config
)
{
    switch (config.trajectory_type) {
        case CartesianPdTuningTrajectoryType::Ellipse:
            return makeHomeCenteredEllipse(
                robot,
                config.trajectory_home_configuration,
                config.angular_frequency,
                config.ellipse_axes_length,
                config.ellipse_shift_distances,
                config.ellipse_rotation_degrees
            );
        case CartesianPdTuningTrajectoryType::Linear:
            return makeHomeStartedLine(robot, config);
        case CartesianPdTuningTrajectoryType::Hold:
            return makeHomeHold(robot, config);
    }
    throw std::invalid_argument("Unknown tuning trajectory type.");
}

const char* trajectoryName(
    const CartesianPdTuningTrajectoryType trajectory_type
)
{
    switch (trajectory_type) {
        case CartesianPdTuningTrajectoryType::Ellipse:
            return "ellipse";
        case CartesianPdTuningTrajectoryType::Linear:
            return "linear";
        case CartesianPdTuningTrajectoryType::Hold:
            return "hold";
    }
    throw std::invalid_argument("Unknown tuning trajectory type.");
}

std::string csvText(const std::string& value)
{
    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (const char character : value) {
        if (character == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(character);
    }
    escaped.push_back('"');
    return escaped;
}

std::filesystem::path signalLogPath(
    const std::filesystem::path& detailed_log_path
)
{
    return detailed_log_path.parent_path() /
        (detailed_log_path.stem().string() + "_signals.csv");
}

void writeVector3(
    std::ostream& output,
    const Eigen::Vector3d& values
)
{
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << values(index);
    }
}

void writeJointVector(
    std::ostream& output,
    const Eigen::VectorXd& values
)
{
    for (Eigen::Index index = 0; index < values.size(); ++index) {
        output << ',' << values(index);
    }
}

}  // namespace

CartesianPdTuningExperiment::CartesianPdTuningExperiment(
    fr3::Fr3Mujoco& robot,
    CartesianPdTuningConfig config
)
    : robot_(robot),
      config_(validateConfig(std::move(config))),
      joint_limits_(robot_.jointLimits()),
      controller_(
          config_.position_kp.asDiagonal(),
          config_.position_kd.asDiagonal(),
          config_.orientation_kp.asDiagonal(),
          config_.orientation_kd.asDiagonal(),
          config_.position_task_weight,
          config_.orientation_task_weight
      ),
      trajectory_(makeTrajectory(robot_, config_)),
      log_(
          config_.detailed_log_path,
          config_.log_mode,
          joint_limits_
      )
{
}

void CartesianPdTuningExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        config_.trajectory_home_configuration
    ).T_ee.block<3, 3>(0, 0);

    metrics_ = Metrics{};
    signal_samples_.clear();
    if (config_.log_mode == ExperimentLogMode::Analysis) {
        signal_samples_.reserve(16384);
    }
    log_step_pending_ = false;
    failed_ = false;
    finalized_ = false;
    failure_reason_.clear();
    log_.start();

    ExperimentMetadata metadata = makeCommonExperimentMetadata(
        config_,
        joint_limits_,
        desired_orientation_,
        "Cartesian PD tuning",
        robot_.timeStep()
    );
    if (
        config_.trajectory_type ==
        CartesianPdTuningTrajectoryType::Linear
    ) {
        std::erase_if(metadata, [](const auto& entry) {
            return entry.first == "trajectory_type" ||
                   entry.first == "trajectory_angular_frequency_rad_s" ||
                   entry.first == "ellipse_axes_length_m" ||
                   entry.first == "ellipse_shift_distances_m" ||
                   entry.first == "ellipse_rotation_degrees";
        });
        metadata.insert(metadata.end(), {
            {"trajectory_type", "home_started_linear_oscillation"},
            {"linear_cycle_period_s", metadataValue(config_.cycle_period)},
            {"linear_displacement_m", metadataValue(config_.linear_displacement)}
        });
    } else if (
        config_.trajectory_type ==
        CartesianPdTuningTrajectoryType::Hold
    ) {
        std::erase_if(metadata, [](const auto& entry) {
            return entry.first == "trajectory_type" ||
                   entry.first == "trajectory_angular_frequency_rad_s" ||
                   entry.first == "ellipse_axes_length_m" ||
                   entry.first == "ellipse_shift_distances_m" ||
                   entry.first == "ellipse_rotation_degrees";
        });
        metadata.emplace_back("trajectory_type", "home_hold_pose");
    }
    metadata.insert(metadata.end(), {
        {"controller_type", "cartesian_impedance"},
        {"tuning_stage", config_.orientation_excitation
            ? "orientation_pd"
            : "position_pd"},
        {"run_id", config_.run_id},
        {"scenario", config_.scenario},
        {"initial_home_configuration", metadataValue(
            config_.home_configuration
        )},
        {"trajectory_home_configuration", metadataValue(
            config_.trajectory_home_configuration
        )},
        {"cycle_period_s", metadataValue(config_.cycle_period)},
        {"simulation_duration_s", metadataValue(config_.simulation_duration)},
        {"position_kp", metadataValue(config_.position_kp)},
        {"position_kd", metadataValue(config_.position_kd)},
        {"orientation_kp", metadataValue(config_.orientation_kp)},
        {"orientation_kd", metadataValue(config_.orientation_kd)},
        {"position_task_weight", metadataValue(
            config_.position_task_weight
        )},
        {"orientation_task_weight", metadataValue(
            config_.orientation_task_weight
        )},
        {"orientation_excitation", config_.orientation_excitation
            ? "enabled"
            : "disabled"},
        {"orientation_amplitude_rad", metadataValue(
            config_.orientation_amplitude
        )},
        {"orientation_cycle_period_s", metadataValue(
            config_.orientation_cycle_period
        )},
        {"orientation_axis_world", metadataValue(
            config_.orientation_axis
        )},
        {"control_law", "unconstrained_cartesian_impedance_plus_bias"},
        {"solver", "none"},
        {"torque_constraint", "none_in_controller"},
        {"commanded_torque_timing", "pre_actuator_clamp"},
        {"actual_actuator_torque_timing", "post_mj_step2"}
    });
    if (config_.log_mode == ExperimentLogMode::Analysis) {
        metadata.emplace_back(
            "trajectory_signal_log",
            signalLogPath(config_.detailed_log_path).string()
        );
    }
    writeExperimentMetadata(config_.detailed_log_path, metadata);
}

trajectory::CartesianReference
CartesianPdTuningExperiment::sampleTrajectory(
    const double simulation_time
) const
{
    return std::visit([simulation_time](const auto& trajectory) {
        return trajectory.sample(simulation_time);
    }, trajectory_);
}

void CartesianPdTuningExperiment::applyOrientationReference(
    trajectory::CartesianReference& reference,
    const double simulation_time
) const
{
    reference.orientation = desired_orientation_;
    if (!config_.orientation_excitation) {
        return;
    }

    const double angular_frequency =
        2.0 * std::numbers::pi / config_.orientation_cycle_period;
    const double phase = angular_frequency * simulation_time;
    const double angle = 0.5 * config_.orientation_amplitude *
        (1.0 - std::cos(phase));
    const double angle_velocity =
        0.5 * config_.orientation_amplitude * angular_frequency *
        std::sin(phase);
    const double angle_acceleration =
        0.5 * config_.orientation_amplitude *
        angular_frequency * angular_frequency * std::cos(phase);

    reference.orientation = Eigen::AngleAxisd(
        angle,
        config_.orientation_axis
    ).toRotationMatrix() * desired_orientation_;
    reference.angular_velocity =
        angle_velocity * config_.orientation_axis;
    reference.angular_acceleration =
        angle_acceleration * config_.orientation_axis;
}

void CartesianPdTuningExperiment::onControlStep(
    const double simulation_time
)
{
    const robot::JointState joint_state{robot_.q(), robot_.dq()};
    if (
        !joint_state.position.allFinite() ||
        !joint_state.velocity.allFinite()
    ) {
        fail("non-finite joint state");
    }

    auto reference = sampleTrajectory(simulation_time);
    applyOrientationReference(reference, simulation_time);

    const auto kinematics = robot_.evaluateKinematics(
        joint_state.position
    );
    const Eigen::Matrix<double, 6, Eigen::Dynamic> cartesian_jacobian =
        kinematics.cartesian_jacobian;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> position_jacobian =
        cartesian_jacobian.bottomRows<3>();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> angular_jacobian =
        cartesian_jacobian.topRows<3>();
    const diagnostics::JacobianDiagnostics jacobian_diagnostics =
        diagnostics::analyzeJacobian(
            cartesian_jacobian,
            config_.jacobian_relative_tolerance
        );
    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        cartesian_jacobian,
        joint_state.velocity
    );
    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, cartesian_state);
    const Eigen::VectorXd task_torque = controller_.computeTaskTorque(
            reference,
            cartesian_state,
            position_jacobian,
            angular_jacobian
        );
    const Eigen::VectorXd bias_torque = robot_.biasCompensation();
    const Eigen::VectorXd commanded_torque = task_torque + bias_torque;

    if (
        !error.position.allFinite() ||
        !error.orientation.allFinite() ||
        !commanded_torque.allFinite()
    ) {
        fail("non-finite Cartesian error or commanded torque");
    }

    checkFailure(joint_state, error.position, commanded_torque);
    updateMetrics(
        reference,
        error,
        commanded_torque,
        joint_state.velocity,
        jacobian_diagnostics
    );
    if (config_.log_mode == ExperimentLogMode::Analysis) {
        signal_samples_.push_back({
            simulation_time,
            reference,
            cartesian_state.position,
            error.position,
            cartesian_state.angular_velocity,
            error.orientation,
            error.angular_velocity,
            jacobian_diagnostics,
            task_torque,
            bias_torque
        });
    }

    robot_.setTorque(commanded_torque);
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
    log_step_pending_ = true;
}

void CartesianPdTuningExperiment::updateMetrics(
    const trajectory::CartesianReference& reference,
    const tasks::CartesianError& error,
    const Eigen::VectorXd& commanded_torque,
    const Eigen::VectorXd& joint_velocity,
    const diagnostics::JacobianDiagnostics& jacobian_diagnostics
)
{
    ++metrics_.sample_count;
    metrics_.position_error_squared_sum +=
        error.position.array().square().matrix();
    metrics_.maximum_absolute_position_error =
        metrics_.maximum_absolute_position_error.cwiseMax(
            error.position.cwiseAbs()
        );
    metrics_.maximum_position_error_norm = std::max(
        metrics_.maximum_position_error_norm,
        error.position.norm()
    );
    metrics_.orientation_error_squared_sum +=
        error.orientation.squaredNorm();
    metrics_.maximum_orientation_error = std::max(
        metrics_.maximum_orientation_error,
        error.orientation.norm()
    );
    metrics_.angular_velocity_error_squared_sum +=
        error.angular_velocity.squaredNorm();
    metrics_.maximum_angular_velocity_error = std::max(
        metrics_.maximum_angular_velocity_error,
        error.angular_velocity.norm()
    );
    metrics_.commanded_torque_squared_sum += commanded_torque.squaredNorm();
    metrics_.maximum_absolute_commanded_torque = std::max(
        metrics_.maximum_absolute_commanded_torque,
        commanded_torque.cwiseAbs().maxCoeff()
    );
    for (Eigen::Index index = 0; index < commanded_torque.size(); ++index) {
        const double torque = commanded_torque(index);
        if (
            torque < joint_limits_.torque.lower(index) ||
            torque > joint_limits_.torque.upper(index)
        ) {
            ++metrics_.commanded_torque_violation_count;
        }
        const double torque_limit = torque >= 0.0
            ? joint_limits_.torque.upper(index)
            : std::abs(joint_limits_.torque.lower(index));
        const double utilization = std::abs(torque) / torque_limit;
        if (utilization > metrics_.peak_commanded_torque_utilization) {
            metrics_.peak_commanded_torque_utilization = utilization;
            metrics_.peak_commanded_torque_joint = index;
        }
    }
    if (metrics_.previous_commanded_torque.size() == commanded_torque.size()) {
        const Eigen::VectorXd torque_delta =
            commanded_torque - metrics_.previous_commanded_torque;
        metrics_.commanded_torque_delta_squared_sum +=
            torque_delta.squaredNorm();
        metrics_.maximum_commanded_torque_delta = std::max(
            metrics_.maximum_commanded_torque_delta,
            torque_delta.cwiseAbs().maxCoeff()
        );
        metrics_.commanded_torque_delta_count +=
            static_cast<std::size_t>(torque_delta.size());
    }
    metrics_.previous_commanded_torque = commanded_torque;
    metrics_.joint_velocity_squared_sum += joint_velocity.squaredNorm();
    metrics_.maximum_absolute_joint_velocity = std::max(
        metrics_.maximum_absolute_joint_velocity,
        joint_velocity.cwiseAbs().maxCoeff()
    );
    for (Eigen::Index index = 0; index < joint_velocity.size(); ++index) {
        const double velocity_limit = joint_velocity(index) >= 0.0
            ? joint_limits_.velocity.upper(index)
            : std::abs(joint_limits_.velocity.lower(index));
        metrics_.peak_joint_velocity_utilization = std::max(
            metrics_.peak_joint_velocity_utilization,
            std::abs(joint_velocity(index)) / velocity_limit
        );
    }
    metrics_.reference_velocity_squared_sum +=
        reference.linear_velocity.squaredNorm();
    metrics_.maximum_reference_velocity = std::max(
        metrics_.maximum_reference_velocity,
        reference.linear_velocity.norm()
    );
    metrics_.reference_acceleration_squared_sum +=
        reference.linear_acceleration.squaredNorm();
    metrics_.maximum_reference_acceleration = std::max(
        metrics_.maximum_reference_acceleration,
        reference.linear_acceleration.norm()
    );
    metrics_.minimum_jacobian_singular_value = std::min(
        metrics_.minimum_jacobian_singular_value,
        jacobian_diagnostics.min_singular_value
    );
    metrics_.maximum_jacobian_condition_number = std::max(
        metrics_.maximum_jacobian_condition_number,
        jacobian_diagnostics.condition_number
    );
}

void CartesianPdTuningExperiment::updatePhysicsMetrics(
    const Eigen::VectorXd& joint_acceleration,
    const Eigen::VectorXd& actual_actuator_torque
)
{
    metrics_.joint_acceleration_squared_sum +=
        joint_acceleration.squaredNorm();
    metrics_.maximum_absolute_joint_acceleration = std::max(
        metrics_.maximum_absolute_joint_acceleration,
        joint_acceleration.cwiseAbs().maxCoeff()
    );
    for (Eigen::Index index = 0; index < joint_acceleration.size(); ++index) {
        const double acceleration_limit = joint_acceleration(index) >= 0.0
            ? joint_limits_.acceleration.upper(index)
            : std::abs(joint_limits_.acceleration.lower(index));
        metrics_.peak_joint_acceleration_utilization = std::max(
            metrics_.peak_joint_acceleration_utilization,
            std::abs(joint_acceleration(index)) / acceleration_limit
        );
        const double torque_limit = actual_actuator_torque(index) >= 0.0
            ? joint_limits_.torque.upper(index)
            : std::abs(joint_limits_.torque.lower(index));
        metrics_.peak_actual_torque_utilization = std::max(
            metrics_.peak_actual_torque_utilization,
            std::abs(actual_actuator_torque(index)) / torque_limit
        );
    }
}

void CartesianPdTuningExperiment::checkFailure(
    const robot::JointState& joint_state,
    const Eigen::Vector3d& position_error,
    const Eigen::VectorXd& commanded_torque
)
{
    if (position_error.norm() > config_.maximum_position_error) {
        fail("Cartesian position error exceeded the divergence threshold");
    }

    const Eigen::VectorXd lower_position =
        joint_limits_.position.lower.array() - config_.joint_limit_tolerance;
    const Eigen::VectorXd upper_position =
        joint_limits_.position.upper.array() + config_.joint_limit_tolerance;
    if (
        (joint_state.position.array() < lower_position.array()).any() ||
        (joint_state.position.array() > upper_position.array()).any()
    ) {
        fail("joint position exceeded the configured limits");
    }

    const Eigen::VectorXd velocity_limit =
        joint_limits_.velocity.lower.cwiseAbs().cwiseMax(
            joint_limits_.velocity.upper.cwiseAbs()
        ) * config_.velocity_failure_scale;
    if (
        (joint_state.velocity.cwiseAbs().array() >
            velocity_limit.array()).any()
    ) {
        fail("joint velocity exceeded the failure threshold");
    }

    const Eigen::VectorXd torque_limit =
        joint_limits_.torque.lower.cwiseAbs().cwiseMax(
            joint_limits_.torque.upper.cwiseAbs()
        ) * config_.torque_failure_scale;
    if (
        (commanded_torque.cwiseAbs().array() >
            torque_limit.array()).any()
    ) {
        fail("commanded torque exceeded the failure threshold");
    }
}

void CartesianPdTuningExperiment::onPhysicsStepCompleted(double)
{
    updatePhysicsMetrics(
        robot_.ddq(),
        robot_.actuatorTorque()
    );
    log_.completePhysicsStep(
        robot_.ddq(),
        robot_.actuatorTorque()
    );
    log_step_pending_ = false;
}

void CartesianPdTuningExperiment::onFrame(double)
{
}

void CartesianPdTuningExperiment::drawOverlay(mjvScene*)
{
}

void CartesianPdTuningExperiment::onFinish()
{
    finalize();
}

void CartesianPdTuningExperiment::finishWithFailure(
    const std::string& reason
)
{
    if (!failed_) {
        failed_ = true;
        failure_reason_ = reason;
    }
    finalize();
}

bool CartesianPdTuningExperiment::succeeded() const
{
    return finalized_ && !failed_;
}

[[noreturn]]
void CartesianPdTuningExperiment::fail(
    const std::string& reason
)
{
    failed_ = true;
    failure_reason_ = reason;
    throw std::runtime_error(reason);
}

void CartesianPdTuningExperiment::finalize()
{
    if (finalized_) {
        return;
    }

    if (!log_step_pending_) {
        try {
            log_.finish();
        } catch (const std::exception& exception) {
            failed_ = true;
            if (failure_reason_.empty()) {
                failure_reason_ = exception.what();
            }
        }
    }
    if (config_.log_mode == ExperimentLogMode::Analysis) {
        writeSignalLog();
    }
    writeSummary();
    finalized_ = true;
}

void CartesianPdTuningExperiment::writeSummary() const
{
    std::ofstream output;
    openFreshLog(output, config_.summary_path);
    output << std::setprecision(17);
    output
        << "run_id,scenario,trajectory,status,failure_reason,sample_count,"
        << "cycle_period_s,simulation_duration_s,"
        << "kp_x,kp_y,kp_z,kd_x,kd_y,kd_z,"
        << "orientation_kp_x,orientation_kp_y,orientation_kp_z,"
        << "orientation_kd_x,orientation_kd_y,orientation_kd_z,"
        << "position_rmse_m,position_max_error_m,"
        << "position_rmse_x_m,position_rmse_y_m,position_rmse_z_m,"
        << "position_max_x_m,position_max_y_m,position_max_z_m,"
        << "commanded_torque_rms_nm,commanded_torque_max_abs_nm,"
        << "joint_velocity_rms_rad_s,joint_velocity_max_abs_rad_s,"
        << "orientation_rmse_rad,orientation_max_error_rad,"
        << "angular_velocity_error_rms_rad_s,"
        << "angular_velocity_error_max_rad_s,"
        << "position_task_weight,orientation_task_weight,"
        << "commanded_torque_violation_fraction,"
        << "peak_commanded_torque_utilization,"
        << "reference_velocity_rms_m_s,reference_velocity_max_m_s,"
        << "reference_acceleration_rms_m_s2,"
        << "reference_acceleration_max_m_s2,"
        << "jacobian_min_singular_value,jacobian_max_condition_number,"
        << "joint_acceleration_rms_rad_s2,"
        << "joint_acceleration_max_abs_rad_s2,"
        << "peak_joint_velocity_utilization,"
        << "peak_joint_acceleration_utilization,"
        << "commanded_torque_step_delta_rms_nm,"
        << "commanded_torque_step_delta_max_nm,"
        << "peak_commanded_torque_joint,"
        << "peak_actual_torque_utilization,solver_status\n";

    const double sample_count = static_cast<double>(metrics_.sample_count);
    const double invalid_value =
        std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d position_rmse =
        Eigen::Vector3d::Constant(invalid_value);
    if (metrics_.sample_count > 0) {
        position_rmse =
            (metrics_.position_error_squared_sum / sample_count)
                .cwiseSqrt();
    }
    const double position_rmse_norm = metrics_.sample_count > 0
        ? std::sqrt(
            metrics_.position_error_squared_sum.sum() / sample_count
        )
        : invalid_value;
    const double joint_value_count =
        sample_count * static_cast<double>(fr3::Fr3Mujoco::kDof);
    const double commanded_torque_rms = metrics_.sample_count > 0
        ? std::sqrt(metrics_.commanded_torque_squared_sum / joint_value_count)
        : invalid_value;
    const double joint_velocity_rms = metrics_.sample_count > 0
        ? std::sqrt(metrics_.joint_velocity_squared_sum / joint_value_count)
        : invalid_value;
    const double orientation_rmse = metrics_.sample_count > 0
        ? std::sqrt(metrics_.orientation_error_squared_sum / sample_count)
        : invalid_value;
    const double angular_velocity_error_rmse = metrics_.sample_count > 0
        ? std::sqrt(
            metrics_.angular_velocity_error_squared_sum / sample_count
        )
        : invalid_value;
    const double commanded_torque_violation_fraction =
        metrics_.sample_count > 0
        ? static_cast<double>(metrics_.commanded_torque_violation_count) /
            joint_value_count
        : invalid_value;
    const double reference_velocity_rms = metrics_.sample_count > 0
        ? std::sqrt(metrics_.reference_velocity_squared_sum / sample_count)
        : invalid_value;
    const double reference_acceleration_rms = metrics_.sample_count > 0
        ? std::sqrt(
            metrics_.reference_acceleration_squared_sum / sample_count
        )
        : invalid_value;
    const double joint_acceleration_rms = metrics_.sample_count > 0
        ? std::sqrt(
            metrics_.joint_acceleration_squared_sum / joint_value_count
        )
        : invalid_value;
    const double commanded_torque_delta_rms =
        metrics_.commanded_torque_delta_count > 0
        ? std::sqrt(
            metrics_.commanded_torque_delta_squared_sum /
            static_cast<double>(metrics_.commanded_torque_delta_count)
        )
        : invalid_value;

    output << csvText(config_.run_id) << ','
           << csvText(config_.scenario) << ','
           << trajectoryName(config_.trajectory_type) << ','
           << (failed_ ? "failed" : "success") << ','
           << csvText(failure_reason_) << ','
           << metrics_.sample_count << ','
           << config_.cycle_period << ','
           << config_.simulation_duration;
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << config_.position_kp(index);
    }
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << config_.position_kd(index);
    }
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << config_.orientation_kp(index);
    }
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << config_.orientation_kd(index);
    }
    output << ',' << position_rmse_norm
           << ',' << metrics_.maximum_position_error_norm;
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << position_rmse(index);
    }
    for (Eigen::Index index = 0; index < 3; ++index) {
        output << ',' << metrics_.maximum_absolute_position_error(index);
    }
    output << ',' << commanded_torque_rms
           << ',' << metrics_.maximum_absolute_commanded_torque
           << ',' << joint_velocity_rms
           << ',' << metrics_.maximum_absolute_joint_velocity
           << ',' << orientation_rmse
           << ',' << metrics_.maximum_orientation_error
           << ',' << angular_velocity_error_rmse
           << ',' << metrics_.maximum_angular_velocity_error
           << ',' << config_.position_task_weight
           << ',' << config_.orientation_task_weight
           << ',' << commanded_torque_violation_fraction
           << ',' << metrics_.peak_commanded_torque_utilization
           << ',' << reference_velocity_rms
           << ',' << metrics_.maximum_reference_velocity
           << ',' << reference_acceleration_rms
           << ',' << metrics_.maximum_reference_acceleration
           << ',' << metrics_.minimum_jacobian_singular_value
           << ',' << metrics_.maximum_jacobian_condition_number
           << ',' << joint_acceleration_rms
           << ',' << metrics_.maximum_absolute_joint_acceleration
           << ',' << metrics_.peak_joint_velocity_utilization
           << ',' << metrics_.peak_joint_acceleration_utilization
           << ',' << commanded_torque_delta_rms
           << ',' << metrics_.maximum_commanded_torque_delta
           << ',' << metrics_.peak_commanded_torque_joint + 1
           << ',' << metrics_.peak_actual_torque_utilization
           << ",not_applicable"
           << '\n';
}

void CartesianPdTuningExperiment::writeSignalLog() const
{
    std::ofstream output;
    openFreshLog(output, signalLogPath(config_.detailed_log_path));
    output << std::setprecision(17)
           << "time,reference_x,reference_y,reference_z,"
           << "reference_dx,reference_dy,reference_dz,"
           << "reference_ddx,reference_ddy,reference_ddz,"
           << "position_x,position_y,position_z,"
           << "error_x,error_y,error_z,"
           << "reference_wx,reference_wy,reference_wz,"
           << "angular_velocity_x,angular_velocity_y,angular_velocity_z,"
           << "orientation_error_x,orientation_error_y,"
           << "orientation_error_z,angular_velocity_error_x,"
           << "angular_velocity_error_y,angular_velocity_error_z,"
           << "jacobian_min_singular_value,jacobian_condition_number,"
           << "task_tau_1,task_tau_2,task_tau_3,task_tau_4,"
           << "task_tau_5,task_tau_6,task_tau_7,"
           << "bias_tau_1,bias_tau_2,bias_tau_3,bias_tau_4,"
           << "bias_tau_5,bias_tau_6,bias_tau_7\n";
    for (const SignalSample& sample : signal_samples_) {
        output << sample.time;
        writeVector3(output, sample.reference.position);
        writeVector3(output, sample.reference.linear_velocity);
        writeVector3(output, sample.reference.linear_acceleration);
        writeVector3(output, sample.position);
        writeVector3(output, sample.position_error);
        writeVector3(output, sample.reference.angular_velocity);
        writeVector3(output, sample.angular_velocity);
        writeVector3(output, sample.orientation_error);
        writeVector3(output, sample.angular_velocity_error);
        output << ',' << sample.jacobian_diagnostics.min_singular_value
               << ',' << sample.jacobian_diagnostics.condition_number;
        writeJointVector(output, sample.task_torque);
        writeJointVector(output, sample.bias_torque);
        output << '\n';
    }
}

}  // namespace experiments
