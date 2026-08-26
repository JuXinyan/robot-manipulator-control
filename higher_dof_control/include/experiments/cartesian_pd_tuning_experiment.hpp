#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <numbers>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Dense>

#include "controllers/cartesian_controller.hpp"
#include "experiments/experiment_support.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"
#include "trajectory/cartesian_trajectory.hpp"

namespace experiments {

enum class CartesianPdTuningTrajectoryType {
    Ellipse,
    Linear,
    Hold
};

using CartesianPdTuningTrajectory = std::variant<
    trajectory::EllipseTrajectory,
    trajectory::LinearOscillationTrajectory,
    trajectory::HoldPoseTrajectory
>;

struct CartesianPdTuningConfig
    : ExperimentConfig,
      controllers::CartesianImpedanceParameters {
    CartesianPdTuningConfig()
    {
        ellipse_axes_length = Eigen::Vector2d(0.06, 0.09);
        ellipse_shift_distances = Eigen::Vector3d(
            -0.04549134494133358,
            -0.03152592404111726,
            -0.023165786168017806
        );
        ellipse_rotation_degrees = Eigen::Vector3d(-15.0, 20.0, 15.0);
    }

    Eigen::VectorXd trajectory_home_configuration;

    CartesianPdTuningTrajectoryType trajectory_type =
        CartesianPdTuningTrajectoryType::Linear;
    double cycle_period = 10.0;
    Eigen::Vector3d linear_displacement = Eigen::Vector3d(0.0, 0.2, 0.0);
    double simulation_duration = 15.0;

    bool orientation_excitation = false;
    double orientation_amplitude = 10.0 * std::numbers::pi / 180.0;
    double orientation_cycle_period = 10.0;
    Eigen::Vector3d orientation_axis =
        Eigen::Vector3d(1.0, 1.0, 1.0).normalized();

    std::string run_id = "run";
    std::string scenario = "nominal";
    std::filesystem::path detailed_log_path;
    std::filesystem::path summary_path;

    double maximum_position_error = 0.5;
    double torque_failure_scale = 10.0;
    double velocity_failure_scale = 2.0;
    double joint_limit_tolerance = 0.05;
};

class CartesianPdTuningExperiment final
    : public simulation::SimulationExperiment {
public:
    CartesianPdTuningExperiment(
        fr3::Fr3Mujoco& robot,
        CartesianPdTuningConfig config
    );

    void onStart() override;

    void onControlStep(double simulation_time) override;

    void onPhysicsStepCompleted(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void onFinish() override;

    void drawOverlay(mjvScene* scene) override;

    void finishWithFailure(const std::string& reason);

    bool succeeded() const;

private:
    struct Metrics {
        std::size_t sample_count = 0;
        Eigen::Vector3d position_error_squared_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d maximum_absolute_position_error = Eigen::Vector3d::Zero();
        double maximum_position_error_norm = 0.0;
        double orientation_error_squared_sum = 0.0;
        double maximum_orientation_error = 0.0;
        double angular_velocity_error_squared_sum = 0.0;
        double maximum_angular_velocity_error = 0.0;
        double commanded_torque_squared_sum = 0.0;
        double maximum_absolute_commanded_torque = 0.0;
        std::size_t commanded_torque_violation_count = 0;
        double peak_commanded_torque_utilization = 0.0;
        Eigen::Index peak_commanded_torque_joint = -1;
        double commanded_torque_delta_squared_sum = 0.0;
        double maximum_commanded_torque_delta = 0.0;
        std::size_t commanded_torque_delta_count = 0;
        Eigen::VectorXd previous_commanded_torque;
        double joint_velocity_squared_sum = 0.0;
        double maximum_absolute_joint_velocity = 0.0;
        double peak_joint_velocity_utilization = 0.0;
        double joint_acceleration_squared_sum = 0.0;
        double maximum_absolute_joint_acceleration = 0.0;
        double peak_joint_acceleration_utilization = 0.0;
        double peak_actual_torque_utilization = 0.0;
        double reference_velocity_squared_sum = 0.0;
        double maximum_reference_velocity = 0.0;
        double reference_acceleration_squared_sum = 0.0;
        double maximum_reference_acceleration = 0.0;
        double minimum_jacobian_singular_value =
            std::numeric_limits<double>::infinity();
        double maximum_jacobian_condition_number = 0.0;
    };

    struct SignalSample {
        double time = 0.0;
        trajectory::CartesianReference reference;
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Vector3d position_error = Eigen::Vector3d::Zero();
        Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
        Eigen::Vector3d orientation_error = Eigen::Vector3d::Zero();
        Eigen::Vector3d angular_velocity_error = Eigen::Vector3d::Zero();
        diagnostics::JacobianDiagnostics jacobian_diagnostics;
        Eigen::VectorXd task_torque;
        Eigen::VectorXd bias_torque;
    };

    trajectory::CartesianReference sampleTrajectory(
        double simulation_time
    ) const;

    void applyOrientationReference(
        trajectory::CartesianReference& reference,
        double simulation_time
    ) const;

    void updateMetrics(
        const trajectory::CartesianReference& reference,
        const tasks::CartesianError& error,
        const Eigen::VectorXd& commanded_torque,
        const Eigen::VectorXd& joint_velocity,
        const diagnostics::JacobianDiagnostics& jacobian_diagnostics
    );

    void updatePhysicsMetrics(
        const Eigen::VectorXd& joint_acceleration,
        const Eigen::VectorXd& actual_actuator_torque
    );

    void checkFailure(
        const robot::JointState& joint_state,
        const Eigen::Vector3d& position_error,
        const Eigen::VectorXd& commanded_torque
    );

    [[noreturn]]
    void fail(const std::string& reason);

    void finalize();

    void writeSummary() const;

    void writeSignalLog() const;

    fr3::Fr3Mujoco& robot_;

    CartesianPdTuningConfig config_;

    robot::JointLimits joint_limits_;

    controllers::CartesianController controller_;

    CartesianPdTuningTrajectory trajectory_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ExperimentLog log_;

    Metrics metrics_;

    std::vector<SignalSample> signal_samples_;

    bool log_step_pending_ = false;
    bool failed_ = false;
    bool finalized_ = false;
    std::string failure_reason_;
};

}  // namespace experiments
