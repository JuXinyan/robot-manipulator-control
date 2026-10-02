#pragma once

#include <cstddef>
#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <vector>
#include <numbers>
#include <optional>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "diagnostics/jacobian_diagnostics.hpp"
#include "trajectory/cartesian_trajectory.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "robot/robot_state.hpp"
#include "tasks/cartesian_task.hpp"

namespace experiments {

constexpr std::size_t kHOCBFLinkCount = 7;

enum class ExperimentLogMode {
    Analysis,
    Summary
};

using ExperimentMetadata =
    std::vector<std::pair<std::string, std::string>>;

struct ExperimentConfig {
    Eigen::VectorXd home_configuration;

    double angular_frequency = 100.0 / 180.0 * std::numbers::pi;

    Eigen::Vector2d ellipse_axes_length = Eigen::Vector2d(0.17, 0.25);
    Eigen::Vector3d ellipse_shift_distances = Eigen::Vector3d(-0.1, -0.05, +0.02);
    Eigen::Vector3d ellipse_rotation_degrees = Eigen::Vector3d(- 15.0, 20.0, 15.0);

    double jacobian_relative_tolerance = 1e-4;
    double damped_least_squares_damping_factor = 0.3;

    ExperimentLogMode log_mode = ExperimentLogMode::Analysis;
    std::filesystem::path model_path;
};

struct ControlStepLogSample {
    ControlStepLogSample()
    {
        hocbf_h_m_by_link.fill(std::numeric_limits<double>::quiet_NaN());
        hocbf_psi1_m_s_by_link.fill(std::numeric_limits<double>::quiet_NaN());
        hocbf_phi2_commanded_m_s2_by_link.fill(std::numeric_limits<double>::quiet_NaN());
        hocbf_phi2_actual_m_s2_by_link.fill(std::numeric_limits<double>::quiet_NaN());
    }
    double time = 0.0;
    robot::JointState joint_state;
    Eigen::VectorXd actual_joint_acceleration;
    Eigen::VectorXd commanded_torque;
    Eigen::VectorXd nominal_torque;
    Eigen::VectorXd applied_torque;
    Eigen::VectorXd measured_residual_torque;
    Eigen::VectorXd filtered_residual_torque;
    Eigen::VectorXd applied_residual_torque;
    Eigen::VectorXd actual_actuator_torque;
    Eigen::VectorXd commanded_joint_acceleration;
    double solver_time_us = 0.0;
    double solver_status = 0.0;
    double control_step_time_us = 0.0;
    double scalar_clearance_derivative_time_us = 0.0;
    double scalar_clearance_gradient_nonconvergence_count = 0.0;
    double scalar_clearance_drift_nonconvergence_count = 0.0;
    double evaluate_link_point_kinematics_time_us = 0.0;
    double hocbf_constraint_construction_time_us = 0.0;
    double analytical_closest_parameter_extraction_time_us = 0.0;
    double analytical_feature_classification_time_us = 0.0;
    double analytical_cached_endpoint_kinematics_access_time_us = 0.0;
    double analytical_interpolation_time_us = 0.0;
    double analytical_derivative_perturbation_checks_time_us = 0.0;
    double nominal_qp_solve_time_us = 0.0;
    double fallback_qp_solve_time_us = 0.0;
    double collision_sphere_hocbf_evaluation_time_us = 0.0;
    double active_collision_sphere_count = 0.0;
    double active_link_count = 0.0;
    double numerical_link_point_slow_path_count = 0.0;
    double numerical_link_point_fallback_count = 0.0;
    double fallback_activated = 0.0;
    double measured_residual_norm_nm = std::numeric_limits<double>::quiet_NaN();
    double applied_residual_norm_nm = 0.0;
    double minimum_evaluated_clearance_m =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_h_m =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_psi1_m_s =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_phi2_m_s2 =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    std::array<double, kHOCBFLinkCount> hocbf_h_m_by_link;
    std::array<double, kHOCBFLinkCount> hocbf_psi1_m_s_by_link;
    std::array<double, kHOCBFLinkCount> hocbf_phi2_commanded_m_s2_by_link;
    std::array<double, kHOCBFLinkCount> hocbf_phi2_actual_m_s2_by_link;
    double maximum_hocbf_constraint_violation_m_s2 =
        std::numeric_limits<double>::quiet_NaN();
};

struct ControlStepProfiling {
    double control_step_time_us = 0.0;
    double scalar_clearance_derivative_time_us = 0.0;
    double scalar_clearance_gradient_nonconvergence_count = 0.0;
    double scalar_clearance_drift_nonconvergence_count = 0.0;
    double evaluate_link_point_kinematics_time_us = 0.0;
    double hocbf_constraint_construction_time_us = 0.0;
    double analytical_closest_parameter_extraction_time_us = 0.0;
    double analytical_feature_classification_time_us = 0.0;
    double analytical_cached_endpoint_kinematics_access_time_us = 0.0;
    double analytical_interpolation_time_us = 0.0;
    double analytical_derivative_perturbation_checks_time_us = 0.0;
    double nominal_qp_solve_time_us = 0.0;
    double fallback_qp_solve_time_us = 0.0;
    double collision_sphere_hocbf_evaluation_time_us = 0.0;
    double active_collision_sphere_count = 0.0;
    double active_link_count = 0.0;
    double numerical_link_point_slow_path_count = 0.0;
    double numerical_link_point_fallback_count = 0.0;
    double fallback_activated = 0.0;
};

struct HocbfStepMetrics {
    HocbfStepMetrics()
    {
        hocbf_h_m_by_link.fill(std::numeric_limits<double>::quiet_NaN());
        hocbf_psi1_m_s_by_link.fill(std::numeric_limits<double>::quiet_NaN());
        hocbf_phi2_commanded_m_s2_by_link.fill(std::numeric_limits<double>::quiet_NaN());
    }
    double minimum_evaluated_clearance_m =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_h_m =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_psi1_m_s =
        std::numeric_limits<double>::quiet_NaN();
    double minimum_hocbf_phi2_m_s2 =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_clearance_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_link_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_sphere_index =
        std::numeric_limits<double>::quiet_NaN();
    double critical_hocbf_psi1_obstacle_index =
        std::numeric_limits<double>::quiet_NaN();
    std::array<double, kHOCBFLinkCount> hocbf_h_m_by_link;
    std::array<double, kHOCBFLinkCount> hocbf_psi1_m_s_by_link;
    std::array<double, kHOCBFLinkCount> hocbf_phi2_commanded_m_s2_by_link;
    double maximum_constraint_violation_m_s2 =
        std::numeric_limits<double>::quiet_NaN();
};

class ExperimentLog {
public:
    ExperimentLog(
        std::filesystem::path log_path,
        ExperimentLogMode mode,
        robot::JointLimits joint_limits
    );

    void start();

    void beginControlStep(
        double time,
        const robot::JointState& joint_state,
        const Eigen::VectorXd& commanded_torque,
        const Eigen::VectorXd& commanded_joint_acceleration,
        double solver_time_us,
        double solver_status,
        const Eigen::Vector3d& position_error,
        const Eigen::Vector3d& orientation_error,
        const ControlStepProfiling& profiling = {},
        const HocbfStepMetrics& hocbf_metrics = {}
    );

    void completePhysicsStep(
        const Eigen::VectorXd& actual_joint_acceleration,
        const Eigen::VectorXd& actual_actuator_torque
    );

    void setActualHocbfPhi2(
        const std::array<double, kHOCBFLinkCount>& phi2_actual_by_link
    );

    void setTorqueCompensationCommand(
        const Eigen::VectorXd& nominal_torque,
        const Eigen::VectorXd& applied_torque,
        const Eigen::VectorXd& applied_residual_torque
    );

    void setTorqueCompensationResidual(
        const Eigen::VectorXd& measured_residual_torque,
        const Eigen::VectorXd& filtered_residual_torque
    );

    void finish();

private:
    struct Summary {
        explicit Summary(Eigen::Index joint_count);

        std::size_t sample_count = 0;
        Eigen::Vector3d position_error_squared_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d orientation_error_squared_sum = Eigen::Vector3d::Zero();
        Eigen::VectorXd minimum_joint_limit_margin;
        Eigen::VectorXd peak_commanded_acceleration_utilization;
        Eigen::VectorXd peak_actual_acceleration_utilization;
        Eigen::VectorXd peak_commanded_torque_utilization;
        Eigen::VectorXd peak_actual_torque_utilization;
        Eigen::VectorXd peak_acceleration_tracking_error;
        Eigen::VectorXi commanded_acceleration_violation_count;
        Eigen::VectorXi actual_acceleration_violation_count;
        Eigen::VectorXi commanded_torque_violation_count;
        Eigen::VectorXi actual_torque_violation_count;
        std::size_t solver_failure_count = 0;
        std::size_t solver_sample_count = 0;
        double solver_time_sum_us = 0.0;
        double solver_time_max_us = 0.0;
        double control_step_time_sum_us = 0.0;
        double control_step_time_max_us = 0.0;
        double scalar_clearance_derivative_time_sum_us = 0.0;
        double scalar_clearance_derivative_time_max_us = 0.0;
        double scalar_clearance_gradient_nonconvergence_count_sum = 0.0;
        double scalar_clearance_gradient_nonconvergence_count_max = 0.0;
        double scalar_clearance_drift_nonconvergence_count_sum = 0.0;
        double scalar_clearance_drift_nonconvergence_count_max = 0.0;
        double evaluate_link_point_kinematics_time_sum_us = 0.0;
        double evaluate_link_point_kinematics_time_max_us = 0.0;
        double hocbf_constraint_construction_time_sum_us = 0.0;
        double hocbf_constraint_construction_time_max_us = 0.0;
        double analytical_closest_parameter_extraction_time_sum_us = 0.0;
        double analytical_closest_parameter_extraction_time_max_us = 0.0;
        double analytical_feature_classification_time_sum_us = 0.0;
        double analytical_feature_classification_time_max_us = 0.0;
        double analytical_cached_endpoint_kinematics_access_time_sum_us = 0.0;
        double analytical_cached_endpoint_kinematics_access_time_max_us = 0.0;
        double analytical_interpolation_time_sum_us = 0.0;
        double analytical_interpolation_time_max_us = 0.0;
        double analytical_derivative_perturbation_checks_time_sum_us = 0.0;
        double analytical_derivative_perturbation_checks_time_max_us = 0.0;
        double numerical_link_point_slow_path_count_sum = 0.0;
        double numerical_link_point_slow_path_count_max = 0.0;
        double nominal_qp_solve_time_sum_us = 0.0;
        double nominal_qp_solve_time_max_us = 0.0;
        double fallback_qp_solve_time_sum_us = 0.0;
        double fallback_qp_solve_time_max_us = 0.0;
        double collision_sphere_hocbf_evaluation_time_sum_us = 0.0;
        double collision_sphere_hocbf_evaluation_time_max_us = 0.0;
        double active_collision_sphere_count_sum = 0.0;
        double active_collision_sphere_count_max = 0.0;
        double active_link_count_sum = 0.0;
        double active_link_count_max = 0.0;
        double numerical_link_point_fallback_count_sum = 0.0;
        double numerical_link_point_fallback_count_max = 0.0;
        std::size_t fallback_activation_count = 0;
    };

    void writeCsv() const;
    void writeSummary() const;

    std::filesystem::path log_path_;
    ExperimentLogMode mode_;
    robot::JointLimits joint_limits_;
    std::vector<ControlStepLogSample> samples_;
    std::optional<ControlStepLogSample> pending_sample_;
    Summary summary_;
    bool finished_ = false;
};

Eigen::VectorXd unavailableJointValues(Eigen::Index joint_count);

std::string metadataValue(const Eigen::VectorXd& values);

std::string metadataValue(const Eigen::Vector3d& values);

std::string metadataValue(const Eigen::Matrix3d& values);

std::string metadataValue(const Eigen::Vector2d& values);

std::string metadataValue(double value);

std::string metadataValue(ExperimentLogMode mode);

void writeExperimentMetadata(
    const std::filesystem::path& log_path,
    const ExperimentMetadata& metadata
);

ExperimentMetadata makeCommonExperimentMetadata(
    const ExperimentConfig& config,
    const robot::JointLimits& joint_limits,
    const Eigen::Matrix3d& desired_orientation,
    const std::string& controller_name,
    double control_timestep
);

trajectory::EllipseTrajectory makeHomeCenteredEllipse(
    fr3::Fr3Mujoco& robot,
    const Eigen::VectorXd& home_configuration,
    double angular_frequency,
    const Eigen::Vector2d& ellipse_axes_length,
    const Eigen::Vector3d& ellipse_shift_distances,
    const Eigen::Vector3d& ellipse_rotation_degrees
);

void openFreshLog(
    std::ofstream& log_file,
    const std::filesystem::path& log_path
);

struct CartesianLogSample {
    double simulation_time;
    Eigen::Matrix4d transformation;
    robot::JointState joint_state;
    Eigen::VectorXd actual_joint_acceleration;
    trajectory::CartesianReference reference;
    tasks::CartesianError task_error;
    diagnostics::JacobianDiagnostics jacobian_diagnostics;
};

CartesianLogSample collectCartesianLogSample(
    fr3::Fr3Mujoco& robot,
    const trajectory::CartesianReference& reference,
    double simulation_time,
    double jacobian_relative_tolerance
);

void writeCartesianLogHeader(
    std::ostream& output,
    Eigen::Index joint_count
);

void writeCartesianLogSample(
    std::ostream& output,
    const CartesianLogSample& sample
);

void writeJacobianDiagnosticsLogHeader(std::ostream& output);

void writeJacobianDiagnosticsLogSample(
    std::ostream& output,
    const diagnostics::JacobianDiagnostics& jacobian_diagnostics
);

class TrajectoryOverlay {
public:
    explicit TrajectoryOverlay(
        const trajectory::EllipseTrajectory& trajectory,
        std::size_t segment_count = 100
    );

    explicit TrajectoryOverlay(
        const trajectory::EllipseArcTrajectory& trajectory,
        std::size_t segment_count = 100
    );

    explicit TrajectoryOverlay(
        const trajectory::LinearOscillationTrajectory& trajectory,
        std::size_t segment_count = 100
    );

    void draw(
        mjvScene* scene
    ) const;

private:
    std::vector<mjvGeom> geometries_;
};

}  // namespace experiments
