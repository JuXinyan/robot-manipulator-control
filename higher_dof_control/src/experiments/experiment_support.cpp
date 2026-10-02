#include "experiments/experiment_support.hpp"

#include <numbers>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <Eigen/Geometry>

namespace experiments {

namespace {

std::filesystem::path sidecarPath(
    const std::filesystem::path& log_path,
    const std::string& suffix
)
{
    return log_path.parent_path()
        / (log_path.stem().string() + suffix);
}

void validateJointVector(
    const Eigen::VectorXd& values,
    const Eigen::Index expected_size,
    const char* name,
    const bool allow_nan = false
)
{
    if (values.size() != expected_size) {
        throw std::invalid_argument(
            std::string(name) + " has an unexpected joint dimension."
        );
    }
    if (!allow_nan && !values.allFinite()) {
        throw std::invalid_argument(
            std::string(name) + " must contain finite values."
        );
    }
}

double utilization(
    const double value,
    const double lower,
    const double upper
)
{
    if (!std::isfinite(value)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double bound = value >= 0.0 ? upper : lower;
    return std::abs(value / bound);
}

void updatePeak(
    double& peak,
    const double value
)
{
    if (!std::isfinite(value)) {
        return;
    }
    if (!std::isfinite(peak) || value > peak) {
        peak = value;
    }
}

void updateConstraintSummary(
    const Eigen::VectorXd& values,
    const robot::JointBounds& bounds,
    Eigen::VectorXd& peak_utilization,
    Eigen::VectorXi& violation_count
)
{
    constexpr double violation_tolerance = 1e-5;

    for (Eigen::Index index = 0; index < values.size(); ++index) {
        const double value = values(index);
        if (!std::isfinite(value)) {
            continue;
        }
        updatePeak(
            peak_utilization(index),
            utilization(value, bounds.lower(index), bounds.upper(index))
        );
        if (value < bounds.lower(index) - violation_tolerance
            || value > bounds.upper(index) + violation_tolerance) {
            ++violation_count(index);
        }
    }
}

void writeVector(
    std::ostream& output,
    const Eigen::VectorXd& values
)
{
    for (Eigen::Index index = 0; index < values.size(); ++index) {
        output << ',' << values(index);
    }
}

template<typename Derived>
std::string matrixMetadataValue(
    const Eigen::MatrixBase<Derived>& values
)
{
    std::ostringstream output;
    output << std::setprecision(17) << '[';
    for (Eigen::Index row = 0; row < values.rows(); ++row) {
        if (row > 0) {
            output << ',';
        }
        if (values.cols() > 1) {
            output << '[';
        }
        for (Eigen::Index column = 0; column < values.cols(); ++column) {
            if (column > 0) {
                output << ',';
            }
            output << values(row, column);
        }
        if (values.cols() > 1) {
            output << ']';
        }
    }
    output << ']';
    return output.str();
}

}  // namespace

ExperimentLog::Summary::Summary(
    const Eigen::Index joint_count
)
    : minimum_joint_limit_margin(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::infinity()
          )),
      peak_commanded_acceleration_utilization(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::quiet_NaN()
          )),
      peak_actual_acceleration_utilization(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::quiet_NaN()
          )),
      peak_commanded_torque_utilization(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::quiet_NaN()
          )),
      peak_actual_torque_utilization(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::quiet_NaN()
          )),
      peak_acceleration_tracking_error(
          Eigen::VectorXd::Constant(
              joint_count,
              std::numeric_limits<double>::quiet_NaN()
          )),
      commanded_acceleration_violation_count(
          Eigen::VectorXi::Zero(joint_count)),
      actual_acceleration_violation_count(
          Eigen::VectorXi::Zero(joint_count)),
      commanded_torque_violation_count(
          Eigen::VectorXi::Zero(joint_count)),
      actual_torque_violation_count(
          Eigen::VectorXi::Zero(joint_count))
{
}

ExperimentLog::ExperimentLog(
    std::filesystem::path log_path,
    const ExperimentLogMode mode,
    robot::JointLimits joint_limits
)
    : log_path_(std::move(log_path)),
      mode_(mode),
      joint_limits_(std::move(joint_limits)),
      summary_(joint_limits_.position.lower.size())
{
}

void ExperimentLog::start()
{
    samples_.clear();
    if (mode_ == ExperimentLogMode::Analysis) {
        samples_.reserve(16384);
    }
    pending_sample_.reset();
    summary_ = Summary(joint_limits_.position.lower.size());
    finished_ = false;
}

void ExperimentLog::beginControlStep(
    const double time,
    const robot::JointState& joint_state,
    const Eigen::VectorXd& commanded_torque,
    const Eigen::VectorXd& commanded_joint_acceleration,
    const double solver_time_us,
    const double solver_status,
    const Eigen::Vector3d& position_error,
    const Eigen::Vector3d& orientation_error,
    const ControlStepProfiling& profiling,
    const HocbfStepMetrics& hocbf_metrics
)
{
    if (pending_sample_.has_value()) {
        throw std::logic_error(
            "A control-step log sample was not completed."
        );
    }

    const Eigen::Index joint_count = joint_limits_.position.lower.size();
    validateJointVector(joint_state.position, joint_count, "Joint position");
    validateJointVector(joint_state.velocity, joint_count, "Joint velocity");
    validateJointVector(commanded_torque, joint_count, "Commanded torque");
    validateJointVector(
        commanded_joint_acceleration,
        joint_count,
        "Commanded joint acceleration",
        true
    );

    ControlStepLogSample sample;
    sample.time = time;
    sample.joint_state = joint_state;
    sample.commanded_torque = commanded_torque;
    sample.nominal_torque = commanded_torque;
    sample.applied_torque = commanded_torque;
    sample.measured_residual_torque =
        Eigen::VectorXd::Constant(joint_count, std::numeric_limits<double>::quiet_NaN());
    sample.filtered_residual_torque =
        Eigen::VectorXd::Constant(joint_count, std::numeric_limits<double>::quiet_NaN());
    sample.applied_residual_torque = Eigen::VectorXd::Zero(joint_count);
    sample.commanded_joint_acceleration = commanded_joint_acceleration;
    sample.solver_time_us = solver_time_us;
    sample.solver_status = solver_status;
    sample.control_step_time_us = profiling.control_step_time_us;
    sample.scalar_clearance_derivative_time_us =
        profiling.scalar_clearance_derivative_time_us;
    sample.scalar_clearance_gradient_nonconvergence_count =
        profiling.scalar_clearance_gradient_nonconvergence_count;
    sample.scalar_clearance_drift_nonconvergence_count =
        profiling.scalar_clearance_drift_nonconvergence_count;
    sample.evaluate_link_point_kinematics_time_us =
        profiling.evaluate_link_point_kinematics_time_us;
    sample.hocbf_constraint_construction_time_us =
        profiling.hocbf_constraint_construction_time_us;
    sample.analytical_closest_parameter_extraction_time_us =
        profiling.analytical_closest_parameter_extraction_time_us;
    sample.analytical_feature_classification_time_us =
        profiling.analytical_feature_classification_time_us;
    sample.analytical_cached_endpoint_kinematics_access_time_us =
        profiling.analytical_cached_endpoint_kinematics_access_time_us;
    sample.analytical_interpolation_time_us =
        profiling.analytical_interpolation_time_us;
    sample.analytical_derivative_perturbation_checks_time_us =
        profiling.analytical_derivative_perturbation_checks_time_us;
    sample.nominal_qp_solve_time_us = profiling.nominal_qp_solve_time_us;
    sample.fallback_qp_solve_time_us = profiling.fallback_qp_solve_time_us;
    sample.collision_sphere_hocbf_evaluation_time_us =
        profiling.collision_sphere_hocbf_evaluation_time_us;
    sample.active_collision_sphere_count =
        profiling.active_collision_sphere_count;
    sample.active_link_count = profiling.active_link_count;
    sample.numerical_link_point_slow_path_count =
        profiling.numerical_link_point_slow_path_count;
    sample.numerical_link_point_fallback_count =
        profiling.numerical_link_point_fallback_count;
    sample.fallback_activated = profiling.fallback_activated;
    sample.minimum_evaluated_clearance_m =
        hocbf_metrics.minimum_evaluated_clearance_m;
    sample.minimum_hocbf_h_m = hocbf_metrics.minimum_hocbf_h_m;
    sample.minimum_hocbf_psi1_m_s = hocbf_metrics.minimum_hocbf_psi1_m_s;
    sample.minimum_hocbf_phi2_m_s2 = hocbf_metrics.minimum_hocbf_phi2_m_s2;
    sample.critical_clearance_link_index =
        hocbf_metrics.critical_clearance_link_index;
    sample.critical_clearance_sphere_index =
        hocbf_metrics.critical_clearance_sphere_index;
    sample.critical_clearance_obstacle_index =
        hocbf_metrics.critical_clearance_obstacle_index;
    sample.critical_hocbf_link_index = hocbf_metrics.critical_hocbf_link_index;
    sample.critical_hocbf_sphere_index =
        hocbf_metrics.critical_hocbf_sphere_index;
    sample.critical_hocbf_obstacle_index =
        hocbf_metrics.critical_hocbf_obstacle_index;
    sample.critical_hocbf_psi1_link_index =
        hocbf_metrics.critical_hocbf_psi1_link_index;
    sample.critical_hocbf_psi1_sphere_index =
        hocbf_metrics.critical_hocbf_psi1_sphere_index;
    sample.critical_hocbf_psi1_obstacle_index =
        hocbf_metrics.critical_hocbf_psi1_obstacle_index;
    sample.hocbf_h_m_by_link = hocbf_metrics.hocbf_h_m_by_link;
    sample.hocbf_psi1_m_s_by_link = hocbf_metrics.hocbf_psi1_m_s_by_link;
    sample.hocbf_phi2_commanded_m_s2_by_link =
        hocbf_metrics.hocbf_phi2_commanded_m_s2_by_link;
    sample.maximum_hocbf_constraint_violation_m_s2 =
        hocbf_metrics.maximum_constraint_violation_m_s2;
    pending_sample_ = std::move(sample);

    summary_.position_error_squared_sum +=
        position_error.array().square().matrix();
    summary_.orientation_error_squared_sum +=
        orientation_error.array().square().matrix();

    const Eigen::VectorXd lower_margin =
        joint_state.position - joint_limits_.position.lower;
    const Eigen::VectorXd upper_margin =
        joint_limits_.position.upper - joint_state.position;
    summary_.minimum_joint_limit_margin =
        summary_.minimum_joint_limit_margin.cwiseMin(
            lower_margin.cwiseMin(upper_margin)
        );

    updateConstraintSummary(
        commanded_joint_acceleration,
        joint_limits_.acceleration,
        summary_.peak_commanded_acceleration_utilization,
        summary_.commanded_acceleration_violation_count
    );
    updateConstraintSummary(
        commanded_torque,
        joint_limits_.torque,
        summary_.peak_commanded_torque_utilization,
        summary_.commanded_torque_violation_count
    );

    if (std::isfinite(solver_status)) {
        ++summary_.solver_sample_count;
        if (solver_status == 0.0) {
            ++summary_.solver_failure_count;
        }
    }
    if (std::isfinite(solver_time_us)) {
        summary_.solver_time_sum_us += solver_time_us;
        summary_.solver_time_max_us = std::max(
            summary_.solver_time_max_us,
            solver_time_us
        );
    }
    if (std::isfinite(sample.control_step_time_us)) {
        summary_.control_step_time_sum_us += sample.control_step_time_us;
        summary_.control_step_time_max_us = std::max(
            summary_.control_step_time_max_us,
            sample.control_step_time_us
        );
    }
    if (std::isfinite(sample.evaluate_link_point_kinematics_time_us)) {
        summary_.evaluate_link_point_kinematics_time_sum_us +=
            sample.evaluate_link_point_kinematics_time_us;
        summary_.evaluate_link_point_kinematics_time_max_us = std::max(
            summary_.evaluate_link_point_kinematics_time_max_us,
            sample.evaluate_link_point_kinematics_time_us
        );
    }
    if (std::isfinite(sample.hocbf_constraint_construction_time_us)) {
        summary_.hocbf_constraint_construction_time_sum_us +=
            sample.hocbf_constraint_construction_time_us;
        summary_.hocbf_constraint_construction_time_max_us = std::max(
            summary_.hocbf_constraint_construction_time_max_us,
            sample.hocbf_constraint_construction_time_us
        );
    }
    const auto updateTiming = [](
        const double value,
        double& sum,
        double& maximum
    ) {
        if (std::isfinite(value)) {
            sum += value;
            maximum = std::max(maximum, value);
        }
    };
    updateTiming(
        sample.scalar_clearance_derivative_time_us,
        summary_.scalar_clearance_derivative_time_sum_us,
        summary_.scalar_clearance_derivative_time_max_us
    );
    updateTiming(
        sample.scalar_clearance_gradient_nonconvergence_count,
        summary_.scalar_clearance_gradient_nonconvergence_count_sum,
        summary_.scalar_clearance_gradient_nonconvergence_count_max
    );
    updateTiming(
        sample.scalar_clearance_drift_nonconvergence_count,
        summary_.scalar_clearance_drift_nonconvergence_count_sum,
        summary_.scalar_clearance_drift_nonconvergence_count_max
    );
    updateTiming(
        sample.analytical_closest_parameter_extraction_time_us,
        summary_.analytical_closest_parameter_extraction_time_sum_us,
        summary_.analytical_closest_parameter_extraction_time_max_us
    );
    updateTiming(
        sample.analytical_feature_classification_time_us,
        summary_.analytical_feature_classification_time_sum_us,
        summary_.analytical_feature_classification_time_max_us
    );
    updateTiming(
        sample.analytical_cached_endpoint_kinematics_access_time_us,
        summary_.analytical_cached_endpoint_kinematics_access_time_sum_us,
        summary_.analytical_cached_endpoint_kinematics_access_time_max_us
    );
    updateTiming(
        sample.analytical_interpolation_time_us,
        summary_.analytical_interpolation_time_sum_us,
        summary_.analytical_interpolation_time_max_us
    );
    updateTiming(
        sample.analytical_derivative_perturbation_checks_time_us,
        summary_.analytical_derivative_perturbation_checks_time_sum_us,
        summary_.analytical_derivative_perturbation_checks_time_max_us
    );
    if (std::isfinite(sample.nominal_qp_solve_time_us)) {
        summary_.nominal_qp_solve_time_sum_us +=
            sample.nominal_qp_solve_time_us;
        summary_.nominal_qp_solve_time_max_us = std::max(
            summary_.nominal_qp_solve_time_max_us,
            sample.nominal_qp_solve_time_us
        );
    }
    if (std::isfinite(sample.fallback_qp_solve_time_us)) {
        summary_.fallback_qp_solve_time_sum_us +=
            sample.fallback_qp_solve_time_us;
        summary_.fallback_qp_solve_time_max_us = std::max(
            summary_.fallback_qp_solve_time_max_us,
            sample.fallback_qp_solve_time_us
        );
    }
    if (std::isfinite(sample.active_collision_sphere_count)) {
        summary_.active_collision_sphere_count_sum +=
            sample.active_collision_sphere_count;
        summary_.active_collision_sphere_count_max = std::max(
            summary_.active_collision_sphere_count_max,
            sample.active_collision_sphere_count
        );
    }
    if (std::isfinite(sample.collision_sphere_hocbf_evaluation_time_us)) {
        summary_.collision_sphere_hocbf_evaluation_time_sum_us +=
            sample.collision_sphere_hocbf_evaluation_time_us;
        summary_.collision_sphere_hocbf_evaluation_time_max_us = std::max(
            summary_.collision_sphere_hocbf_evaluation_time_max_us,
            sample.collision_sphere_hocbf_evaluation_time_us
        );
    }
    if (std::isfinite(sample.active_link_count)) {
        summary_.active_link_count_sum += sample.active_link_count;
        summary_.active_link_count_max = std::max(
            summary_.active_link_count_max,
            sample.active_link_count
        );
    }
    if (std::isfinite(sample.numerical_link_point_fallback_count)) {
        summary_.numerical_link_point_fallback_count_sum +=
            sample.numerical_link_point_fallback_count;
        summary_.numerical_link_point_fallback_count_max = std::max(
            summary_.numerical_link_point_fallback_count_max,
            sample.numerical_link_point_fallback_count
        );
    }
    if (std::isfinite(sample.numerical_link_point_slow_path_count)) {
        summary_.numerical_link_point_slow_path_count_sum +=
            sample.numerical_link_point_slow_path_count;
        summary_.numerical_link_point_slow_path_count_max = std::max(
            summary_.numerical_link_point_slow_path_count_max,
            sample.numerical_link_point_slow_path_count
        );
    }
    if (sample.fallback_activated > 0.5) {
        ++summary_.fallback_activation_count;
    }
}

void ExperimentLog::completePhysicsStep(
    const Eigen::VectorXd& actual_joint_acceleration,
    const Eigen::VectorXd& actual_actuator_torque
)
{
    if (!pending_sample_.has_value()) {
        throw std::logic_error(
            "No control-step log sample is awaiting completion."
        );
    }

    const Eigen::Index joint_count = joint_limits_.position.lower.size();
    validateJointVector(
        actual_joint_acceleration,
        joint_count,
        "Actual joint acceleration"
    );
    validateJointVector(
        actual_actuator_torque,
        joint_count,
        "Actual actuator torque"
    );

    pending_sample_->actual_joint_acceleration = actual_joint_acceleration;
    pending_sample_->actual_actuator_torque = actual_actuator_torque;

    updateConstraintSummary(
        actual_joint_acceleration,
        joint_limits_.acceleration,
        summary_.peak_actual_acceleration_utilization,
        summary_.actual_acceleration_violation_count
    );
    updateConstraintSummary(
        actual_actuator_torque,
        joint_limits_.torque,
        summary_.peak_actual_torque_utilization,
        summary_.actual_torque_violation_count
    );

    for (Eigen::Index index = 0; index < joint_count; ++index) {
        const double commanded =
            pending_sample_->commanded_joint_acceleration(index);
        if (std::isfinite(commanded)) {
            updatePeak(
                summary_.peak_acceleration_tracking_error(index),
                std::abs(commanded - actual_joint_acceleration(index))
            );
        }
    }

    ++summary_.sample_count;
    if (mode_ == ExperimentLogMode::Analysis) {
        samples_.push_back(std::move(*pending_sample_));
    }
    pending_sample_.reset();
}

void ExperimentLog::setActualHocbfPhi2(
    const std::array<double, kHOCBFLinkCount>& phi2_actual_by_link
)
{
    if (!pending_sample_.has_value()) {
        throw std::logic_error(
            "No control-step log sample is awaiting completion."
        );
    }
    pending_sample_->hocbf_phi2_actual_m_s2_by_link = phi2_actual_by_link;
}

void ExperimentLog::setTorqueCompensationCommand(
    const Eigen::VectorXd& nominal_torque,
    const Eigen::VectorXd& applied_torque,
    const Eigen::VectorXd& applied_residual_torque
)
{
    if (!pending_sample_.has_value()) {
        throw std::logic_error("No control-step log sample is awaiting completion.");
    }
    if (
        nominal_torque.size() != joint_limits_.position.lower.size()
        || applied_torque.size() != joint_limits_.position.lower.size()
        || applied_residual_torque.size() != joint_limits_.position.lower.size()
        || !nominal_torque.allFinite()
        || !applied_torque.allFinite()
        || !applied_residual_torque.allFinite()
    ) {
        throw std::invalid_argument("Torque compensation diagnostics must be finite seven-DOF vectors.");
    }
    pending_sample_->nominal_torque = nominal_torque;
    pending_sample_->applied_torque = applied_torque;
    pending_sample_->applied_residual_torque = applied_residual_torque;
    pending_sample_->applied_residual_norm_nm = applied_residual_torque.norm();
}

void ExperimentLog::setTorqueCompensationResidual(
    const Eigen::VectorXd& measured_residual_torque,
    const Eigen::VectorXd& filtered_residual_torque
)
{
    if (!pending_sample_.has_value()) {
        throw std::logic_error("No control-step log sample is awaiting completion.");
    }
    if (
        measured_residual_torque.size() != joint_limits_.position.lower.size()
        || filtered_residual_torque.size() != joint_limits_.position.lower.size()
    ) {
        throw std::invalid_argument("Torque residual diagnostics have inconsistent dimensions.");
    }
    pending_sample_->measured_residual_torque = measured_residual_torque;
    pending_sample_->filtered_residual_torque = filtered_residual_torque;
    pending_sample_->measured_residual_norm_nm = measured_residual_torque.allFinite()
        ? measured_residual_torque.norm()
        : std::numeric_limits<double>::quiet_NaN();
}

void ExperimentLog::finish()
{
    if (finished_) {
        return;
    }
    if (pending_sample_.has_value()) {
        throw std::logic_error(
            "Cannot finish an experiment with an incomplete log sample."
        );
    }
    if (mode_ == ExperimentLogMode::Analysis) {
        writeCsv();
    }
    writeSummary();
    finished_ = true;
}

void ExperimentLog::writeCsv() const
{
    std::ofstream output;
    openFreshLog(output, log_path_);
    output << std::setprecision(10) << "time";

    const Eigen::Index joint_count = joint_limits_.position.lower.size();
    const char* groups[] = {
        "q_",
        "dq_",
        "actual_qdd_",
        "commanded_tau_",
        "actual_actuator_tau_",
        "commanded_qdd_"
    };
    for (const char* group : groups) {
        for (Eigen::Index index = 0; index < joint_count; ++index) {
            output << ',' << group << index + 1;
        }
    }
    for (const char* group : {
        "nominal_tau_", "applied_tau_", "measured_residual_tau_",
        "filtered_residual_tau_", "applied_residual_tau_"
    }) {
        for (Eigen::Index index = 0; index < joint_count; ++index) {
            output << ',' << group << index + 1;
        }
    }
    output << ",solver_time_us,solver_status"
           << ",control_step_time_us"
           << ",scalar_clearance_derivative_time_us"
           << ",scalar_clearance_gradient_nonconvergence_count"
           << ",scalar_clearance_drift_nonconvergence_count"
           << ",evaluate_link_point_kinematics_time_us"
           << ",hocbf_constraint_construction_time_us"
           << ",analytical_closest_parameter_extraction_time_us"
           << ",analytical_feature_classification_time_us"
           << ",analytical_cached_endpoint_kinematics_access_time_us"
           << ",analytical_interpolation_time_us"
           << ",analytical_derivative_perturbation_checks_time_us"
           << ",nominal_qp_solve_time_us"
           << ",fallback_qp_solve_time_us"
           << ",collision_sphere_hocbf_evaluation_time_us"
           << ",active_collision_sphere_count,active_link_count"
           << ",numerical_link_point_slow_path_count"
           << ",numerical_link_point_fallback_count"
           << ",fallback_activated"
           << ",measured_residual_norm_nm,applied_residual_norm_nm"
           << ",minimum_evaluated_clearance_m"
           << ",minimum_hocbf_h_m"
           << ",minimum_hocbf_psi1_m_s"
           << ",minimum_hocbf_phi2_m_s2"
           << ",critical_clearance_link_index"
           << ",critical_clearance_sphere_index"
           << ",critical_clearance_obstacle_index"
           << ",critical_hocbf_link_index"
           << ",critical_hocbf_sphere_index"
           << ",critical_hocbf_obstacle_index"
           << ",critical_hocbf_psi1_link_index"
           << ",critical_hocbf_psi1_sphere_index"
           << ",critical_hocbf_psi1_obstacle_index";
    for (std::size_t link = 0; link < kHOCBFLinkCount; ++link) {
        output << ",hocbf_h_link" << link + 1 << "_m"
               << ",hocbf_psi1_link" << link + 1 << "_m_s"
               << ",hocbf_phi2_commanded_link" << link + 1 << "_m_s2"
               << ",hocbf_phi2_actual_link" << link + 1 << "_m_s2";
    }
    output << ",maximum_hocbf_constraint_violation_m_s2\n";

    for (const ControlStepLogSample& sample : samples_) {
        output << sample.time;
        writeVector(output, sample.joint_state.position);
        writeVector(output, sample.joint_state.velocity);
        writeVector(output, sample.actual_joint_acceleration);
        writeVector(output, sample.commanded_torque);
        writeVector(output, sample.actual_actuator_torque);
        writeVector(output, sample.commanded_joint_acceleration);
        writeVector(output, sample.nominal_torque);
        writeVector(output, sample.applied_torque);
        writeVector(output, sample.measured_residual_torque);
        writeVector(output, sample.filtered_residual_torque);
        writeVector(output, sample.applied_residual_torque);
        output << ',' << sample.solver_time_us
               << ',' << sample.solver_status
               << ',' << sample.control_step_time_us
               << ',' << sample.scalar_clearance_derivative_time_us
               << ',' << sample.scalar_clearance_gradient_nonconvergence_count
               << ',' << sample.scalar_clearance_drift_nonconvergence_count
               << ',' << sample.evaluate_link_point_kinematics_time_us
               << ',' << sample.hocbf_constraint_construction_time_us
               << ',' << sample.analytical_closest_parameter_extraction_time_us
               << ',' << sample.analytical_feature_classification_time_us
               << ',' << sample.analytical_cached_endpoint_kinematics_access_time_us
               << ',' << sample.analytical_interpolation_time_us
               << ',' << sample.analytical_derivative_perturbation_checks_time_us
           << ',' << sample.nominal_qp_solve_time_us
               << ',' << sample.fallback_qp_solve_time_us
               << ',' << sample.collision_sphere_hocbf_evaluation_time_us
               << ',' << sample.active_collision_sphere_count
               << ',' << sample.active_link_count
               << ',' << sample.numerical_link_point_slow_path_count
               << ',' << sample.numerical_link_point_fallback_count
               << ',' << sample.fallback_activated
               << ',' << sample.measured_residual_norm_nm
               << ',' << sample.applied_residual_norm_nm
               << ',' << sample.minimum_evaluated_clearance_m
               << ',' << sample.minimum_hocbf_h_m
               << ',' << sample.minimum_hocbf_psi1_m_s
               << ',' << sample.minimum_hocbf_phi2_m_s2
               << ',' << sample.critical_clearance_link_index
               << ',' << sample.critical_clearance_sphere_index
               << ',' << sample.critical_clearance_obstacle_index
               << ',' << sample.critical_hocbf_link_index;
        output << ',' << sample.critical_hocbf_sphere_index;
        output << ',' << sample.critical_hocbf_obstacle_index;
        output << ',' << sample.critical_hocbf_psi1_link_index
               << ',' << sample.critical_hocbf_psi1_sphere_index
               << ',' << sample.critical_hocbf_psi1_obstacle_index;
        for (std::size_t link = 0; link < kHOCBFLinkCount; ++link) {
            output << ',' << sample.hocbf_h_m_by_link[link]
                   << ',' << sample.hocbf_psi1_m_s_by_link[link]
                   << ',' << sample.hocbf_phi2_commanded_m_s2_by_link[link]
                   << ',' << sample.hocbf_phi2_actual_m_s2_by_link[link];
        }
        output << ',' << sample.maximum_hocbf_constraint_violation_m_s2
               << '\n';
    }
}

void ExperimentLog::writeSummary() const
{
    const std::filesystem::path summary_path =
        sidecarPath(log_path_, ".summary");
    std::ofstream output;
    openFreshLog(output, summary_path);
    output << std::setprecision(17);

    const double sample_count = static_cast<double>(summary_.sample_count);
    const double invalid_value =
        std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d position_rmse_xyz =
        Eigen::Vector3d::Constant(invalid_value);
    Eigen::Vector3d orientation_rmse_xyz =
        Eigen::Vector3d::Constant(invalid_value);
    if (summary_.sample_count > 0) {
        position_rmse_xyz =
            (summary_.position_error_squared_sum / sample_count)
                .cwiseSqrt();
        orientation_rmse_xyz =
            (summary_.orientation_error_squared_sum / sample_count)
                .cwiseSqrt();
    }
    const double position_rmse_norm = summary_.sample_count > 0
        ? std::sqrt(
            summary_.position_error_squared_sum.sum() / sample_count
        )
        : invalid_value;
    const double orientation_rmse_norm = summary_.sample_count > 0
        ? std::sqrt(
            summary_.orientation_error_squared_sum.sum() / sample_count
        )
        : invalid_value;
    const Eigen::Vector3d position_rmse_xyz_mm =
        position_rmse_xyz * 1000.0;
    const double solver_time_mean = summary_.solver_sample_count > 0
        ? summary_.solver_time_sum_us
            / static_cast<double>(summary_.solver_sample_count)
        : std::numeric_limits<double>::quiet_NaN();
    const auto mean = [sample_count](const double sum) {
        return sample_count > 0.0
            ? sum / sample_count
            : std::numeric_limits<double>::quiet_NaN();
    };

    output << "sample_count=" << summary_.sample_count << '\n'
           << "position_rmse_norm_m=" << position_rmse_norm << '\n'
           << "position_rmse_xyz_m="
           << metadataValue(position_rmse_xyz) << '\n'
           << "orientation_rmse_norm_rad=" << orientation_rmse_norm << '\n'
           << "orientation_rmse_xyz_rad="
           << metadataValue(orientation_rmse_xyz) << '\n'
           << "minimum_joint_limit_margin_rad="
           << metadataValue(summary_.minimum_joint_limit_margin) << '\n'
           << "peak_commanded_acceleration_utilization="
           << metadataValue(summary_.peak_commanded_acceleration_utilization) << '\n'
           << "peak_actual_acceleration_utilization="
           << metadataValue(summary_.peak_actual_acceleration_utilization) << '\n'
           << "peak_commanded_torque_utilization="
           << metadataValue(summary_.peak_commanded_torque_utilization) << '\n'
           << "peak_actual_torque_utilization="
           << metadataValue(summary_.peak_actual_torque_utilization) << '\n'
           << "peak_acceleration_tracking_error_rad_s2="
           << metadataValue(summary_.peak_acceleration_tracking_error) << '\n'
           << "commanded_acceleration_violation_count="
           << matrixMetadataValue(summary_.commanded_acceleration_violation_count) << '\n'
           << "actual_acceleration_violation_count="
           << matrixMetadataValue(summary_.actual_acceleration_violation_count) << '\n'
           << "commanded_torque_violation_count="
           << matrixMetadataValue(summary_.commanded_torque_violation_count) << '\n'
           << "actual_torque_violation_count="
           << matrixMetadataValue(summary_.actual_torque_violation_count) << '\n'
           << "solver_failure_count=" << summary_.solver_failure_count << '\n'
           << "solver_time_mean_us=" << solver_time_mean << '\n'
           << "solver_time_max_us=" << summary_.solver_time_max_us << '\n'
           << "control_step_time_mean_us="
           << mean(summary_.control_step_time_sum_us) << '\n'
           << "control_step_time_max_us="
           << summary_.control_step_time_max_us << '\n'
           << "scalar_clearance_derivative_time_mean_us="
           << mean(summary_.scalar_clearance_derivative_time_sum_us) << '\n'
           << "scalar_clearance_derivative_time_max_us="
           << summary_.scalar_clearance_derivative_time_max_us << '\n'
           << "scalar_clearance_gradient_nonconvergence_count_mean="
           << mean(summary_.scalar_clearance_gradient_nonconvergence_count_sum)
           << '\n'
           << "scalar_clearance_gradient_nonconvergence_count_max="
           << summary_.scalar_clearance_gradient_nonconvergence_count_max
           << '\n'
           << "scalar_clearance_drift_nonconvergence_count_mean="
           << mean(summary_.scalar_clearance_drift_nonconvergence_count_sum)
           << '\n'
           << "scalar_clearance_drift_nonconvergence_count_max="
           << summary_.scalar_clearance_drift_nonconvergence_count_max
           << '\n'
           << "evaluate_link_point_kinematics_time_mean_us="
           << mean(summary_.evaluate_link_point_kinematics_time_sum_us) << '\n'
           << "evaluate_link_point_kinematics_time_max_us="
           << summary_.evaluate_link_point_kinematics_time_max_us << '\n'
           << "hocbf_constraint_construction_time_mean_us="
           << mean(summary_.hocbf_constraint_construction_time_sum_us) << '\n'
           << "hocbf_constraint_construction_time_max_us="
           << summary_.hocbf_constraint_construction_time_max_us << '\n'
           << "analytical_closest_parameter_extraction_time_mean_us="
           << mean(summary_.analytical_closest_parameter_extraction_time_sum_us)
           << '\n'
           << "analytical_closest_parameter_extraction_time_max_us="
           << summary_.analytical_closest_parameter_extraction_time_max_us
           << '\n'
           << "analytical_feature_classification_time_mean_us="
           << mean(summary_.analytical_feature_classification_time_sum_us)
           << '\n'
           << "analytical_feature_classification_time_max_us="
           << summary_.analytical_feature_classification_time_max_us << '\n'
           << "analytical_cached_endpoint_kinematics_access_time_mean_us="
           << mean(summary_.analytical_cached_endpoint_kinematics_access_time_sum_us)
           << '\n'
           << "analytical_cached_endpoint_kinematics_access_time_max_us="
           << summary_.analytical_cached_endpoint_kinematics_access_time_max_us
           << '\n'
           << "analytical_interpolation_time_mean_us="
           << mean(summary_.analytical_interpolation_time_sum_us) << '\n'
           << "analytical_interpolation_time_max_us="
           << summary_.analytical_interpolation_time_max_us << '\n'
           << "analytical_derivative_perturbation_checks_time_mean_us="
           << mean(summary_.analytical_derivative_perturbation_checks_time_sum_us)
           << '\n'
           << "analytical_derivative_perturbation_checks_time_max_us="
           << summary_.analytical_derivative_perturbation_checks_time_max_us
           << '\n'
           << "numerical_link_point_slow_path_count_mean="
           << mean(summary_.numerical_link_point_slow_path_count_sum) << '\n'
           << "numerical_link_point_slow_path_count_max="
           << summary_.numerical_link_point_slow_path_count_max << '\n'
           << "nominal_qp_solve_time_mean_us="
           << mean(summary_.nominal_qp_solve_time_sum_us) << '\n'
           << "nominal_qp_solve_time_max_us="
           << summary_.nominal_qp_solve_time_max_us << '\n'
           << "fallback_qp_solve_time_mean_us="
           << mean(summary_.fallback_qp_solve_time_sum_us) << '\n'
           << "fallback_qp_solve_time_max_us="
           << summary_.fallback_qp_solve_time_max_us << '\n'
           << "collision_sphere_hocbf_evaluation_time_mean_us="
           << mean(summary_.collision_sphere_hocbf_evaluation_time_sum_us)
           << '\n'
           << "collision_sphere_hocbf_evaluation_time_max_us="
           << summary_.collision_sphere_hocbf_evaluation_time_max_us << '\n'
           << "active_collision_sphere_count_mean="
           << mean(summary_.active_collision_sphere_count_sum) << '\n'
           << "active_collision_sphere_count_max="
           << summary_.active_collision_sphere_count_max << '\n'
           << "active_link_count_mean="
           << mean(summary_.active_link_count_sum) << '\n'
           << "active_link_count_max="
           << summary_.active_link_count_max << '\n'
           << "numerical_link_point_fallback_count_mean="
           << mean(summary_.numerical_link_point_fallback_count_sum) << '\n'
           << "numerical_link_point_fallback_count_max="
           << summary_.numerical_link_point_fallback_count_max << '\n'
           << "fallback_activation_count="
           << summary_.fallback_activation_count << '\n';

    std::cout << "Experiment summary: " << summary_path << '\n'
              << "  samples = " << summary_.sample_count << '\n'
              << "  control_step_mean = "
              << mean(summary_.control_step_time_sum_us) << " us\n"
              << "  scalar_clearance_derivative_mean = "
              << mean(summary_.scalar_clearance_derivative_time_sum_us)
              << " us\n"
              << "  scalar_clearance_gradient_nonconvergences_mean = "
              << mean(summary_.scalar_clearance_gradient_nonconvergence_count_sum)
              << '\n'
              << "  scalar_clearance_drift_nonconvergences_mean = "
              << mean(summary_.scalar_clearance_drift_nonconvergence_count_sum)
              << '\n'
              << "  evaluate_link_point_kinematics_mean = "
              << mean(summary_.evaluate_link_point_kinematics_time_sum_us)
              << " us\n"
              << "  hocbf_constraint_construction_mean = "
              << mean(summary_.hocbf_constraint_construction_time_sum_us)
              << " us\n"
              << "  analytical_parameter_extraction_mean = "
              << mean(summary_.analytical_closest_parameter_extraction_time_sum_us)
              << " us\n"
              << "  analytical_feature_classification_mean = "
              << mean(summary_.analytical_feature_classification_time_sum_us)
              << " us\n"
              << "  analytical_cached_endpoint_access_mean = "
              << mean(summary_.analytical_cached_endpoint_kinematics_access_time_sum_us)
              << " us\n"
              << "  analytical_interpolation_mean = "
              << mean(summary_.analytical_interpolation_time_sum_us)
              << " us\n"
              << "  analytical_derivative_checks_mean = "
              << mean(summary_.analytical_derivative_perturbation_checks_time_sum_us)
              << " us\n"
              << "  numerical_link_point_slow_paths_mean = "
              << mean(summary_.numerical_link_point_slow_path_count_sum)
              << '\n'
              << "  nominal_qp_solve_mean = "
              << mean(summary_.nominal_qp_solve_time_sum_us) << " us\n"
              << "  fallback_qp_solve_mean = "
              << mean(summary_.fallback_qp_solve_time_sum_us) << " us\n"
              << "  collision_sphere_hocbf_evaluation_mean = "
              << mean(summary_.collision_sphere_hocbf_evaluation_time_sum_us)
              << " us\n"
              << "  active_collision_spheres_mean = "
              << mean(summary_.active_collision_sphere_count_sum) << '\n'
              << "  active_links_mean = "
              << mean(summary_.active_link_count_sum) << '\n'
              << "  numerical_link_point_fallbacks_mean = "
              << mean(summary_.numerical_link_point_fallback_count_sum)
              << '\n'
              << "  fallback_activations = "
              << summary_.fallback_activation_count << '\n'
              << "  position_rmse_norm = "
              << position_rmse_norm * 1000.0 << " mm\n"
              << "  position_rmse_xyz = "
              << metadataValue(position_rmse_xyz_mm) << " mm\n"
              << "  orientation_rmse_norm = "
              << orientation_rmse_norm << " rad\n"
              << "  orientation_rmse_xyz = "
              << metadataValue(orientation_rmse_xyz) << " rad\n";
}

Eigen::VectorXd unavailableJointValues(
    const Eigen::Index joint_count
)
{
    return Eigen::VectorXd::Constant(
        joint_count,
        std::numeric_limits<double>::quiet_NaN()
    );
}

std::string metadataValue(const Eigen::VectorXd& values)
{
    return matrixMetadataValue(values);
}

std::string metadataValue(const Eigen::Vector3d& values)
{
    return matrixMetadataValue(values);
}

std::string metadataValue(const Eigen::Matrix3d& values)
{
    return matrixMetadataValue(values);
}

std::string metadataValue(const Eigen::Vector2d& values)
{
    return matrixMetadataValue(values);
}

std::string metadataValue(const double value)
{
    std::ostringstream output;
    output << std::setprecision(17) << value;
    return output.str();
}

std::string metadataValue(const ExperimentLogMode mode)
{
    return mode == ExperimentLogMode::Analysis
        ? "analysis"
        : "summary";
}

void writeExperimentMetadata(
    const std::filesystem::path& log_path,
    const ExperimentMetadata& metadata
)
{
    std::ofstream output;
    openFreshLog(
        output,
        sidecarPath(log_path, ".metadata")
    );
    for (const auto& [key, value] : metadata) {
        output << key << '=' << value << '\n';
    }
}

ExperimentMetadata makeCommonExperimentMetadata(
    const ExperimentConfig& config,
    const robot::JointLimits& joint_limits,
    const Eigen::Matrix3d& desired_orientation,
    const std::string& controller_name,
    const double control_timestep
)
{
    return {
        {"format_version", "6"},
        {"controller_name", controller_name},
        {"model_path", config.model_path.string()},
        {"control_period_s", metadataValue(control_timestep)},
        {"simulation_timestep_s", metadataValue(control_timestep)},
        {"joint_position_lower_rad", metadataValue(joint_limits.position.lower)},
        {"joint_position_upper_rad", metadataValue(joint_limits.position.upper)},
        {"joint_velocity_lower_rad_s", metadataValue(joint_limits.velocity.lower)},
        {"joint_velocity_upper_rad_s", metadataValue(joint_limits.velocity.upper)},
        {"joint_acceleration_lower_rad_s2", metadataValue(joint_limits.acceleration.lower)},
        {"joint_acceleration_upper_rad_s2", metadataValue(joint_limits.acceleration.upper)},
        {"joint_torque_lower_nm", metadataValue(joint_limits.torque.lower)},
        {"joint_torque_upper_nm", metadataValue(joint_limits.torque.upper)},
        {"trajectory_type", "home_centered_ellipse"},
        {"trajectory_angular_frequency_rad_s", metadataValue(config.angular_frequency)},
        {"ellipse_axes_length_m", metadataValue(config.ellipse_axes_length)},
        {"ellipse_shift_distances_m", metadataValue(config.ellipse_shift_distances)},
        {"ellipse_rotation_degrees", metadataValue(config.ellipse_rotation_degrees)},
        {"initial_joint_configuration_rad", metadataValue(config.home_configuration)},
        {"fixed_orientation_reference", metadataValue(desired_orientation)},
        {"jacobian_row_order", "angular_linear"},
        {"sample_state_timing", "pre_integration"},
        {"sample_actual_dynamics_timing", "post_mj_step2"},
        {"actual_joint_acceleration_source", "qacc[dof_adr]"},
        {"actual_actuator_torque_source", "qfrc_actuator[dof_adr]"},
        {"logging_mode", metadataValue(config.log_mode)},
        {"logging_frequency_hz", metadataValue(1.0 / control_timestep)},
        {"constraint_violation_tolerance", metadataValue(1e-5)}
    };
}

trajectory::EllipseTrajectory makeHomeCenteredEllipse(
    fr3::Fr3Mujoco& robot,
    const Eigen::VectorXd& home_configuration,
    double angular_frequency,
    const Eigen::Vector2d& ellipse_axes_length,
    const Eigen::Vector3d& ellipse_shift_distances,
    const Eigen::Vector3d& ellipse_rotation_degrees
)
{
    const auto home_kinematics = robot.evaluateKinematics(home_configuration);

    const double degrees_to_radians = std::numbers::pi / 180.0;
    const Eigen::AngleAxisd rotation_x(
        ellipse_rotation_degrees(0) * degrees_to_radians,
        Eigen::Vector3d::UnitX());
    const Eigen::AngleAxisd rotation_y(
        ellipse_rotation_degrees(1) * degrees_to_radians,
        Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd rotation_z(
        ellipse_rotation_degrees(2) * degrees_to_radians,
        Eigen::Vector3d::UnitZ());

    const Eigen::Matrix3d offset_orientation = (rotation_x * rotation_y * rotation_z).toRotationMatrix();
    const Eigen::Matrix3d anchor_orientation = home_kinematics.T_ee.block<3, 3>(0, 0);
    const Eigen::Matrix3d ellipse_orientation = anchor_orientation * offset_orientation;

    const Eigen::Vector3d ellipse_center = home_kinematics.T_ee.block<3, 1>(0, 3) + ellipse_shift_distances;

    return trajectory::EllipseTrajectory(
        angular_frequency,
        ellipse_axes_length,
        ellipse_orientation,
        ellipse_center
    );
}

void openFreshLog(
    std::ofstream& log_file,
    const std::filesystem::path& log_path
)
{
    if (log_file.is_open()) {
        log_file.close();
    }
    log_file.clear();
    if (!log_path.parent_path().empty()) {
        std::filesystem::create_directories(
            log_path.parent_path()
        );
    }
    log_file.open(
        log_path,
        std::ios::out | std::ios::trunc
    );
    if (!log_file) {
        throw std::runtime_error(
            "Failed to open log file: "
            + log_path.string()
        );
    }
}

CartesianLogSample collectCartesianLogSample(
    fr3::Fr3Mujoco& robot,
    const trajectory::CartesianReference& reference,
    const double simulation_time,
    const double jacobian_relative_tolerance
)
{
    CartesianLogSample sample;
    sample.simulation_time = simulation_time;
    sample.joint_state = {robot.q(), robot.dq()};
    sample.actual_joint_acceleration = robot.ddq();
    sample.reference = reference;

    const auto kinematics = robot.evaluateKinematics(
        sample.joint_state.position
    );
    sample.transformation = kinematics.T_ee;

    const robot::CartesianState cartesian_state = robot::makeCartesianState(
        kinematics.T_ee,
        kinematics.cartesian_jacobian,
        sample.joint_state.velocity
    );
    sample.task_error = tasks::computeCartesianError(
        sample.reference,
        cartesian_state
    );
    sample.jacobian_diagnostics = diagnostics::analyzeJacobian(
        kinematics.cartesian_jacobian,
        jacobian_relative_tolerance
    );
    return sample;
}

void writeCartesianLogHeader(
    std::ostream& output,
    const Eigen::Index joint_count
)
{
    output << "time";
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            output << ",T_" << row << column;
        }
    }
    for (Eigen::Index index = 0; index < joint_count; ++index) {
        output << ",current_q" << index + 1;
    }
    for (Eigen::Index index = 0; index < joint_count; ++index) {
        output << ",current_dq" << index + 1;
    }
    for (Eigen::Index index = 0; index < joint_count; ++index) {
        output << ",current_ddq" << index + 1;
    }
    for (int index = 0; index < 3; ++index) {
        output << ",cartesian_target" << index + 1;
    }
    output << ",orientation_error_x"
           << ",orientation_error_y"
           << ",orientation_error_z"
           << ",orientation_error_norm";
}

void writeCartesianLogSample(
    std::ostream& output,
    const CartesianLogSample& sample
)
{
    output << sample.simulation_time;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            output << "," << sample.transformation(row, column);
        }
    }
    for (Eigen::Index index = 0;
         index < sample.joint_state.position.size();
         ++index) {
        output << "," << sample.joint_state.position(index);
    }
    for (Eigen::Index index = 0;
         index < sample.joint_state.velocity.size();
         ++index) {
        output << "," << sample.joint_state.velocity(index);
    }
    for (Eigen::Index index = 0;
         index < sample.actual_joint_acceleration.size();
         ++index) {
        output << "," << sample.actual_joint_acceleration(index);
    }
    for (int index = 0; index < 3; ++index) {
        output << "," << sample.reference.position(index);
    }
    for (int index = 0; index < 3; ++index) {
        output << "," << sample.task_error.orientation(index);
    }
    output << "," << sample.task_error.orientation.norm();
}

void writeJacobianDiagnosticsLogHeader(std::ostream& output)
{
    output << ",min_singular_value"
           << ",max_singular_value"
           << ",condition_number"
           << ",manipulability";
}

void writeJacobianDiagnosticsLogSample(
    std::ostream& output,
    const diagnostics::JacobianDiagnostics& jacobian_diagnostics
)
{
    output << "," << jacobian_diagnostics.min_singular_value
           << "," << jacobian_diagnostics.max_singular_value
           << "," << jacobian_diagnostics.condition_number
           << "," << jacobian_diagnostics.manipulability;
}

namespace {

template<typename Trajectory>
std::vector<mjvGeom> makeTrajectoryOverlayGeometries(
    const Trajectory& trajectory,
    const double duration,
    const std::size_t segment_count
)
{
    if (segment_count == 0) {
        throw std::invalid_argument(
            "Trajectory overlay requires at least one segment."
        );
    }

    std::vector<mjvGeom> geometries(segment_count);

    const float rgba[4] = {0.2f, 0.8f, 0.2f, 1.0f};

    for (std::size_t index = 0; index < segment_count; ++index) 
    {
        const double first_time =
            duration * static_cast<double>(index) / static_cast<double>(segment_count);
        const double second_time =
            duration * static_cast<double>(index + 1) / static_cast<double>(segment_count);

        const auto first_point = trajectory.sample(first_time);
        const auto second_point = trajectory.sample(second_time);

        mjtNum from[3] = {first_point.position(0), first_point.position(1), first_point.position(2)};

        mjtNum to[3] = {second_point.position(0), second_point.position(1), second_point.position(2)};

        mjv_initGeom(&geometries[index], mjGEOM_LINE, nullptr, nullptr, nullptr, rgba);
        mjv_connector(&geometries[index], mjGEOM_LINE, 1.0, from, to);
    }

    return geometries;
}

}  // namespace

TrajectoryOverlay::TrajectoryOverlay(
    const trajectory::EllipseTrajectory& trajectory,
    const std::size_t segment_count
)
    : geometries_(makeTrajectoryOverlayGeometries(
          trajectory,
          trajectory.period(),
          segment_count))
{
}

TrajectoryOverlay::TrajectoryOverlay(
    const trajectory::EllipseArcTrajectory& trajectory,
    const std::size_t segment_count
)
    : geometries_(makeTrajectoryOverlayGeometries(
          trajectory,
          trajectory.period() * 0.5,
          segment_count))
{
}

TrajectoryOverlay::TrajectoryOverlay(
    const trajectory::LinearOscillationTrajectory& trajectory,
    const std::size_t segment_count
)
    : geometries_(makeTrajectoryOverlayGeometries(
          trajectory,
          trajectory.period() * 0.5,
          segment_count))
{
}

void TrajectoryOverlay::draw(
    mjvScene* scene
) const
{
    if (scene == nullptr) {
        throw std::invalid_argument("Trajectory overlay requires a valid scene.");
    }

    for (const mjvGeom& geometry : geometries_) {
        if (scene->ngeom >= scene->maxgeom) {
            break;
        }

        scene->geoms[scene->ngeom] = geometry;
        ++scene->ngeom;
    }
}

}  // namespace experiments
