#include "experiments/hocbf_experiment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "math/collision_geometry.hpp"
#include "robot/robot_state.hpp"

namespace experiments {

namespace {

Eigen::Matrix3d ellipseOrientation(
    const Eigen::Matrix3d& home_orientation,
    const Eigen::Vector3d& rotation_degrees
)
{
    const double degrees_to_radians = std::numbers::pi / 180.0;
    const Eigen::AngleAxisd rotation_x(
        rotation_degrees(0) * degrees_to_radians,
        Eigen::Vector3d::UnitX()
    );
    const Eigen::AngleAxisd rotation_y(
        rotation_degrees(1) * degrees_to_radians,
        Eigen::Vector3d::UnitY()
    );
    const Eigen::AngleAxisd rotation_z(
        rotation_degrees(2) * degrees_to_radians,
        Eigen::Vector3d::UnitZ()
    );
    return home_orientation
        * (rotation_x * rotation_y * rotation_z).toRotationMatrix();
}

trajectory::EllipseArcTrajectory makeHomeStartedEllipseArc(
    const fr3::Fr3Mujoco& robot,
    const HocbfExperimentConfig& config
)
{
    const auto home_kinematics = robot.evaluateKinematics(
        config.home_configuration
    );
    const Eigen::Vector3d home_position =
        home_kinematics.T_ee.block<3, 1>(0, 3);
    const Eigen::Matrix3d orientation = ellipseOrientation(
        home_kinematics.T_ee.block<3, 3>(0, 0),
        config.ellipse_arc_rotation_degrees
    );
    const Eigen::Vector3d local_start(
        config.ellipse_arc_axes_length(0)
            * std::cos(config.ellipse_arc_start_angle),
        config.ellipse_arc_axes_length(1)
            * std::sin(config.ellipse_arc_start_angle),
        0.0
    );
    const Eigen::Vector3d center = home_position
        + config.ellipse_arc_center_shift
        - orientation * local_start;

    return trajectory::EllipseArcTrajectory(
        config.ellipse_arc_angular_speed,
        config.ellipse_arc_axes_length,
        orientation,
        center,
        config.ellipse_arc_start_angle,
        config.ellipse_arc_end_angle
    );
}

trajectory::LinearOscillationTrajectory makeHomeStartedLine(
    const fr3::Fr3Mujoco& robot,
    const HocbfExperimentConfig& config
)
{
    const Eigen::Vector3d start_position = robot.evaluateKinematics(
        config.home_configuration
    ).T_ee.block<3, 1>(0, 3);

    return trajectory::LinearOscillationTrajectory(
        config.linear_cycle_period,
        start_position,
        start_position + config.linear_displacement
    );
}

trajectory::HoldPoseTrajectory makeHomePoseHold(
    const fr3::Fr3Mujoco& robot,
    const HocbfExperimentConfig& config
)
{
    const auto home_kinematics = robot.evaluateKinematics(
        config.home_configuration
    );
    return trajectory::HoldPoseTrajectory(
        home_kinematics.T_ee.block<3, 1>(0, 3),
        home_kinematics.T_ee.block<3, 3>(0, 0)
    );
}

HocbfTrajectory makeHocbfTrajectory(
    fr3::Fr3Mujoco& robot,
    const HocbfExperimentConfig& config
)
{
    switch (config.trajectory_type) {
        case HocbfTrajectoryType::Ellipse:
            return makeHomeCenteredEllipse(
                robot,
                config.home_configuration,
                config.angular_frequency,
                config.ellipse_axes_length,
                config.ellipse_shift_distances,
                config.ellipse_rotation_degrees
            );
        case HocbfTrajectoryType::EllipseArc:
            return makeHomeStartedEllipseArc(robot, config);
        case HocbfTrajectoryType::Linear:
            return makeHomeStartedLine(robot, config);
        case HocbfTrajectoryType::Hold:
            return makeHomePoseHold(robot, config);
    }
    throw std::invalid_argument("Unknown HOCBF trajectory type.");
}

std::optional<TrajectoryOverlay> makeTrajectoryOverlay(
    const HocbfTrajectory& trajectory
)
{
    if (const auto* ellipse =
            std::get_if<trajectory::EllipseTrajectory>(&trajectory)) {
        return TrajectoryOverlay(*ellipse);
    }
    if (const auto* arc =
            std::get_if<trajectory::EllipseArcTrajectory>(&trajectory)) {
        return TrajectoryOverlay(*arc);
    }
    if (const auto* line =
            std::get_if<trajectory::LinearOscillationTrajectory>(&trajectory)) {
        return TrajectoryOverlay(*line);
    }
    return std::nullopt;
}

trajectory::CartesianReference sampleTrajectory(
    const HocbfTrajectory& trajectory,
    const double simulation_time
)
{
    return std::visit([simulation_time](const auto& selected_trajectory) {
        return selected_trajectory.sample(simulation_time);
    }, trajectory);
}

void validateHocbfExperimentConfig(
    const HocbfExperimentConfig& config
)
{
    for (const double radius : config.link_capsule_radii) {
        if (!std::isfinite(radius) || radius <= 0.0) {
            throw std::invalid_argument(
                "FR3 link capsule radii must be finite and positive."
            );
        }
    }
    if (
        !std::isfinite(config.broad_phase_threshold) ||
        !std::isfinite(config.activation_threshold) ||
        !std::isfinite(config.hocbf.safety_distance) ||
        !std::isfinite(config.hocbf.k1) ||
        !std::isfinite(config.hocbf.k2) ||
        config.broad_phase_threshold < 0.0 ||
        config.activation_threshold < 0.0 ||
        config.hocbf.safety_distance < 0.0 ||
        config.hocbf.k1 <= 0.0 ||
        config.hocbf.k2 <= 0.0 ||
        config.broad_phase_threshold < config.activation_threshold ||
        config.activation_threshold < config.hocbf.safety_distance
    ) {
        throw std::invalid_argument(
            "HOCBF experiment config must define positive HOCBF gains and broad phase >= activation >= safety distance >= 0."
        );
    }
    if (
        config.trajectory_type == HocbfTrajectoryType::EllipseArc &&
        (
            !config.ellipse_arc_axes_length.allFinite() ||
            (config.ellipse_arc_axes_length.array() <= 0.0).any() ||
            !config.ellipse_arc_center_shift.allFinite() ||
            !config.ellipse_arc_rotation_degrees.allFinite() ||
            !std::isfinite(config.ellipse_arc_angular_speed) ||
            !std::isfinite(config.ellipse_arc_start_angle) ||
            !std::isfinite(config.ellipse_arc_end_angle) ||
            config.ellipse_arc_angular_speed <= 0.0 ||
            std::abs(
                config.ellipse_arc_end_angle
                - config.ellipse_arc_start_angle
            ) < 1e-12
        )
    ) {
        throw std::invalid_argument(
            "Ellipse arc config must define positive axes and angular speed, finite geometry, and distinct endpoint angles."
        );
    }
    if (
        config.trajectory_type == HocbfTrajectoryType::Linear &&
        (
            !std::isfinite(config.linear_cycle_period) ||
            !config.linear_displacement.allFinite() ||
            config.linear_cycle_period <= 2.0 ||
            config.linear_displacement.isZero()
        )
    ) {
        throw std::invalid_argument(
            "Linear trajectory config must define a cycle period greater than two seconds and a finite non-zero displacement."
        );
    }
}

}  // namespace

HocbfExperiment::HocbfExperiment(
    fr3::Fr3Mujoco& robot,
    HocbfExperimentConfig config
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
          config_.nullspace_damping,
          config_.enable_hocbf_constraints
              ? static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof)
              : 0
      ),
      trajectory_(makeHocbfTrajectory(robot_, config_)),
      overlay_(makeTrajectoryOverlay(trajectory_)),
      log_(
          config_.log_path,
          config_.log_mode,
          robot_.jointLimits()
      )
{
    validateHocbfExperimentConfig(config_);
}

void HocbfExperiment::onStart()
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
        config_.enable_hocbf_constraints
            ? "Inverse-dynamics QP + HOCBF"
            : "Inverse-dynamics QP (HOCBF ablation baseline)",
        robot_.timeStep()
    );
    if (config_.trajectory_type != HocbfTrajectoryType::Ellipse) {
        std::erase_if(metadata, [](const auto& entry) {
            return entry.first == "trajectory_type" ||
                   entry.first == "trajectory_angular_frequency_rad_s" ||
                   entry.first == "ellipse_axes_length_m" ||
                   entry.first == "ellipse_shift_distances_m" ||
                   entry.first == "ellipse_rotation_degrees";
        });
    }
    if (config_.trajectory_type == HocbfTrajectoryType::Linear) {
        metadata.insert(metadata.end(), {
            {"trajectory_type", "home_started_linear_oscillation"},
            {"linear_cycle_period_s", metadataValue(config_.linear_cycle_period)},
            {"linear_displacement_m", metadataValue(config_.linear_displacement)}
        });
    } else if (config_.trajectory_type == HocbfTrajectoryType::EllipseArc) {
        metadata.insert(metadata.end(), {
            {"trajectory_type", "home_started_ellipse_arc"},
            {
                "ellipse_arc_axes_length_m",
                metadataValue(config_.ellipse_arc_axes_length)
            },
            {
                "ellipse_arc_center_shift_m",
                metadataValue(config_.ellipse_arc_center_shift)
            },
            {
                "ellipse_arc_rotation_degrees",
                metadataValue(config_.ellipse_arc_rotation_degrees)
            },
            {
                "ellipse_arc_angular_speed_rad_s",
                metadataValue(config_.ellipse_arc_angular_speed)
            },
            {
                "ellipse_arc_start_angle_rad",
                metadataValue(config_.ellipse_arc_start_angle)
            },
            {
                "ellipse_arc_end_angle_rad",
                metadataValue(config_.ellipse_arc_end_angle)
            },
            {
                "ellipse_arc_center_semantics",
                "home_position_plus_center_shift_minus_rotated_start_point"
            }
        });
    } else if (config_.trajectory_type == HocbfTrajectoryType::Hold) {
        metadata.push_back({"trajectory_type", "hold_current_pose"});
    }
    Eigen::VectorXd link_capsule_radii(fr3::Fr3Mujoco::kDof);
    for (std::size_t index = 0;
         index < fr3::Fr3Mujoco::kDof;
         ++index) {
        link_capsule_radii(static_cast<Eigen::Index>(index)) =
            config_.link_capsule_radii[index];
    }
    const math::collision::ObstacleGeometry obstacle_geometry =
        robot_.obstacleGeometry();
    metadata.insert(metadata.end(), {
        {
            "controller_type",
            config_.enable_hocbf_constraints
                ? "inverse_dynamics_qp_hocbf"
                : "inverse_dynamics_qp"
        },
        {
            "ablation_group",
            config_.enable_hocbf_constraints ? "qp_hocbf" : "baseline_qp"
        },
        {
            "hocbf_constraints_enabled",
            config_.enable_hocbf_constraints ? "true" : "false"
        },
        {
            "profiling_scope",
            "onControlStep through setTorque, excluding log serialization"
        },
        {"profiling_clock", "steady_clock"},
        {"collision_geometry", "fr3_link_capsules_and_mujoco_obstacle"},
        {"link_capsule_radii_m", metadataValue(link_capsule_radii)},
        {
            "obstacle_type",
            std::string(math::collision::geometryTypeName(
                obstacle_geometry.type
            ))
        },
        {"obstacle_position_m", metadataValue(obstacle_geometry.position)},
        {
            "obstacle_orientation",
            metadataValue(obstacle_geometry.orientation)
        },
        {"obstacle_size_m", metadataValue(obstacle_geometry.size)},
        {"broad_phase_threshold_m", metadataValue(config_.broad_phase_threshold)},
        {"activation_threshold_m", metadataValue(config_.activation_threshold)},
        {"hocbf_safety_distance_m", metadataValue(config_.hocbf.safety_distance)},
        {"hocbf_k1", metadataValue(config_.hocbf.k1)},
        {"hocbf_k2", metadataValue(config_.hocbf.k2)},
        {
            "minimum_evaluated_clearance_scope",
            "links_passing_bounding_sphere_broad_phase"
        },
        {
            "hocbf_raw_metric_scope",
            "h_over_broad_phase_candidates;psi1_and_constraint_violation_over_active_links"
        },
        {
            "hocbf_raw_metrics_computed_when_constraints_disabled",
            "true"
        },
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

void HocbfExperiment::onControlStep(double simulation_time)
{
    const auto control_step_start = std::chrono::steady_clock::now();
    double scalar_clearance_derivative_time_us = 0.0;
    double hocbf_constraint_construction_time_us = 0.0;
    std::size_t active_link_count = 0;
    std::size_t scalar_clearance_gradient_nonconvergence_count = 0;
    std::size_t scalar_clearance_drift_nonconvergence_count = 0;
    HocbfStepMetrics hocbf_metrics;
    latest_profiling_ = ControlStepProfiling{};
    const robot::JointState joint_state{robot_.q(), robot_.dq()};

    auto reference = sampleTrajectory(trajectory_, simulation_time);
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

    const math::collision::ObstacleGeometry obstacle_geometry =
        robot_.obstacleGeometry();

    std::vector<controllers::JointAccelerationLinearConstraint>
        active_constraints;
    active_constraints.reserve(fr3::Fr3Mujoco::kDof);
    std::vector<std::size_t> active_link_indices;
    active_link_indices.reserve(fr3::Fr3Mujoco::kDof);
    latest_hocbf_coefficients_.setZero();
    latest_hocbf_upper_bounds_.setZero();
    latest_hocbf_active_.fill(false);

    for (std::size_t link_index = 0;
         link_index < fr3::Fr3Mujoco::kDof;
         ++link_index) {
        const auto& link_kinematics =
            kinematics.link_kinematics[link_index];
        const math::collision::Capsule link_capsule{
            link_kinematics.endpoints.first,
            link_kinematics.endpoints.second,
            config_.link_capsule_radii[link_index]
        };
        math::collision::validateCapsule(link_capsule);
        if (!math::collision::passesBoundingSphereBroadPhase(
                link_capsule,
                obstacle_geometry,
                config_.broad_phase_threshold)) {
            continue;
        }

        const math::collision::ClosestPoints closest_points =
            math::collision::closestPoints(
                link_capsule,
                obstacle_geometry
            );
        if (
            !std::isfinite(hocbf_metrics.minimum_evaluated_clearance_m) ||
            closest_points.clearance
                < hocbf_metrics.minimum_evaluated_clearance_m
        ) {
            hocbf_metrics.minimum_evaluated_clearance_m =
                closest_points.clearance;
        }
        double h = closest_points.clearance
            - config_.hocbf.safety_distance;
        if (!std::isfinite(hocbf_metrics.minimum_hocbf_h_m)
            || h < hocbf_metrics.minimum_hocbf_h_m) {
            hocbf_metrics.minimum_hocbf_h_m = h;
            hocbf_metrics.critical_hocbf_link_index =
                static_cast<double>(link_index);
        }
        hocbf_metrics.hocbf_h_m_by_link[link_index] = h;
        if (
            closest_points.clearance
            >= config_.activation_threshold
        ) {
            continue;
        }

        const auto scalar_derivative_start =
            std::chrono::steady_clock::now();
        const fr3::Fr3Mujoco::LinkClearanceDerivatives derivatives =
            robot_.evaluateLinkClearanceDerivatives(
                link_index,
                link_capsule.radius,
                obstacle_geometry,
                joint_state.position,
                joint_state.velocity
            );
        scalar_clearance_derivative_time_us +=
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - scalar_derivative_start
            ).count();
        if (!derivatives.gradient_converged) {
            ++scalar_clearance_gradient_nonconvergence_count;
        }
        if (!derivatives.directional_drift_converged) {
            ++scalar_clearance_drift_nonconvergence_count;
        }

        // The active-link values use the same scalar clearance evaluation as
        // the finite-difference derivatives.  This overwrites the broad
        // phase witness value only for the active link.
        const double active_clearance = derivatives.clearance;
        h = active_clearance - config_.hocbf.safety_distance;
        if (
            !std::isfinite(hocbf_metrics.minimum_evaluated_clearance_m) ||
            active_clearance < hocbf_metrics.minimum_evaluated_clearance_m
        ) {
            hocbf_metrics.minimum_evaluated_clearance_m = active_clearance;
        }
        if (!std::isfinite(hocbf_metrics.minimum_hocbf_h_m)
            || h < hocbf_metrics.minimum_hocbf_h_m) {
            hocbf_metrics.minimum_hocbf_h_m = h;
            hocbf_metrics.critical_hocbf_link_index =
                static_cast<double>(link_index);
        }
        hocbf_metrics.hocbf_h_m_by_link[link_index] = h;

        const auto hocbf_constraint_start = std::chrono::steady_clock::now();
        constraints::HocbfInput hocbf_input;
        hocbf_input.h_gradient = derivatives.gradient;
        hocbf_input.h = h;
        hocbf_input.h_dot = derivatives.clearance_rate;
        hocbf_input.second_order_drift = derivatives.directional_drift;

        const double psi1 = derivatives.clearance_rate
            + config_.hocbf.k1 * h;
        if (!std::isfinite(hocbf_metrics.minimum_hocbf_psi1_m_s)
            || psi1 < hocbf_metrics.minimum_hocbf_psi1_m_s) {
            hocbf_metrics.minimum_hocbf_psi1_m_s = psi1;
        }
        hocbf_metrics.hocbf_psi1_m_s_by_link[link_index] = psi1;

        active_constraints.push_back(
            constraints::buildHocbfConstraint(
                hocbf_input,
                config_.hocbf
            )
        );
        active_link_indices.push_back(link_index);
        hocbf_constraint_construction_time_us +=
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - hocbf_constraint_start
        ).count();
        ++active_link_count;
    }

    controllers::JointAccelerationLinearConstraints hocbf_constraints;
    const Eigen::Index active_constraint_count =
        static_cast<Eigen::Index>(active_constraints.size());
    hocbf_constraints.coefficients.resize(
        active_constraint_count,
        static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof)
    );
    hocbf_constraints.upper_bounds.resize(active_constraint_count);
    for (Eigen::Index index = 0; index < active_constraint_count; ++index) {
        hocbf_constraints.coefficients.row(index) =
            active_constraints[static_cast<std::size_t>(index)].coefficients;
        hocbf_constraints.upper_bounds(index) =
            active_constraints[static_cast<std::size_t>(index)].upper_bound;
        const std::size_t link_index = active_link_indices[
            static_cast<std::size_t>(index)
        ];
        latest_hocbf_coefficients_.row(
            static_cast<Eigen::Index>(link_index)
        ) = hocbf_constraints.coefficients.row(index);
        latest_hocbf_upper_bounds_(static_cast<Eigen::Index>(link_index)) =
            hocbf_constraints.upper_bounds(index);
        latest_hocbf_active_[link_index] = true;
    }

    const std::optional<controllers::JointAccelerationLinearConstraints>
        applied_hocbf_constraints = config_.enable_hocbf_constraints
            ? std::optional<controllers::JointAccelerationLinearConstraints>(
                hocbf_constraints
            )
            : std::nullopt;

    latest_control_result_ = controller_.computeControl(
        reference,
        cartesian_state,
        joint_state,
        cartesian_jacobian,
        cartesian_jacobian_dot,
        robot_.massMatrix(),
        robot_.biasCompensation(),
        robot_.timeStep(),
        config_.joint_acceleration_weight,
        applied_hocbf_constraints
    );

    if (active_constraint_count > 0
        && latest_control_result_.joint_acceleration.allFinite()) {
        for (Eigen::Index index = 0; index < active_constraint_count; ++index) {
            // The linear constraint is -gradient(q) qdd <= upper_bound,
            // hence phi2 = gradient(q) qdd + upper_bound.
            const double phi2 =
                -hocbf_constraints.coefficients.row(index).dot(
                    latest_control_result_.joint_acceleration
                ) + hocbf_constraints.upper_bounds(index);
            if (!std::isfinite(hocbf_metrics.minimum_hocbf_phi2_m_s2)
                || phi2 < hocbf_metrics.minimum_hocbf_phi2_m_s2) {
                hocbf_metrics.minimum_hocbf_phi2_m_s2 = phi2;
            }
            hocbf_metrics.hocbf_phi2_commanded_m_s2_by_link[
                active_link_indices[static_cast<std::size_t>(index)]
            ] = phi2;
        }
        hocbf_metrics.maximum_constraint_violation_m_s2 = std::max(
            0.0,
            (
                hocbf_constraints.coefficients
                    * latest_control_result_.joint_acceleration
                - hocbf_constraints.upper_bounds
            ).maxCoeff()
        );
    }

    robot_.setTorque(latest_control_result_.torque);

    latest_profiling_.control_step_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - control_step_start
        ).count();
    latest_profiling_.scalar_clearance_derivative_time_us =
        scalar_clearance_derivative_time_us;
    latest_profiling_.scalar_clearance_gradient_nonconvergence_count =
        static_cast<double>(scalar_clearance_gradient_nonconvergence_count);
    latest_profiling_.scalar_clearance_drift_nonconvergence_count =
        static_cast<double>(scalar_clearance_drift_nonconvergence_count);
    // The legacy point-kinematics path remains available to other callers,
    // but is not part of this scalar-clearance HOCBF control step.
    latest_profiling_.evaluate_link_point_kinematics_time_us = 0.0;
    latest_profiling_.hocbf_constraint_construction_time_us =
        hocbf_constraint_construction_time_us;
    latest_profiling_.analytical_closest_parameter_extraction_time_us = 0.0;
    latest_profiling_.analytical_feature_classification_time_us = 0.0;
    latest_profiling_.analytical_cached_endpoint_kinematics_access_time_us =
        0.0;
    latest_profiling_.analytical_interpolation_time_us = 0.0;
    latest_profiling_.analytical_derivative_perturbation_checks_time_us = 0.0;
    latest_profiling_.nominal_qp_solve_time_us =
        latest_control_result_.nominal_solve_time_us;
    latest_profiling_.fallback_qp_solve_time_us =
        latest_control_result_.fallback_solve_time_us;
    latest_profiling_.active_link_count =
        static_cast<double>(active_link_count);
    latest_profiling_.numerical_link_point_slow_path_count = 0.0;
    latest_profiling_.numerical_link_point_fallback_count = 0.0;
    latest_profiling_.fallback_activated =
        latest_control_result_.fallback_activated ? 1.0 : 0.0;

    const tasks::CartesianError error =
        tasks::computeCartesianError(reference, cartesian_state);
    log_.beginControlStep(
        simulation_time,
        joint_state,
        latest_control_result_.torque,
        latest_control_result_.joint_acceleration,
        latest_control_result_.solve_time_us,
        latest_control_result_.solver_succeeded ? 1.0 : 0.0,
        error.position,
        error.orientation,
        latest_profiling_,
        hocbf_metrics
    );
}

void HocbfExperiment::onPhysicsStepCompleted(double)
{
    std::array<double, fr3::Fr3Mujoco::kDof> actual_phi2;
    actual_phi2.fill(std::numeric_limits<double>::quiet_NaN());
    const Eigen::VectorXd actual_joint_acceleration = robot_.ddq();
    if (actual_joint_acceleration.allFinite()) {
        for (std::size_t link_index = 0;
             link_index < fr3::Fr3Mujoco::kDof;
             ++link_index) {
            if (latest_hocbf_active_[link_index]) {
                actual_phi2[link_index] =
                    -latest_hocbf_coefficients_.row(
                        static_cast<Eigen::Index>(link_index)
                    ).dot(actual_joint_acceleration)
                    + latest_hocbf_upper_bounds_(
                        static_cast<Eigen::Index>(link_index)
                    );
            }
        }
    }
    log_.setActualHocbfPhi2(actual_phi2);
    log_.completePhysicsStep(
        actual_joint_acceleration,
        robot_.actuatorTorque()
    );
}

void HocbfExperiment::onFrame(double)
{
}

void HocbfExperiment::onFinish()
{
    log_.finish();
}

void HocbfExperiment::drawOverlay(mjvScene* scene)
{
    if (overlay_.has_value()) {
        overlay_->draw(scene);
    }
}

const ControlStepProfiling& HocbfExperiment::latestProfiling() const
{
    return latest_profiling_;
}

}  // namespace experiments
