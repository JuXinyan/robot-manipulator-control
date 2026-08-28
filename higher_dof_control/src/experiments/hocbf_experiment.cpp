#include "experiments/hocbf_experiment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <optional>
#include <limits>
#include <sstream>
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

std::string collisionSphereMetadata(
    const fr3::Fr3Mujoco::LinkCollisionSphereSet& spheres,
    const bool radii
)
{
    std::ostringstream output;
    output << '[' << std::setprecision(17);
    for (std::size_t link = 0; link < spheres.size(); ++link) {
        if (link > 0) {
            output << ',';
        }
        output << '[';
        for (std::size_t index = 0; index < spheres[link].size(); ++index) {
            if (index > 0) {
                output << ',';
            }
            output << (radii
                ? spheres[link][index].radius
                : spheres[link][index].offset);
        }
        output << ']';
    }
    output << ']';
    return output.str();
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

struct SphereHocbfEvaluation {
    double clearance = std::numeric_limits<double>::quiet_NaN();
    double h = std::numeric_limits<double>::quiet_NaN();
    Eigen::Matrix<double, 1, fr3::Fr3Mujoco::kDof> h_gradient =
        Eigen::Matrix<double, 1, fr3::Fr3Mujoco::kDof>::Zero();
    double h_dot = std::numeric_limits<double>::quiet_NaN();
    double second_order_drift = std::numeric_limits<double>::quiet_NaN();
};

SphereHocbfEvaluation evaluateSphereHocbf(
    const fr3::Fr3Mujoco::LinkCollisionSphereKinematics& sphere,
    const math::collision::ObstacleGeometry& obstacle_geometry,
    const constraints::HocbfParameters& parameters,
    const fr3::JointVector& joint_velocity
)
{
    const math::collision::Sphere robot_sphere{
        sphere.center,
        sphere.sphere.radius
    };
    const math::collision::SphereDistanceDerivatives distance =
        math::collision::evaluateSphereDistanceDerivatives(
            robot_sphere,
            obstacle_geometry
        );
    const Eigen::Vector3d center_velocity =
        sphere.position_jacobian * joint_velocity;
    const Eigen::Vector3d center_drift =
        sphere.jacobian_dot_times_velocity;

    SphereHocbfEvaluation result;
    result.clearance = distance.clearance;
    Eigen::Vector3d h_gradient_wrt_center =
        distance.gradient_wrt_center;
    if (distance.uses_squared_distance) {
        const double margin = sphere.sphere.radius
            + distance.obstacle_radius
            + parameters.safety_distance;
        if (!std::isfinite(margin) || margin < 0.0) {
            throw std::runtime_error(
                "Sphere HOCBF clearance margin is invalid."
            );
        }
        if (margin <= 0.0) {
            throw std::runtime_error(
                "Sphere HOCBF squared-distance margin must be positive."
            );
        }
        // Normalize the squared-distance barrier by 2*margin.  This is a
        // positive scaling of h (and therefore leaves its safe set and QP
        // feasible set unchanged) while keeping h, h_dot and the drift in
        // the same metre-based units as the existing plane branch.
        const double normalization = 2.0 * margin;
        result.h = (
            distance.squared_distance - margin * margin
        ) / normalization;
        h_gradient_wrt_center /= normalization;
        result.h_dot = h_gradient_wrt_center.dot(center_velocity);
        result.second_order_drift =
            center_velocity.dot(
                distance.hessian_wrt_center * center_velocity
            ) / normalization
            + h_gradient_wrt_center.dot(center_drift);
    } else {
        result.h = distance.clearance - parameters.safety_distance;
        result.h_dot = h_gradient_wrt_center.dot(center_velocity);
        result.second_order_drift = h_gradient_wrt_center.dot(center_drift);
    }
    result.h_gradient = h_gradient_wrt_center.transpose()
        * sphere.position_jacobian;
    if (
        !std::isfinite(result.clearance) ||
        !std::isfinite(result.h) ||
        !result.h_gradient.allFinite() ||
        !std::isfinite(result.h_dot) ||
        !std::isfinite(result.second_order_drift)
    ) {
        throw std::runtime_error(
            "Sphere HOCBF evaluation produced non-finite values."
        );
    }
    return result;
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
        !std::isfinite(config.residual_compensation_alpha) ||
        config.residual_compensation_alpha < 0.0 ||
        config.residual_compensation_alpha > 1.0
    ) {
        throw std::invalid_argument(
            "Residual compensation alpha must lie in [0, 1]."
        );
    }
    if (
        !std::isfinite(config.residual_gate_enter_clearance) ||
        !std::isfinite(config.residual_gate_exit_clearance) ||
        config.residual_gate_enter_clearance < 0.0 ||
        config.residual_gate_enter_clearance >= config.residual_gate_exit_clearance ||
        config.residual_gate_exit_clearance >= config.broad_phase_threshold
    ) {
        throw std::invalid_argument(
            "Residual gate clearances must satisfy 0 <= enter < exit < broad phase threshold."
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
      collision_spheres_(robot_.linkCollisionSpheres(
          config_.link_capsule_radii
      )),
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
              ? static_cast<Eigen::Index>(robot_.collisionSphereCapacity())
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
    residual_torque_estimate_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
    last_trusted_residual_torque_estimate_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
    cached_nominal_torque_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
    cached_applied_torque_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
    cached_applied_residual_torque_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
    cached_commanded_joint_acceleration_ = Eigen::VectorXd::Zero(fr3::Fr3Mujoco::kDof);
}

void HocbfExperiment::onStart()
{
    robot_.setPosition(config_.home_configuration);
    desired_orientation_ = robot_.evaluateKinematics(
        robot_.q()
    ).T_ee.block<3, 3>(0, 0);
    residual_torque_estimate_.setZero();
    last_trusted_residual_torque_estimate_.setZero();
    cached_applied_residual_torque_.setZero();
    cached_commanded_joint_acceleration_.setZero();
    residual_compensation_gated_ = false;
    cached_mass_matrix_.resize(fr3::Fr3Mujoco::kDof, fr3::Fr3Mujoco::kDof);
    cached_bias_compensation_.resize(fr3::Fr3Mujoco::kDof);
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
            "collision_sphere_offsets",
            collisionSphereMetadata(collision_spheres_, false)
        },
        {
            "collision_sphere_radii_m",
            collisionSphereMetadata(collision_spheres_, true)
        },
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
            "enable_residual_compensation",
            config_.enable_residual_compensation ? "true" : "false"
        },
        {
            "residual_compensation_alpha",
            metadataValue(config_.residual_compensation_alpha)
        },
        {"residual_gate_enter_clearance_m", metadataValue(config_.residual_gate_enter_clearance)},
        {"residual_gate_exit_clearance_m", metadataValue(config_.residual_gate_exit_clearance)},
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
        {"damping_factor", metadataValue(config_.damped_least_squares_damping_factor)},
        {"joint_acceleration_weight", metadataValue(config_.joint_acceleration_weight)}
    });
    writeExperimentMetadata(config_.log_path, metadata);
}

void HocbfExperiment::onControlStep(double simulation_time)
{
    const auto control_step_start = std::chrono::steady_clock::now();
    double hocbf_constraint_construction_time_us = 0.0;
    double collision_sphere_hocbf_evaluation_time_us = 0.0;
    std::size_t active_collision_sphere_count = 0;
    std::size_t active_link_count = 0;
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

    latest_hocbf_constraints_.clear();
    latest_hocbf_constraints_.reserve(robot_.collisionSphereCapacity());
    std::array<bool, fr3::Fr3Mujoco::kDof> active_links{};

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

        const std::vector<fr3::Fr3Mujoco::LinkCollisionSphereKinematics>
            sphere_kinematics = robot_.evaluateLinkCollisionSphereKinematics(
                link_index,
                collision_spheres_[link_index],
                kinematics
            );
        for (std::size_t sphere_index = 0;
             sphere_index < sphere_kinematics.size();
             ++sphere_index) {
            const auto sphere_evaluation_start =
                std::chrono::steady_clock::now();
            const auto& sphere = sphere_kinematics[sphere_index];
            const SphereHocbfEvaluation evaluation = evaluateSphereHocbf(
                sphere,
                obstacle_geometry,
                config_.hocbf,
                joint_state.velocity
            );
            if (
                !std::isfinite(hocbf_metrics.minimum_evaluated_clearance_m)
                || evaluation.clearance
                    < hocbf_metrics.minimum_evaluated_clearance_m
            ) {
                hocbf_metrics.minimum_evaluated_clearance_m =
                    evaluation.clearance;
            }
            if (
                !std::isfinite(
                    hocbf_metrics.hocbf_h_m_by_link[link_index]
                )
                || evaluation.h
                    < hocbf_metrics.hocbf_h_m_by_link[link_index]
            ) {
                hocbf_metrics.hocbf_h_m_by_link[link_index] = evaluation.h;
            }
            if (
                !std::isfinite(hocbf_metrics.minimum_hocbf_h_m)
                || evaluation.h < hocbf_metrics.minimum_hocbf_h_m
            ) {
                hocbf_metrics.minimum_hocbf_h_m = evaluation.h;
                hocbf_metrics.critical_hocbf_link_index =
                    static_cast<double>(link_index);
                hocbf_metrics.critical_hocbf_sphere_index =
                    static_cast<double>(sphere_index);
            }
            if (evaluation.clearance >= config_.activation_threshold) {
                collision_sphere_hocbf_evaluation_time_us +=
                    std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now()
                        - sphere_evaluation_start
                    ).count();
                continue;
            }

            active_links[link_index] = true;
            ++active_collision_sphere_count;
            const double psi1 = evaluation.h_dot
                + config_.hocbf.k1 * evaluation.h;
            if (
                !std::isfinite(hocbf_metrics.minimum_hocbf_psi1_m_s)
                || psi1 < hocbf_metrics.minimum_hocbf_psi1_m_s
            ) {
                hocbf_metrics.minimum_hocbf_psi1_m_s = psi1;
                hocbf_metrics.critical_hocbf_psi1_link_index =
                    static_cast<double>(link_index);
                hocbf_metrics.critical_hocbf_psi1_sphere_index =
                    static_cast<double>(sphere_index);
            }
            if (
                !std::isfinite(
                    hocbf_metrics.hocbf_psi1_m_s_by_link[link_index]
                )
                || psi1 < hocbf_metrics.hocbf_psi1_m_s_by_link[link_index]
            ) {
                hocbf_metrics.hocbf_psi1_m_s_by_link[link_index] = psi1;
            }

            const auto hocbf_constraint_start =
                std::chrono::steady_clock::now();
            constraints::HocbfInput hocbf_input;
            hocbf_input.h_gradient = evaluation.h_gradient;
            hocbf_input.h = evaluation.h;
            hocbf_input.h_dot = evaluation.h_dot;
            hocbf_input.second_order_drift = evaluation.second_order_drift;
            latest_hocbf_constraints_.push_back({
                link_index,
                sphere_index,
                constraints::buildHocbfConstraint(
                    hocbf_input,
                    config_.hocbf
                )
            });
            hocbf_constraint_construction_time_us +=
                std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now()
                    - hocbf_constraint_start
                ).count();
            collision_sphere_hocbf_evaluation_time_us +=
                std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now()
                    - sphere_evaluation_start
                ).count();
        }
    }

    for (const bool active : active_links) {
        if (active) {
            ++active_link_count;
        }
    }

    const double minimum_clearance =
        hocbf_metrics.minimum_evaluated_clearance_m;
    const bool entering_contact_risk =
        !residual_compensation_gated_
        && std::isfinite(minimum_clearance)
        && minimum_clearance < config_.residual_gate_enter_clearance;
    if (entering_contact_risk) {
        residual_compensation_gated_ = true;
        if (last_trusted_residual_torque_estimate_.size()
                == fr3::Fr3Mujoco::kDof
            && last_trusted_residual_torque_estimate_.allFinite()) {
            residual_torque_estimate_ = last_trusted_residual_torque_estimate_;
        } else {
            residual_torque_estimate_.setZero();
        }
    } else if (residual_compensation_gated_
               && (!std::isfinite(minimum_clearance)
                   || minimum_clearance > config_.residual_gate_exit_clearance)) {
        residual_compensation_gated_ = false;
    }

    controllers::JointAccelerationLinearConstraints hocbf_constraints;
    const Eigen::Index active_constraint_count =
        static_cast<Eigen::Index>(latest_hocbf_constraints_.size());
    hocbf_constraints.coefficients.resize(
        active_constraint_count,
        static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof)
    );
    hocbf_constraints.upper_bounds.resize(active_constraint_count);
    for (Eigen::Index index = 0; index < active_constraint_count; ++index) {
        hocbf_constraints.coefficients.row(index) =
            latest_hocbf_constraints_[static_cast<std::size_t>(index)]
                .constraint.coefficients;
        hocbf_constraints.upper_bounds(index) =
            latest_hocbf_constraints_[static_cast<std::size_t>(index)]
                .constraint.upper_bound;
    }

    const std::optional<controllers::JointAccelerationLinearConstraints>
        applied_hocbf_constraints = config_.enable_hocbf_constraints
            ? std::optional<controllers::JointAccelerationLinearConstraints>(
                hocbf_constraints
            )
            : std::nullopt;

    cached_mass_matrix_ = robot_.massMatrix();
    cached_bias_compensation_ = robot_.biasCompensation();
    const std::optional<Eigen::VectorXd> torque_residual_for_qp =
        config_.enable_residual_compensation
        && !residual_compensation_gated_
        && residual_torque_estimate_.size() == fr3::Fr3Mujoco::kDof
        && residual_torque_estimate_.allFinite()
            ? std::optional<Eigen::VectorXd>(residual_torque_estimate_)
            : std::nullopt;
    latest_control_result_ = controller_.computeControl(
        reference,
        cartesian_state,
        joint_state,
        cartesian_jacobian,
        cartesian_jacobian_dot,
        cached_mass_matrix_,
        cached_bias_compensation_,
        robot_.timeStep(),
        config_.joint_acceleration_weight,
        applied_hocbf_constraints,
        torque_residual_for_qp,
        config_.damped_least_squares_damping_factor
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
            const std::size_t link_index = latest_hocbf_constraints_[
                static_cast<std::size_t>(index)
            ].link_index;
            if (!std::isfinite(hocbf_metrics.minimum_hocbf_phi2_m_s2)
                || phi2 < hocbf_metrics.minimum_hocbf_phi2_m_s2) {
                hocbf_metrics.minimum_hocbf_phi2_m_s2 = phi2;
            }
            if (
                !std::isfinite(
                    hocbf_metrics.hocbf_phi2_commanded_m_s2_by_link[
                        link_index
                    ]
                )
                || phi2 < hocbf_metrics.hocbf_phi2_commanded_m_s2_by_link[
                    link_index
                ]
            ) {
                hocbf_metrics.hocbf_phi2_commanded_m_s2_by_link[link_index]
                    = phi2;
            }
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

    cached_nominal_torque_ = latest_control_result_.torque;
    cached_commanded_joint_acceleration_ = latest_control_result_.joint_acceleration;
    if (!cached_commanded_joint_acceleration_.allFinite()) {
        cached_commanded_joint_acceleration_.setZero();
    }
    if (!cached_nominal_torque_.allFinite()) {
        cached_nominal_torque_.setZero();
    }
    if (!config_.enable_residual_compensation) {
        residual_torque_estimate_.setZero();
        cached_applied_residual_torque_.setZero();
    } else if (!residual_compensation_gated_
               && residual_torque_estimate_.size() == cached_nominal_torque_.size()
               && residual_torque_estimate_.allFinite()) {
        cached_applied_residual_torque_ = residual_torque_estimate_;
    } else {
        cached_applied_residual_torque_.setZero();
    }
    cached_applied_torque_ = cached_nominal_torque_;
    if (config_.enable_residual_compensation && !residual_compensation_gated_) {
        cached_applied_torque_ += cached_applied_residual_torque_;
    }
    if (!cached_applied_torque_.allFinite()) {
        cached_applied_torque_ = cached_nominal_torque_;
        residual_torque_estimate_.setZero();
    }
    robot_.setTorque(cached_applied_torque_);

    latest_profiling_.control_step_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - control_step_start
        ).count();
    // The capsule scalar finite-difference oracle remains available on
    // Fr3Mujoco, but this runtime path uses analytic sphere derivatives.
    latest_profiling_.scalar_clearance_derivative_time_us = 0.0;
    latest_profiling_.scalar_clearance_gradient_nonconvergence_count = 0.0;
    latest_profiling_.scalar_clearance_drift_nonconvergence_count = 0.0;
    // The legacy point-kinematics path remains available to other callers,
    // but is not part of this scalar-clearance HOCBF control step.
    latest_profiling_.evaluate_link_point_kinematics_time_us = 0.0;
    latest_profiling_.hocbf_constraint_construction_time_us =
        hocbf_constraint_construction_time_us;
    latest_profiling_.collision_sphere_hocbf_evaluation_time_us =
        collision_sphere_hocbf_evaluation_time_us;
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
    latest_profiling_.active_collision_sphere_count =
        static_cast<double>(active_collision_sphere_count);
    latest_profiling_.active_link_count =
        static_cast<double>(active_link_count);
    latest_profiling_.numerical_link_point_slow_path_count = 0.0;
    latest_profiling_.numerical_link_point_fallback_count = 0.0;
    latest_profiling_.fallback_activated =
        latest_control_result_.fallback_activated ? 1.0 : 0.0;
    latest_profiling_.residual_compensation_gated =
        residual_compensation_gated_ ? 1.0 : 0.0;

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
    log_.setTorqueCompensationCommand(
        cached_nominal_torque_, cached_applied_torque_,
        cached_applied_residual_torque_
    );
}

void HocbfExperiment::onPhysicsStepCompleted(double)
{
    std::array<double, fr3::Fr3Mujoco::kDof> actual_phi2;
    actual_phi2.fill(std::numeric_limits<double>::quiet_NaN());
    const Eigen::VectorXd actual_joint_acceleration = robot_.ddq();
    if (actual_joint_acceleration.allFinite()) {
        for (const ActiveHocbfSphereConstraint& active_constraint :
             latest_hocbf_constraints_) {
            const double phi2 =
                -active_constraint.constraint.coefficients.dot(
                    actual_joint_acceleration
                ) + active_constraint.constraint.upper_bound;
            const std::size_t link_index = active_constraint.link_index;
            if (
                !std::isfinite(actual_phi2[link_index])
                || phi2 < actual_phi2[link_index]
            ) {
                actual_phi2[link_index] = phi2;
            }
        }
    }
    Eigen::VectorXd measured_residual =
        Eigen::VectorXd::Constant(
            fr3::Fr3Mujoco::kDof,
            std::numeric_limits<double>::quiet_NaN()
        );
    if (
        cached_mass_matrix_.rows() == fr3::Fr3Mujoco::kDof
        && cached_mass_matrix_.cols() == fr3::Fr3Mujoco::kDof
        && cached_bias_compensation_.size() == fr3::Fr3Mujoco::kDof
        && actual_joint_acceleration.size() == fr3::Fr3Mujoco::kDof
    ) {
        const Eigen::VectorXd actual_applied_torque = robot_.actuatorTorque();
        if (
            actual_applied_torque.size() == fr3::Fr3Mujoco::kDof
            && actual_applied_torque.allFinite()
            && actual_joint_acceleration.allFinite()
            && cached_mass_matrix_.allFinite()
            && cached_bias_compensation_.allFinite()
        ) {
            measured_residual = actual_applied_torque
                - (
                    cached_mass_matrix_ * actual_joint_acceleration
                    + cached_bias_compensation_
                );
        }
    }
    if (!config_.enable_residual_compensation) {
        residual_torque_estimate_.setZero();
    } else if (!residual_compensation_gated_ && measured_residual.allFinite()) {
        residual_torque_estimate_ =
            (1.0 - config_.residual_compensation_alpha)
                * residual_torque_estimate_
            + config_.residual_compensation_alpha * measured_residual;
        if (!residual_torque_estimate_.allFinite()) {
            residual_torque_estimate_.setZero();
        } else {
            last_trusted_residual_torque_estimate_ = residual_torque_estimate_;
        }
    }
    log_.setTorqueCompensationResidual(
        measured_residual, residual_torque_estimate_
    );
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
