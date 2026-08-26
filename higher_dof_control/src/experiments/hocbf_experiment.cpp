#include "experiments/hocbf_experiment.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "math/collision_geometry.hpp"
#include "robot/robot_state.hpp"

namespace experiments {

namespace {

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
          static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof)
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
        "Inverse-dynamics QP + HOCBF",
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
    metadata.insert(metadata.end(), {
        {"controller_type", "inverse_dynamics_qp_hocbf"},
        {"collision_geometry", "fr3_link_capsules_and_sphere_obstacle"},
        {"link_capsule_radii_m", metadataValue(link_capsule_radii)},
        {"obstacle_radius_m", metadataValue(robot_.obstacleRadius())},
        {"broad_phase_threshold_m", metadataValue(config_.broad_phase_threshold)},
        {"activation_threshold_m", metadataValue(config_.activation_threshold)},
        {"hocbf_safety_distance_m", metadataValue(config_.hocbf.safety_distance)},
        {"hocbf_k1", metadataValue(config_.hocbf.k1)},
        {"hocbf_k2", metadataValue(config_.hocbf.k2)},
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

    const auto link_endpoints = robot_.linkCapsuleEndpoints();
    const Eigen::Vector3d obstacle_position = robot_.obstaclePosition();
    // A sphere is represented as a capsule with coincident endpoints.
    const math::collision::Capsule obstacle_capsule{
        obstacle_position,
        obstacle_position,
        robot_.obstacleRadius()
    };

    std::vector<controllers::JointAccelerationLinearConstraint>
        active_constraints;
    active_constraints.reserve(fr3::Fr3Mujoco::kDof);

    for (std::size_t link_index = 0;
         link_index < fr3::Fr3Mujoco::kDof;
         ++link_index) {
        const math::collision::Capsule link_capsule{
            link_endpoints[link_index].first,
            link_endpoints[link_index].second,
            config_.link_capsule_radii[link_index]
        };
        if (!math::collision::passesBoundingSphereBroadPhase(
                link_capsule,
                obstacle_capsule,
                config_.broad_phase_threshold)) {
            continue;
        }

        const math::collision::CapsuleClosestPoints closest_points =
            math::collision::closestPoints(
                link_capsule,
                obstacle_capsule
            );
        if (closest_points.clearance >= config_.activation_threshold) {
            continue;
        }

        const fr3::Fr3Mujoco::LinkPointKinematics point_kinematics =
            robot_.evaluateLinkPointKinematics(
                link_index,
                closest_points.first_point,
                joint_state.position,
                joint_state.velocity
            );

        controllers::HocbfInput hocbf_input;
        hocbf_input.collision_point_position = point_kinematics.position;
        hocbf_input.collision_point_jacobian =
            point_kinematics.position_jacobian;
        hocbf_input.jacobian_dot_times_velocity =
            point_kinematics.jacobian_dot_times_velocity;
        hocbf_input.joint_velocity = joint_state.velocity;
        hocbf_input.obstacle_position = closest_points.second_point;
        hocbf_input.robot_radius = link_capsule.radius;
        hocbf_input.obstacle_radius = obstacle_capsule.radius;

        active_constraints.push_back(
            controllers::buildHocbfConstraint(
                hocbf_input,
                config_.hocbf
            )
        );
    }

    controllers::JointAccelerationLinearConstraints hocbf_constraints;
    const Eigen::Index active_constraint_count =
        static_cast<Eigen::Index>(active_constraints.size());
    hocbf_constraints.coefficients.resize(
        active_constraint_count,
        static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof)
    );
    hocbf_constraints.upper_bounds.resize(active_constraint_count);
    for (Eigen::Index index = 0;
         index < active_constraint_count;
         ++index) {
        hocbf_constraints.coefficients.row(index) =
            active_constraints[static_cast<std::size_t>(index)].coefficients;
        hocbf_constraints.upper_bounds(index) =
            active_constraints[static_cast<std::size_t>(index)].upper_bound;
    }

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
        std::optional<controllers::JointAccelerationLinearConstraints>(
            hocbf_constraints
        )
    );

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

void HocbfExperiment::onPhysicsStepCompleted(double)
{
    log_.completePhysicsStep(
        robot_.ddq(),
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

}  // namespace experiments
