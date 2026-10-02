#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <unsupported/Eigen/MatrixFunctions>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "math/se3.hpp"

namespace {

bool isSmoothClosestPoint(
    const math::collision::ObstacleGeometry& obstacle_geometry,
    const math::collision::ClosestPoints& closest_points,
    const double raw_parameter,
    const Eigen::Vector3d& segment_direction
)
{
    constexpr double parameter_tolerance = 1e-3;
    const bool near_first_endpoint =
        std::abs(raw_parameter) < parameter_tolerance;
    const bool near_second_endpoint =
        std::abs(raw_parameter - 1.0) < parameter_tolerance;
    if (near_first_endpoint || near_second_endpoint) {
        // A clamped endpoint is smooth when the clearance gradient points
        // strictly into the endpoint's normal cone.  A zero/tiny margin is
        // the endpoint/interior transition (or a non-unique witness) and
        // deliberately stays on the numerical path.
        const double direction_norm = segment_direction.norm();
        if (direction_norm <= 1e-12 || !closest_points.normal.allFinite()) {
            return false;
        }
        const double normalized_slope =
            closest_points.normal.dot(segment_direction) / direction_norm;
        constexpr double feature_margin = 1e-3;
        return near_first_endpoint
            ? normalized_slope > feature_margin
            : normalized_slope < -feature_margin;
    }
    if (obstacle_geometry.type == math::collision::GeometryType::Box) {
        const Eigen::Vector3d local_point =
            obstacle_geometry.orientation.transpose()
            * (closest_points.obstacle_point - obstacle_geometry.position);
        std::size_t boundary_count = 0;
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            if (
                std::abs(
                    std::abs(local_point(axis))
                    - obstacle_geometry.size(axis)
                ) <= 1e-8
            ) {
                ++boundary_count;
            }
        }
        if (boundary_count >= 2) {
            return false;
        }
    }
    return true;
}

Eigen::Quaterniond quaternionFromWxyz(
    const mjtNum* quaternion_data
) {
    return Eigen::Quaterniond(
        quaternion_data[0],
        quaternion_data[1],
        quaternion_data[2],
        quaternion_data[3]
    );
}

constexpr double kZeroLengthTolerance = 1e-12;

std::size_t collisionSphereIntervalCount(const double segment_length)
{
    if (!std::isfinite(segment_length) || segment_length < 0.0) {
        throw std::runtime_error(
            "FR3 link capsule segment length must be finite and non-negative."
        );
    }
    if (segment_length <= kZeroLengthTolerance) {
        return 0;
    }
    return std::max<std::size_t>(
        1,
            static_cast<std::size_t>(
            std::ceil(
                segment_length
                / fr3::Fr3Mujoco::kCollisionSphereMaximumSpacing
            )
        )
    );
}
}

namespace fr3{

Fr3Mujoco::Fr3Mujoco(const mjModel* model, mjData* data)
    : model_(model),
      data_(data)
{
    if (model_ == nullptr || data_ == nullptr) {
        throw std::invalid_argument("Input pointer shouldn't be nullptr!");
    }

    for (std::size_t i = 0; i < kDof; ++i){
        std::string joint_name = "fr3_joint" + std::to_string(i + 1);

        int current_joint_id = mj_name2id(model_, mjOBJ_JOINT, joint_name.c_str());

        joint_ids_[i] = current_joint_id;
        actuator_ids_[i] = mj_name2id(model_, mjOBJ_ACTUATOR, joint_name.c_str());
        const std::string link_name =
            "fr3_link" + std::to_string(i + 1);
        link_body_ids_[i] = mj_name2id(
            model_,
            mjOBJ_BODY,
            link_name.c_str()
        );
        
        if (joint_ids_[i] == -1) {
            throw std::runtime_error("Can't find joint: " + joint_name);
        }
        if (actuator_ids_[i] == -1) {
            throw std::runtime_error("Can't find actuator: " + joint_name);
        }
        if (link_body_ids_[i] == -1) {
            throw std::runtime_error("Can't find body: " + link_name);
        }

        qpos_adr_[i] = model_->jnt_qposadr[current_joint_id];
        dof_adr_[i] = model_->jnt_dofadr[current_joint_id];
    }
    ee_site_id_ = mj_name2id(model_, mjOBJ_SITE, "attachment_site");
    if (ee_site_id_ == -1) {
        throw std::runtime_error("Can't find end-effector site!");
    }
    obstacle_geom_ids_.clear();
    for (int geom_id = 0; geom_id < model_->ngeom; ++geom_id) {
        const char* geom_name = mj_id2name(model_, mjOBJ_GEOM, geom_id);
        if (
            geom_name != nullptr
            && std::string_view(geom_name).starts_with("static_obstacle")
        ) {
            obstacle_geom_ids_.push_back(geom_id);
        }
    }

    zero_config_ = buildZeroConfiguration();
    screw_axes_ = buildScrewAxes();
}

// Get joint limits
robot::JointLimits Fr3Mujoco::jointLimits() const{
    robot::JointLimits joint_limits;
    joint_limits.position.lower.resize(kDof);
    joint_limits.position.upper.resize(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        joint_limits.position.lower(i) = model_->jnt_range[2 * joint_ids_[i]];
        joint_limits.position.upper(i) = model_->jnt_range[2 * joint_ids_[i] + 1];
    }

    // FR3 maximum joint velocities [rad/s]
    joint_limits.velocity.upper.resize(kDof);
    joint_limits.velocity.upper <<
        2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26;
    joint_limits.velocity.lower = -joint_limits.velocity.upper;

    // FR3 maximum joint accelerations [rad/s^2]
    joint_limits.acceleration.upper = Eigen::VectorXd::Constant(kDof, 10.0);
    joint_limits.acceleration.lower = -joint_limits.acceleration.upper;

    // FR3 maximum joint torques [Nm]
    joint_limits.torque.upper.resize(kDof);
    joint_limits.torque.upper <<
        87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0;
    joint_limits.torque.lower = -joint_limits.torque.upper;

    const bool valid_limits =
        (joint_limits.position.lower.array()
            < joint_limits.position.upper.array()).all()
        && (joint_limits.velocity.lower.array()
            < joint_limits.velocity.upper.array()).all()
        && (joint_limits.acceleration.lower.array()
            < joint_limits.acceleration.upper.array()).all()
        && (joint_limits.torque.lower.array()
            < joint_limits.torque.upper.array()).all();

    if (!valid_limits) {
        throw std::runtime_error(
            "FR3 joint limits are invalid."
        );
    }

    return joint_limits;
}

// Get pos
JointVector Fr3Mujoco::q() const{
    JointVector q(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        q(i) = data_->qpos[qpos_adr_[i]];
    }
    return q;
}

// Get vel
JointVector Fr3Mujoco::dq() const{
    JointVector dq(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        dq(i) = data_->qvel[dof_adr_[i]];
    }
    return dq;
}

// Get acceleration
JointVector Fr3Mujoco::ddq() const{
    JointVector ddq(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        ddq(i) = data_->qacc[dof_adr_[i]];
    }
    return ddq;
}

JointVector Fr3Mujoco::actuatorTorque() const{
    JointVector torque(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        torque(i) = data_->qfrc_actuator[dof_adr_[i]];
    }
    return torque;
}

// Get bias torque compensation
JointVector Fr3Mujoco::biasCompensation() const{
    JointVector torque(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        torque(i) = data_->qfrc_bias[dof_adr_[i]];
    }
    return torque;
}

// Get ee-pos
Eigen::Vector3d Fr3Mujoco::eePosition() const{
    const mjtNum* ee_position_ptr = data_->site_xpos + 3 * ee_site_id_;
    Eigen::Map<const Eigen::Vector3d> ee_pos(ee_position_ptr);
    
    return ee_pos;
}

// Get ee-orientation
Eigen::Matrix3d Fr3Mujoco::eeOrientation()const{
    const mjtNum* ee_orientation_ptr = data_->site_xmat + 9 * ee_site_id_;
    Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> ee_orient(ee_orientation_ptr);

    return ee_orient;
}

std::vector<math::collision::ObstacleGeometry>
Fr3Mujoco::obstacleGeometries() const
{
    if (obstacle_geom_ids_.empty()) {
        throw std::runtime_error("Can't find a static obstacle geom!");
    }

    std::vector<math::collision::ObstacleGeometry> geometries;
    geometries.reserve(obstacle_geom_ids_.size());
    for (const int obstacle_geom_id : obstacle_geom_ids_) {
        math::collision::GeometryType type;
        switch (model_->geom_type[obstacle_geom_id]) {
        case mjGEOM_SPHERE:
            type = math::collision::GeometryType::Sphere;
            break;
        case mjGEOM_CAPSULE:
            type = math::collision::GeometryType::Capsule;
            break;
        case mjGEOM_BOX:
            type = math::collision::GeometryType::Box;
            break;
        case mjGEOM_PLANE:
            type = math::collision::GeometryType::Plane;
            break;
        default:
            throw std::runtime_error(
                "Static obstacle geom must be a sphere, capsule, box, or plane."
            );
        }

        const Eigen::Vector3d position = Eigen::Map<const Eigen::Vector3d>(
            data_->geom_xpos + 3 * obstacle_geom_id
        );
        const Eigen::Matrix3d orientation = Eigen::Map<
            const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>
        >(data_->geom_xmat + 9 * obstacle_geom_id);
        const Eigen::Vector3d size = Eigen::Map<const Eigen::Vector3d>(
            model_->geom_size + 3 * obstacle_geom_id
        );

        math::collision::ObstacleGeometry geometry{
            type,
            position,
            orientation,
            size
        };
        math::collision::validateObstacleGeometry(geometry);
        geometries.push_back(std::move(geometry));
    }
    return geometries;
}

std::size_t Fr3Mujoco::obstacleCount() const
{
    return obstacle_geom_ids_.size();
}

std::array<Fr3Mujoco::LinkCapsuleEndpoints, Fr3Mujoco::kDof>
Fr3Mujoco::linkCapsuleEndpoints() const{
    std::array<LinkCapsuleEndpoints, kDof> endpoints;
    for (std::size_t index = 0; index < kDof; ++index) {
        endpoints[index].first = Eigen::Map<const Eigen::Vector3d>(
            data_->xpos + 3 * link_body_ids_[index]
        );
        if (index + 1 < kDof) {
            endpoints[index].second = Eigen::Map<const Eigen::Vector3d>(
                data_->xpos + 3 * link_body_ids_[index + 1]
            );
        } else {
            endpoints[index].second = Eigen::Map<const Eigen::Vector3d>(
                data_->site_xpos + 3 * ee_site_id_
            );
        }
    }
    return endpoints;
}

std::array<Fr3Mujoco::LinkCapsuleEndpoints, Fr3Mujoco::kDof>
Fr3Mujoco::linkCapsuleEndpoints(
    const JointVector& joint_pos
) const{
    if (
        joint_pos.size() != static_cast<Eigen::Index>(kDof) ||
        !joint_pos.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 joint position must contain 7 finite elements."
        );
    }

    std::array<Eigen::Vector3d, kDof> body_positions;
    Eigen::Matrix4d prefix_transform = Eigen::Matrix4d::Identity();
    for (std::size_t index = 0; index < kDof; ++index) {
        prefix_transform = prefix_transform
            * math::se3::exp(screw_axes_[index], joint_pos(index));
        const Eigen::Matrix4d body_transform =
            prefix_transform * zero_config_.T_base_body[index];
        body_positions[index] = body_transform.block<3, 1>(0, 3);
    }

    const Eigen::Vector3d end_effector_position =
        (prefix_transform * zero_config_.M).block<3, 1>(0, 3);
    std::array<LinkCapsuleEndpoints, kDof> endpoints;
    for (std::size_t index = 0; index < kDof; ++index) {
        endpoints[index].first = body_positions[index];
        endpoints[index].second = index + 1 < kDof
            ? body_positions[index + 1]
            : end_effector_position;
    }
    return endpoints;
}

Fr3Mujoco::LinkCollisionSphereSet Fr3Mujoco::linkCollisionSpheres(
    const std::array<double, kDof>& capsule_radii
) const
{
    LinkCollisionSphereSet result;
    for (std::size_t link_index = 0; link_index < kDof; ++link_index) {
        const double capsule_radius = capsule_radii[link_index];
        if (!std::isfinite(capsule_radius) || capsule_radius < 0.0) {
            throw std::invalid_argument(
                "FR3 capsule radii must be finite and non-negative."
            );
        }

        const Eigen::Vector3d first = zero_config_.T_base_body[link_index]
            .block<3, 1>(0, 3);
        const Eigen::Vector3d second = link_index + 1 < kDof
            ? zero_config_.T_base_body[link_index + 1].block<3, 1>(0, 3)
            : zero_config_.M.block<3, 1>(0, 3);
        const double segment_length = (second - first).norm();
        const std::size_t interval_count =
            collisionSphereIntervalCount(segment_length);

        if (interval_count == 0) {
            const Eigen::Vector4d homogeneous_point =
                zero_config_.T_base_body[link_index].inverse()
                * first.homogeneous();
            result[link_index].push_back({
                homogeneous_point.head<3>(),
                0.0,
                capsule_radius
            });
            continue;
        }

        const double spacing = segment_length
            / static_cast<double>(interval_count);
        // The midpoint of a segment interval is at most spacing/2 from its
        // sphere center.  Pythagoras therefore gives the smallest uniform
        // conservative radius that covers the capsule cross-section:
        // sqrt(r_capsule^2 + (spacing/2)^2).
        const double sphere_radius = std::sqrt(
            capsule_radius * capsule_radius
            + 0.25 * spacing * spacing
        );
        const Eigen::Matrix4d body_transform =
            zero_config_.T_base_body[link_index];
        const Eigen::Matrix4d body_inverse = body_transform.inverse();
        result[link_index].reserve(interval_count + 1);
        for (std::size_t interval = 0;
             interval <= interval_count;
             ++interval) {
            const double offset = static_cast<double>(interval)
                / static_cast<double>(interval_count);
            const Eigen::Vector3d world_point = first
                + offset * (second - first);
            const Eigen::Vector4d homogeneous_point =
                body_inverse * world_point.homogeneous();
            result[link_index].push_back({
                homogeneous_point.head<3>(),
                offset,
                sphere_radius
            });
        }
    }
    return result;
}

std::size_t Fr3Mujoco::collisionSphereCapacity() const
{
    std::size_t capacity = 0;
    for (std::size_t link_index = 0; link_index < kDof; ++link_index) {
        const Eigen::Vector3d first = zero_config_.T_base_body[link_index]
            .block<3, 1>(0, 3);
        const Eigen::Vector3d second = link_index + 1 < kDof
            ? zero_config_.T_base_body[link_index + 1].block<3, 1>(0, 3)
            : zero_config_.M.block<3, 1>(0, 3);
        const std::size_t interval_count = collisionSphereIntervalCount(
            (second - first).norm()
        );
        capacity += interval_count + 1;
    }
    return capacity;
}

std::vector<Fr3Mujoco::LinkCollisionSphereKinematics>
Fr3Mujoco::evaluateLinkCollisionSphereKinematics(
    const std::size_t link_index,
    const std::vector<LinkCollisionSphere>& spheres,
    const KinematicsResult& kinematics
) const
{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }

    const LinkKinematics& link = kinematics.link_kinematics[link_index];
    if (
        !link.endpoints.first.allFinite() ||
        !link.endpoints.second.allFinite() ||
        !link.first_position_jacobian.allFinite() ||
        !link.second_position_jacobian.allFinite() ||
        !link.first_jacobian_dot_times_velocity.allFinite() ||
        !link.second_jacobian_dot_times_velocity.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 link sphere kinematics received non-finite endpoint data."
        );
    }

    std::vector<LinkCollisionSphereKinematics> result;
    result.reserve(spheres.size());
    for (const LinkCollisionSphere& sphere : spheres) {
        if (
            !std::isfinite(sphere.offset) ||
            sphere.offset < 0.0 ||
            sphere.offset > 1.0 ||
            !std::isfinite(sphere.radius) ||
            sphere.radius < 0.0
        ) {
            throw std::invalid_argument(
                "FR3 collision sphere offset must be in [0, 1] and radius non-negative."
            );
        }
        LinkCollisionSphereKinematics sphere_kinematics;
        sphere_kinematics.sphere = sphere;
        sphere_kinematics.center =
            (1.0 - sphere.offset) * link.endpoints.first
            + sphere.offset * link.endpoints.second;
        sphere_kinematics.position_jacobian =
            (1.0 - sphere.offset) * link.first_position_jacobian
            + sphere.offset * link.second_position_jacobian;
        sphere_kinematics.jacobian_dot_times_velocity =
            (1.0 - sphere.offset)
                * link.first_jacobian_dot_times_velocity
            + sphere.offset * link.second_jacobian_dot_times_velocity;
        result.push_back(sphere_kinematics);
    }
    return result;
}

Fr3Mujoco::LinkCapsuleEndpoints
Fr3Mujoco::computeLinkCapsuleEndpoints(
    const std::size_t link_index,
    const JointVector& joint_pos
) const{
    Eigen::Matrix4d prefix_transform = Eigen::Matrix4d::Identity();
    for (std::size_t index = 0; index <= link_index; ++index) {
        prefix_transform = prefix_transform
            * math::se3::exp(screw_axes_[index], joint_pos(index));
    }

    LinkCapsuleEndpoints endpoints;
    endpoints.first = (
        prefix_transform * zero_config_.T_base_body[link_index]
    ).block<3, 1>(0, 3);
    if (link_index + 1 < kDof) {
        prefix_transform = prefix_transform * math::se3::exp(
            screw_axes_[link_index + 1],
            joint_pos(static_cast<Eigen::Index>(link_index + 1))
        );
        endpoints.second = (
            prefix_transform * zero_config_.T_base_body[link_index + 1]
        ).block<3, 1>(0, 3);
    } else {
        endpoints.second = (
            prefix_transform * zero_config_.M
        ).block<3, 1>(0, 3);
    }
    return endpoints;
}

Fr3Mujoco::LinkClearanceDerivatives
Fr3Mujoco::evaluateLinkClearanceDerivatives(
    const std::size_t link_index,
    const double link_radius,
    const math::collision::ObstacleGeometry& obstacle_geometry,
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const
{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }
    if (
        joint_pos.size() != static_cast<Eigen::Index>(kDof) ||
        !joint_pos.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 joint position must contain 7 finite elements."
        );
    }
    if (
        joint_vel.size() != static_cast<Eigen::Index>(kDof) ||
        !joint_vel.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 joint velocity must contain 7 finite elements."
        );
    }
    if (!std::isfinite(link_radius) || link_radius < 0.0) {
        throw std::invalid_argument(
            "FR3 link capsule radius must be finite and non-negative."
        );
    }
    math::collision::validateObstacleGeometry(obstacle_geometry);

    // This is deliberately the only geometry path used for every finite
    // difference sample.  In particular, no closest-point witness,
    // segment parameter, or feature classification is reused between
    // samples: each perturbed configuration gets a fresh narrow-phase
    // evaluation of the scalar capsule clearance.
    const auto scalar_clearance = [this, link_index, link_radius,
                                   &obstacle_geometry](
        const JointVector& evaluated_position
    ) {
        const LinkCapsuleEndpoints endpoints = computeLinkCapsuleEndpoints(
            link_index,
            evaluated_position
        );
        const math::collision::Capsule link_capsule{
            endpoints.first,
            endpoints.second,
            link_radius
        };
        math::collision::validateCapsule(link_capsule);
        const math::collision::ClosestPoints closest_points =
            math::collision::closestPoints(link_capsule, obstacle_geometry);
        if (!std::isfinite(closest_points.clearance)) {
            throw std::runtime_error(
                "Scalar link clearance evaluation produced a non-finite value."
            );
        }
        return closest_points.clearance;
    };

    constexpr double coarse_gradient_step = 1e-5;
    constexpr double fine_gradient_step = 5e-6;
    constexpr double coarse_directional_perturbation = 1e-4;
    constexpr double fine_directional_perturbation = 5e-5;
    constexpr double gradient_absolute_tolerance = 5e-6;
    constexpr double gradient_relative_tolerance = 1e-2;
    constexpr double drift_absolute_tolerance = 1e-3;
    constexpr double drift_relative_tolerance = 2e-2;

    const double clearance = scalar_clearance(joint_pos);
    using ClearanceGradient = LinkClearanceDerivatives::ClearanceGradient;
    ClearanceGradient coarse_gradient = ClearanceGradient::Zero();
    ClearanceGradient fine_gradient = ClearanceGradient::Zero();
    for (std::size_t joint_index = 0; joint_index < kDof; ++joint_index) {
        JointVector coarse_plus = joint_pos;
        JointVector coarse_minus = joint_pos;
        const Eigen::Index index = static_cast<Eigen::Index>(joint_index);
        coarse_plus(index) += coarse_gradient_step;
        coarse_minus(index) -= coarse_gradient_step;
        coarse_gradient(index) = (
            scalar_clearance(coarse_plus) - scalar_clearance(coarse_minus)
        ) / (2.0 * coarse_gradient_step);

        JointVector fine_plus = joint_pos;
        JointVector fine_minus = joint_pos;
        fine_plus(index) += fine_gradient_step;
        fine_minus(index) -= fine_gradient_step;
        fine_gradient(index) = (
            scalar_clearance(fine_plus) - scalar_clearance(fine_minus)
        ) / (2.0 * fine_gradient_step);
    }

    const auto gradient_converged = [
        gradient_absolute_tolerance,
        gradient_relative_tolerance
    ](
        const ClearanceGradient& coarse,
        const ClearanceGradient& fine
    ) {
        if (!coarse.allFinite() || !fine.allFinite()) {
            return false;
        }
        const auto difference = (coarse - fine).cwiseAbs();
        const auto scale = coarse.cwiseAbs().cwiseMax(fine.cwiseAbs());
        return (
            difference.array()
            <= gradient_absolute_tolerance
                + gradient_relative_tolerance * scale.array()
        ).all();
    };
    const auto drift_converged = [
        drift_absolute_tolerance,
        drift_relative_tolerance
    ](
        const double coarse,
        const double fine
    ) {
        if (!std::isfinite(coarse) || !std::isfinite(fine)) {
            return false;
        }
        const double scale = std::max(std::abs(coarse), std::abs(fine));
        return std::abs(fine - coarse)
            <= drift_absolute_tolerance + drift_relative_tolerance * scale;
    };

    LinkClearanceDerivatives result;
    result.clearance = clearance;
    result.gradient = fine_gradient;
    result.gradient_converged = gradient_converged(
        coarse_gradient,
        fine_gradient
    );
    result.clearance_rate = (result.gradient * joint_vel)(0, 0);
    result.directional_drift_converged = true;

    const double velocity_infinity_norm = joint_vel.cwiseAbs().maxCoeff();
    if (velocity_infinity_norm > 1e-10) {
        const auto directional_second_difference = [
            &scalar_clearance,
            &joint_pos,
            &joint_vel,
            clearance,
            velocity_infinity_norm
        ](const double max_joint_perturbation) {
            const double time_step =
                max_joint_perturbation / velocity_infinity_norm;
            const JointVector perturbation = time_step * joint_vel;
            return (
                scalar_clearance(joint_pos + perturbation)
                - 2.0 * clearance
                + scalar_clearance(joint_pos - perturbation)
            ) / (time_step * time_step);
        };
        const double coarse_drift = directional_second_difference(
            coarse_directional_perturbation
        );
        const double fine_drift = directional_second_difference(
            fine_directional_perturbation
        );
        result.directional_drift = fine_drift;
        result.directional_drift_converged = drift_converged(
            coarse_drift,
            fine_drift
        );
    }

    return result;
}

// Get mass matrix
Eigen::MatrixXd Fr3Mujoco::massMatrix() const
{
    using RowMajorMatrix =
        Eigen::Matrix<mjtNum, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    RowMajorMatrix full_mass_matrix(model_->nv, model_->nv);
    mj_fullM(model_, data_, full_mass_matrix.data());

    Eigen::MatrixXd mass_matrix(kDof, kDof);

    for (std::size_t row = 0; row < kDof; ++row) {
        for (std::size_t column = 0; column < kDof; ++column) {
            mass_matrix(row, column) =
                full_mass_matrix(dof_adr_[row], dof_adr_[column]);
        }
    }

    return mass_matrix;
}

double Fr3Mujoco::timeStep() const{
    return model_->opt.timestep;
}

// Compute zero configuration
Fr3Mujoco::ZeroConfiguration Fr3Mujoco::buildZeroConfiguration() const{
    ZeroConfiguration zeroConfigResult;
    Eigen::Matrix4d T_cumulative = Eigen::Matrix4d::Identity();
    
    for (std::size_t i = 0; i < kDof; ++i){
        const int link_id = link_body_ids_[i];

        Eigen::Map<const Eigen::Vector3d> pos(model_->body_pos + 3 * link_id);
        
        const Eigen::Quaterniond quaternion =
            quaternionFromWxyz(model_->body_quat + 4 * link_id);

        Eigen::Matrix4d T_local = math::se3::poseToTransform(pos, quaternion);
        T_cumulative = T_cumulative * T_local;
        zeroConfigResult.T_base_body[i] = T_cumulative;
    }
    Eigen::Map<const Eigen::Vector3d> eepos(model_->site_pos + 3 * ee_site_id_);
    const Eigen::Quaterniond ee_quaternion =
        quaternionFromWxyz(model_->site_quat + 4 * ee_site_id_);

    zeroConfigResult.M = T_cumulative * math::se3::poseToTransform(eepos, ee_quaternion);

    return zeroConfigResult;
}

// Compute screw-axes
Fr3Mujoco::ScrewAxes Fr3Mujoco::buildScrewAxes() const{
    ScrewAxes screwAxes;

    for (std::size_t i = 0; i < kDof; ++i){
        // read from zero-configuration
        Eigen::Matrix3d R_base_body = zero_config_.T_base_body[i].block<3, 3>(0, 0);
        Eigen::Vector3d p_base_body = zero_config_.T_base_body[i].block<3, 1>(0, 3);

        // MuJoCo interface
        Eigen::Map<const Eigen::Vector3d> joint_axis_local(model_->jnt_axis + 3 * joint_ids_[i]);
        Eigen::Map<const Eigen::Vector3d> joint_position_local(model_->jnt_pos + 3 * joint_ids_[i]);

        // calculate screw axis element
        Eigen::Vector3d omega_base = R_base_body * joint_axis_local;
        Eigen::Vector3d r_base = R_base_body * joint_position_local + p_base_body;

        screwAxes[i].head<3>() = omega_base;
        screwAxes[i].tail<3>() = - omega_base.cross(r_base);
    }
    return screwAxes;
}

// Set torque
void Fr3Mujoco::setTorque(const JointVector& joint_torque){
    if (joint_torque.size() != static_cast<Eigen::Index>(kDof)) {
        throw std::invalid_argument("FR3 torque vector must contain 7 elements.");
    }
    for (std::size_t i = 0; i < kDof; ++i){
        data_->ctrl[actuator_ids_[i]] = joint_torque[i];
    }
}

// Set (initial) position
void Fr3Mujoco::setPosition(const JointVector& joint_pos){
    if (joint_pos.size() != static_cast<Eigen::Index>(kDof)) {
        throw std::invalid_argument("FR3 position vector must contain 7 elements.");
    }
    for (std::size_t i = 0; i < kDof; ++i){
        data_->qpos[qpos_adr_[i]] = joint_pos[i];
    }
}

// PoE kinematics evaluation (private)
Fr3Mujoco::PoEKinematicsResult Fr3Mujoco::computePoEKinematics(const JointVector& joint_pos) const{
    if (joint_pos.size() != static_cast<Eigen::Index>(kDof)) {
        throw std::invalid_argument("FR3 position vector must contain 7 elements.");
    }
    PoEKinematicsResult poe_result;

    Eigen::Matrix4d T_prefix = Eigen::Matrix4d::Identity();
    SpatialJacobian J_s(6, kDof);

    for (std::size_t i = 0; i < kDof; ++i){
        J_s.col(i) = math::se3::AdMatrix(T_prefix) * screw_axes_[i];
        T_prefix = T_prefix * math::se3::exp(screw_axes_[i], joint_pos(i));
        poe_result.body_positions[i] = (
            T_prefix * zero_config_.T_base_body[i]
        ).block<3, 1>(0, 3);
    }
    Eigen::Matrix4d T_ee = T_prefix * zero_config_.M;

    poe_result.T_ee = T_ee;
    poe_result.spatial_jacobian = J_s;

    return poe_result;
}

// PoE kinematics evaluation (overload)
Fr3Mujoco::PoEKinematicsResult Fr3Mujoco::computePoEKinematics(
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const{
    if (joint_pos.size() != static_cast<Eigen::Index>(kDof)) {
        throw std::invalid_argument("FR3 position vector must contain 7 elements.");
    }
    if (joint_vel.size() != static_cast<Eigen::Index>(kDof)) {
        throw std::invalid_argument("FR3 velocity vector must contain 7 elements.");
    }
    PoEKinematicsResult poe_result;

    Eigen::Matrix4d T_prefix = Eigen::Matrix4d::Identity();
    SpatialJacobian J_s(6, kDof);
    SpatialJacobian J_s_dot(6, kDof);
    Eigen::Matrix<double, 6, 1> prefix_twist = Eigen::Matrix<double, 6, 1>::Zero();

    for (std::size_t i = 0; i < kDof; ++i){
        J_s.col(i) = math::se3::AdMatrix(T_prefix) * screw_axes_[i];
        J_s_dot.col(i) = math::se3::adMatrix(prefix_twist) * J_s.col(i);
        prefix_twist += J_s.col(i) * joint_vel(i);
        T_prefix = T_prefix * math::se3::exp(screw_axes_[i], joint_pos(i));
        poe_result.body_positions[i] = (
            T_prefix * zero_config_.T_base_body[i]
        ).block<3, 1>(0, 3);
    }
    Eigen::Matrix4d T_ee = T_prefix * zero_config_.M;

    poe_result.T_ee = T_ee;
    poe_result.spatial_jacobian = J_s;
    poe_result.spatial_jacobian_dot = J_s_dot;

    return poe_result;
}

std::array<Fr3Mujoco::LinkKinematics, Fr3Mujoco::kDof>
Fr3Mujoco::buildLinkKinematics(
    const PoEKinematicsResult& poe_result,
    const JointVector& joint_vel
) const
{
    std::array<LinkKinematics, kDof> result;
    const SpatialJacobian& spatial_jacobian =
        poe_result.spatial_jacobian;
    const SpatialJacobian* spatial_jacobian_dot =
        poe_result.spatial_jacobian_dot.has_value()
        ? &poe_result.spatial_jacobian_dot.value()
        : nullptr;

    const auto point_jacobian = [
        &spatial_jacobian,
        spatial_jacobian_dot,
        &joint_vel
    ](
        const Eigen::Vector3d& point,
        const Eigen::Index affected_joint_count
    ) {
        FixedPositionJacobian jacobian =
            FixedPositionJacobian::Zero();
        jacobian.leftCols(affected_joint_count) =
            spatial_jacobian.bottomLeftCorner(3, affected_joint_count)
            - math::so3::hat(point)
                * spatial_jacobian.topLeftCorner(3, affected_joint_count);
        Eigen::Vector3d jdot_times_velocity =
            Eigen::Vector3d::Zero();
        if (spatial_jacobian_dot != nullptr) {
            const Eigen::Vector3d point_velocity = jacobian * joint_vel;
            FixedPositionJacobian jacobian_dot =
                FixedPositionJacobian::Zero();
            jacobian_dot.leftCols(affected_joint_count) =
                spatial_jacobian_dot->bottomLeftCorner(
                    3, affected_joint_count
                )
                - math::so3::hat(point_velocity)
                    * spatial_jacobian.topLeftCorner(
                        3, affected_joint_count
                    )
                - math::so3::hat(point)
                    * spatial_jacobian_dot->topLeftCorner(
                        3, affected_joint_count
                    );
            jdot_times_velocity = jacobian_dot * joint_vel;
        }
        return std::pair{jacobian, jdot_times_velocity};
    };

    const Eigen::Vector3d end_effector_position =
        poe_result.T_ee.block<3, 1>(0, 3);
    for (std::size_t index = 0; index < kDof; ++index) {
        result[index].endpoints.first = poe_result.body_positions[index];
        result[index].endpoints.second = index + 1 < kDof
            ? poe_result.body_positions[index + 1]
            : end_effector_position;

        const auto first = point_jacobian(
            result[index].endpoints.first,
            static_cast<Eigen::Index>(index + 1)
        );
        const Eigen::Index second_joint_count =
            index + 1 < kDof
            ? static_cast<Eigen::Index>(index + 2)
            : static_cast<Eigen::Index>(kDof);
        const auto second = point_jacobian(
            result[index].endpoints.second,
            second_joint_count
        );
        result[index].first_position_jacobian = first.first;
        result[index].first_jacobian_dot_times_velocity = first.second;
        result[index].second_position_jacobian = second.first;
        result[index].second_jacobian_dot_times_velocity = second.second;
    }
    return result;
}

// kinematics evaluation (public)
Fr3Mujoco::KinematicsResult Fr3Mujoco::evaluateKinematics(const JointVector& joint_pos) const{
    KinematicsResult kinematics_result;
    PoEKinematicsResult poe_result = computePoEKinematics(joint_pos);

    // T_ee
    kinematics_result.T_ee = poe_result.T_ee;

    // cartesian_jacobian
    CartesianJacobian J_c(6, kDof);
    // J_{c, w} = J_{s, w}
    const SpatialJacobian& J_s = poe_result.spatial_jacobian;
    J_c.topRows<3>() = J_s.topRows<3>();
    // J_{c, v} = J_{s, v} - [p] * J_{s, w}
    Eigen::Vector3d ee_pos = poe_result.T_ee.block<3, 1>(0, 3);
    PositionJacobian J_p =
        J_s.bottomRows<3>() - math::so3::hat(ee_pos) * J_s.topRows<3>();
    J_c.bottomRows<3>() = J_p;
    kinematics_result.cartesian_jacobian = J_c;
    kinematics_result.link_kinematics = buildLinkKinematics(
        poe_result,
        JointVector::Zero(kDof)
    );

    return kinematics_result;
}

// kinematics evaluation (overload)
Fr3Mujoco::KinematicsResult Fr3Mujoco::evaluateKinematics(
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const{
    KinematicsResult kinematics_result;
    PoEKinematicsResult poe_result = computePoEKinematics(joint_pos, joint_vel);

    // T_ee
    kinematics_result.T_ee = poe_result.T_ee;

    // cartesian_jacobian
    CartesianJacobian J_c(6, kDof);
    // J_{c, w} = J_{s, w}
    const SpatialJacobian& J_s = poe_result.spatial_jacobian;
    J_c.topRows<3>() = J_s.topRows<3>();
    // J_{c, v} = J_{s, v} - [p] * J_{s, w}
    Eigen::Vector3d ee_pos = poe_result.T_ee.block<3, 1>(0, 3);
    PositionJacobian J_p =
        J_s.bottomRows<3>() - math::so3::hat(ee_pos) * J_s.topRows<3>();
    J_c.bottomRows<3>() = J_p;
    kinematics_result.cartesian_jacobian = J_c;

    CartesianJacobian J_c_dot(6, kDof);
    Eigen::Vector3d ee_pos_dot = J_p * joint_vel;
    const SpatialJacobian& J_s_dot = poe_result.spatial_jacobian_dot.value();
    J_c_dot.topRows<3>() = J_s_dot.topRows<3>();
    J_c_dot.bottomRows<3>() = J_s_dot.bottomRows<3>()
            - math::so3::hat(ee_pos_dot) * J_s.topRows<3>() 
            - math::so3::hat(ee_pos) * J_s_dot.topRows<3>();
    
    kinematics_result.cartesian_jacobian_dot = J_c_dot;
    kinematics_result.link_kinematics = buildLinkKinematics(
        poe_result,
        joint_vel
    );

    return kinematics_result;
}

Fr3Mujoco::LinkPointKinematics
Fr3Mujoco::evaluateLinkPointKinematics(
    const std::size_t link_index,
    const Eigen::Vector3d& point_position,
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }
    if (!point_position.allFinite()) {
        throw std::invalid_argument(
            "FR3 link point position must be finite."
        );
    }

    const PoEKinematicsResult poe_result =
        computePoEKinematics(joint_pos, joint_vel);
    const SpatialJacobian& spatial_jacobian =
        poe_result.spatial_jacobian;
    const SpatialJacobian& spatial_jacobian_dot =
        poe_result.spatial_jacobian_dot.value();

    LinkPointKinematics result;
    result.position = point_position;
    result.position_jacobian = PositionJacobian::Zero(3, kDof);
    PositionJacobian position_jacobian_dot =
        PositionJacobian::Zero(3, kDof);

    const Eigen::Index affected_joint_count =
        static_cast<Eigen::Index>(link_index + 1);
    result.position_jacobian.leftCols(affected_joint_count) =
        spatial_jacobian.bottomLeftCorner(3, affected_joint_count)
        - math::so3::hat(point_position)
            * spatial_jacobian.topLeftCorner(3, affected_joint_count);

    const Eigen::Vector3d point_velocity =
        result.position_jacobian * joint_vel;
    position_jacobian_dot.leftCols(affected_joint_count) =
        spatial_jacobian_dot.bottomLeftCorner(3, affected_joint_count)
        - math::so3::hat(point_velocity)
            * spatial_jacobian.topLeftCorner(3, affected_joint_count)
        - math::so3::hat(point_position)
            * spatial_jacobian_dot.topLeftCorner(3, affected_joint_count);
    result.jacobian_dot_times_velocity =
        position_jacobian_dot * joint_vel;
    return result;
}

Fr3Mujoco::LinkPointKinematics
Fr3Mujoco::evaluateLinkPointKinematics(
    const std::size_t link_index,
    const double closest_parameter,
    const Eigen::Vector3d& closest_point,
    const KinematicsResult& kinematics,
    const JointVector& joint_vel
) const
{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }
    if (
        !std::isfinite(closest_parameter) ||
        closest_parameter < 0.0 || closest_parameter > 1.0 ||
        !closest_point.allFinite() ||
        joint_vel.size() != static_cast<Eigen::Index>(kDof) ||
        !joint_vel.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 analytical point kinematics received invalid inputs."
        );
    }

    const double parameter = std::clamp(closest_parameter, 0.0, 1.0);
    const auto cached_access_start = std::chrono::steady_clock::now();
    const LinkKinematics& link = kinematics.link_kinematics[link_index];
    const double cached_access_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - cached_access_start
        ).count();
    const auto interpolation_start = std::chrono::steady_clock::now();
    LinkPointKinematics result;
    result.position = closest_point;
    if (parameter <= 0.0) {
        result.position_jacobian = link.first_position_jacobian;
        result.jacobian_dot_times_velocity =
            link.first_jacobian_dot_times_velocity;
    } else if (parameter >= 1.0) {
        result.position_jacobian = link.second_position_jacobian;
        result.jacobian_dot_times_velocity =
            link.second_jacobian_dot_times_velocity;
    } else {
        result.position_jacobian =
            (1.0 - parameter) * link.first_position_jacobian
            + parameter * link.second_position_jacobian;
        result.jacobian_dot_times_velocity =
            (1.0 - parameter)
                * link.first_jacobian_dot_times_velocity
            + parameter * link.second_jacobian_dot_times_velocity;
    }
    result.timing.cached_endpoint_kinematics_access_time_us =
        cached_access_time_us;
    result.timing.analytical_interpolation_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - interpolation_start
        ).count();
    return result;
}

Fr3Mujoco::LinkPointKinematics
Fr3Mujoco::evaluateLinkPointKinematics(
    const std::size_t link_index,
    const double link_radius,
    const math::collision::ObstacleGeometry& obstacle_geometry,
    const math::collision::ClosestPoints& closest_points,
    const KinematicsResult& kinematics,
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const
{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }
    const auto parameter_extraction_start = std::chrono::steady_clock::now();
    const LinkCapsuleEndpoints& endpoints =
        kinematics.link_kinematics[link_index].endpoints;
    const Eigen::Vector3d direction =
        endpoints.second - endpoints.first;
    const double direction_squared = direction.squaredNorm();
    const double raw_parameter =
        std::isfinite(closest_points.robot_parameter)
        ? closest_points.robot_parameter
        : (direction_squared <= 1e-24
            ? 0.0
            : (closest_points.robot_point - endpoints.first).dot(direction)
                / direction_squared);
    const double closest_parameter = std::clamp(raw_parameter, 0.0, 1.0);
    const double parameter_extraction_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - parameter_extraction_start
        ).count();

    const auto classification_start = std::chrono::steady_clock::now();
    const bool smooth = isSmoothClosestPoint(
        obstacle_geometry,
        closest_points,
        raw_parameter,
        direction
    );
    const double classification_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - classification_start
        ).count();
    if (smooth) {
        LinkPointKinematics result = evaluateLinkPointKinematics(
            link_index,
            closest_parameter,
            closest_points.robot_point,
            kinematics,
            joint_vel
        );
        result.timing.closest_parameter_extraction_time_us =
            parameter_extraction_time_us;
        result.timing.feature_classification_time_us =
            classification_time_us;
        return result;
    }

    const auto derivative_checks_start = std::chrono::steady_clock::now();
    LinkPointKinematics result = evaluateLinkPointKinematics(
        link_index,
        link_radius,
        obstacle_geometry,
        joint_pos,
        joint_vel
    );
    result.timing.closest_parameter_extraction_time_us =
        parameter_extraction_time_us;
    result.timing.feature_classification_time_us = classification_time_us;
    result.timing.derivative_perturbation_checks_time_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - derivative_checks_start
        ).count();
    return result;
}

Fr3Mujoco::LinkPointKinematics
Fr3Mujoco::evaluateLinkPointKinematics(
    const std::size_t link_index,
    const double link_radius,
    const math::collision::ObstacleGeometry& obstacle_geometry,
    const JointVector& joint_pos,
    const JointVector& joint_vel
) const{
    if (link_index >= kDof) {
        throw std::out_of_range("FR3 link index is out of range.");
    }
    if (
        joint_pos.size() != static_cast<Eigen::Index>(kDof) ||
        joint_vel.size() != static_cast<Eigen::Index>(kDof) ||
        !joint_pos.allFinite() ||
        !joint_vel.allFinite()
    ) {
        throw std::invalid_argument(
            "FR3 closest-point kinematics requires 7 finite joint positions and velocities."
        );
    }
    if (!std::isfinite(link_radius) || link_radius < 0.0) {
        throw std::invalid_argument(
            "FR3 link capsule radius must be finite and non-negative."
        );
    }

    const auto closest_points = [&](const JointVector& evaluated_position) {
        const LinkCapsuleEndpoints endpoints =
            computeLinkCapsuleEndpoints(link_index, evaluated_position);
        const math::collision::Capsule link_capsule{
            endpoints.first,
            endpoints.second,
            link_radius
        };
        math::collision::validateCapsule(link_capsule);
        return math::collision::closestPoints(
            link_capsule,
            obstacle_geometry
        );
    };
    const auto closest_point = [&](const JointVector& evaluated_position) {
        return closest_points(evaluated_position).robot_point;
    };
    const auto closest_parameter = [
        this,
        link_index
    ](
        const JointVector& evaluated_position,
        const Eigen::Vector3d& point
    ) {
        const LinkCapsuleEndpoints endpoints =
            computeLinkCapsuleEndpoints(link_index, evaluated_position);
        const Eigen::Vector3d direction =
            endpoints.second - endpoints.first;
        if (direction.squaredNorm() <= 1e-24) {
            return 0.0;
        }
        return std::clamp(
            (point - endpoints.first).dot(direction)
                / direction.squaredNorm(),
            0.0,
            1.0
        );
    };
    const Eigen::Index affected_joint_count =
        static_cast<Eigen::Index>(link_index + 1);
    const auto numerical_jacobian = [
        &closest_point,
        affected_joint_count
    ](const JointVector& evaluated_position, const double step) {
        PositionJacobian jacobian = PositionJacobian::Zero(3, kDof);
        for (Eigen::Index joint_index = 0;
             joint_index < affected_joint_count;
             ++joint_index) {
            JointVector forward_position = evaluated_position;
            JointVector backward_position = evaluated_position;
            forward_position(joint_index) += step;
            backward_position(joint_index) -= step;
            jacobian.col(joint_index) =
                (closest_point(forward_position)
                    - closest_point(backward_position))
                / (2.0 * step);
        }
        return jacobian;
    };

    const auto converged = [](const auto& coarse, const auto& fine) {
        constexpr double absolute_tolerance = 1e-5;
        constexpr double relative_tolerance = 1e-2;
        const double scale = std::max(
            1.0,
            std::max(coarse.norm(), fine.norm())
        );
        return (fine - coarse).norm()
            <= absolute_tolerance + relative_tolerance * scale;
    };

    constexpr double jacobian_step = 1e-6;
    LinkPointKinematics result;
    result.position = closest_point(joint_pos);
    double coarse_jacobian_step = jacobian_step;
    PositionJacobian coarse_jacobian = numerical_jacobian(
        joint_pos, coarse_jacobian_step
    );
    PositionJacobian fine_jacobian = numerical_jacobian(
        joint_pos, 0.5 * coarse_jacobian_step
    );
    bool jacobian_converged = converged(
        coarse_jacobian, fine_jacobian
    );
    result.position_jacobian = fine_jacobian;
    bool classical_derivative = jacobian_converged;

    if (joint_vel.isZero(1e-14)) {
        result.jacobian_dot_times_velocity = Eigen::Vector3d::Zero();
        if (!classical_derivative) {
            // With no velocity there is no forward direction that selects
            // one side of a non-unique witness. Use the exact witness returned
            // by collision detection as an explicit active-branch element of
            // the generalized Jacobian.
            result = evaluateLinkPointKinematics(
                link_index,
                result.position,
                joint_pos,
                joint_vel
            );
            result.uses_generalized_derivative = true;
        }
    } else {
        constexpr double directional_joint_step = 1e-3;
        double coarse_time_step = directional_joint_step
            / std::max(1.0, joint_vel.cwiseAbs().maxCoeff());
        const auto directional_acceleration = [
            &closest_point,
            &joint_pos,
            &joint_vel,
            &result
        ](const double time_step) -> Eigen::Vector3d {
            return (
                closest_point(joint_pos + time_step * joint_vel)
                - 2.0 * result.position
                + closest_point(joint_pos - time_step * joint_vel)
            ) / (time_step * time_step);
        };
        Eigen::Vector3d coarse_acceleration =
            directional_acceleration(coarse_time_step);
        double fine_time_step = 0.5 * coarse_time_step;
        Eigen::Vector3d fine_acceleration =
            directional_acceleration(fine_time_step);
        const bool acceleration_converged = converged(
            coarse_acceleration, fine_acceleration
        );
        classical_derivative =
            classical_derivative && acceleration_converged;
        if (classical_derivative) {
            result.jacobian_dot_times_velocity = fine_acceleration;
        } else {
            // At a feature switch the classical two-sided derivative does
            // not exist. Follow the exact forward branch selected by qdot.
            // All perturbed points below are recomputed through closestPoints,
            // so sliding of the segment parameter remains in both J and
            // Jdot*qdot.
            constexpr double branch_joint_step = 1e-4;
            const double branch_time_step = branch_joint_step
                / std::max(1.0, joint_vel.cwiseAbs().maxCoeff());
            const JointVector first_forward_position =
                joint_pos + branch_time_step * joint_vel;
            const JointVector second_forward_position =
                joint_pos + 2.0 * branch_time_step * joint_vel;
            const double first_forward_parameter = closest_parameter(
                first_forward_position,
                closest_point(first_forward_position)
            );
            const double current_parameter = closest_parameter(
                joint_pos, result.position
            );
            constexpr double distant_feature_parameter_change = 0.25;
            const bool crossed_distant_feature =
                std::abs(first_forward_parameter - current_parameter)
                > distant_feature_parameter_change;
            if (crossed_distant_feature) {
                const bool current_feature_is_endpoint =
                    current_parameter <= 1e-9 ||
                    current_parameter >= 1.0 - 1e-9;
                if (!current_feature_is_endpoint) {
                    throw std::runtime_error(
                        "FR3 closest-point kinematics crossed a distant witness feature from an interior closest point."
                    );
                }
                // The finite-difference stencil crossed a future event, but
                // the current exact endpoint remains the locally active
                // feature. Its material-point kinematics is the classical
                // derivative on the current side of that event.
                result = evaluateLinkPointKinematics(
                    link_index,
                    result.position,
                    joint_pos,
                    joint_vel
                );
                result.uses_generalized_derivative = true;
            } else {
                const PositionJacobian first_forward_jacobian =
                    numerical_jacobian(
                        first_forward_position,
                        0.5 * jacobian_step
                    );
                const PositionJacobian second_forward_jacobian =
                    numerical_jacobian(
                        second_forward_position,
                        0.5 * jacobian_step
                    );
                result.position_jacobian =
                    2.0 * first_forward_jacobian
                    - second_forward_jacobian;

                const Eigen::Vector3d first_forward_point =
                    closest_point(first_forward_position);
                const Eigen::Vector3d second_forward_point =
                    closest_point(second_forward_position);
                const Eigen::Vector3d third_forward_point =
                    closest_point(
                        joint_pos + 3.0 * branch_time_step * joint_vel
                    );
                result.jacobian_dot_times_velocity =
                    (2.0 * result.position
                        - 5.0 * first_forward_point
                        + 4.0 * second_forward_point
                        - third_forward_point)
                    / (branch_time_step * branch_time_step);
                result.uses_generalized_derivative = true;
            }
        }
    }

    if (
        !result.position.allFinite() ||
        !result.position_jacobian.allFinite() ||
        !result.jacobian_dot_times_velocity.allFinite()
    ) {
        throw std::runtime_error(
            "FR3 closest-point kinematics produced a non-finite value."
        );
    }
    return result;
}

}// fr3 namespace
