#include <iostream>
#include <stdexcept>
#include <string>
#include <array>
#include <cassert>
#include <unsupported/Eigen/MatrixFunctions>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "math/se3.hpp"

namespace {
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
    obstacle_body_id_ = mj_name2id(model_, mjOBJ_BODY, "static_obstacle");
    obstacle_geom_id_ = mj_name2id(model_, mjOBJ_GEOM, "static_obstacle_geom");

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

Eigen::Vector3d Fr3Mujoco::obstaclePosition() const{
    if (obstacle_body_id_ == -1) {
        throw std::runtime_error("Can't find static obstacle body!");
    }
    const mjtNum* obstacle_position_ptr = data_->xpos + 3 * obstacle_body_id_;
    Eigen::Map<const Eigen::Vector3d> obstacle_position(obstacle_position_ptr);

    return obstacle_position;
}

double Fr3Mujoco::obstacleRadius() const{
    if (obstacle_geom_id_ == -1) {
        throw std::runtime_error("Can't find static obstacle geom!");
    }
    if (model_->geom_type[obstacle_geom_id_] != mjGEOM_SPHERE) {
        throw std::runtime_error("Static obstacle geom must be a sphere!");
    }
    return model_->geom_size[3 * obstacle_geom_id_];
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
    }
    Eigen::Matrix4d T_ee = T_prefix * zero_config_.M;

    poe_result.T_ee = T_ee;
    poe_result.spatial_jacobian = J_s;
    poe_result.spatial_jacobian_dot = J_s_dot;

    return poe_result;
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

}// fr3 namespace
