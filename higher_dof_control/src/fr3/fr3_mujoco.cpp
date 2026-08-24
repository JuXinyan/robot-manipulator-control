#include <iostream>
#include <stdexcept>
#include <string>
#include <array>
#include <cassert>
#include <unsupported/Eigen/MatrixFunctions>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"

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
        
        if (joint_ids_[i] == -1) {
            throw std::runtime_error("Can't find joint: " + joint_name);
        }
        if (actuator_ids_[i] == -1) {
            throw std::runtime_error("Can't find actuator: " + joint_name);
        }

        qpos_adr_[i] = model_->jnt_qposadr[current_joint_id];
        dof_adr_[i] = model_->jnt_dofadr[current_joint_id];
    }
    ee_site_id_ = mj_name2id(model_, mjOBJ_SITE, "attachment_site");
    if (ee_site_id_ == -1) {
        throw std::runtime_error("Can't find end-effector site!");
    }

    zero_config_ = buildZeroConfiguration();
    screw_axes_ = buildScrewAxes();
}

// Private Mathematical Helpers
Eigen::Matrix4d Fr3Mujoco::poseToTransform(
        const Eigen::Vector3d& position,
        const Eigen::Vector4d& quaternion)
{
    Eigen::Matrix4d transferMatrix = Eigen::Matrix4d::Identity();

    Eigen::Quaterniond quat(quaternion(0), quaternion(1), quaternion(2), quaternion(3));
    quat.normalize();

    Eigen::Matrix3d R = quat.toRotationMatrix();
    transferMatrix.block<3, 3>(0, 0) = R;
    transferMatrix.block<3, 1>(0, 3) = position;

    return transferMatrix;
}

Eigen::Matrix<double, 6, 6> Fr3Mujoco::adjointMatrix(const Eigen::Matrix4d& T){
    Eigen::Matrix<double, 6, 6> adjoint = Eigen::Matrix<double, 6, 6>::Zero();

    Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    Eigen::Vector3d position = T.block<3, 1>(0, 3);

    adjoint.block<3, 3>(0, 0) = R;
    adjoint.block<3, 3>(3, 0) = math::so3::hat(position) * R;
    adjoint.block<3, 3>(3, 3) = R;
    return adjoint;
}

// Get joint limits
JointLimits Fr3Mujoco::jointLimits() const{
    JointLimits joint_limits;
    joint_limits.lower.resize(kDof);
    joint_limits.upper.resize(kDof);
    for (std::size_t i = 0; i < kDof; ++i){
        joint_limits.lower(i) = model_->jnt_range[2 * joint_ids_[i]];
        joint_limits.upper(i) = model_->jnt_range[2 * joint_ids_[i] + 1];
    }
    const auto valid_limits = (joint_limits.upper.array() > joint_limits.lower.array());
    assert(valid_limits.all());
    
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

// Compute zero configuration
Fr3Mujoco::ZeroConfiguration Fr3Mujoco::buildZeroConfiguration() const{
    ZeroConfiguration zeroConfigResult;
    Eigen::Matrix4d T_cumulative = Eigen::Matrix4d::Identity();
    
    for (std::size_t i = 0; i < kDof; ++i){
        std::string link_name = "fr3_link" + std::to_string(i + 1);
        int link_id = mj_name2id(model_, mjOBJ_BODY, link_name.c_str());
        if (link_id == -1) {
            throw std::runtime_error("Can't find body: " + link_name);
        }

        Eigen::Map<const Eigen::Vector3d> pos(model_->body_pos + 3 * link_id);
        Eigen::Map<const Eigen::Vector4d> quat(model_->body_quat + 4 * link_id);

        Eigen::Matrix4d T_local = poseToTransform(pos, quat);
        T_cumulative = T_cumulative * T_local;
        zeroConfigResult.T_base_body[i] = T_cumulative;
    }
    Eigen::Map<const Eigen::Vector3d> eepos(model_->site_pos + 3 * ee_site_id_);
    Eigen::Map<const Eigen::Vector4d> eequat(model_->site_quat + 4 * ee_site_id_);

    zeroConfigResult.M = T_cumulative * poseToTransform(eepos, eequat);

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
        J_s.col(i) = adjointMatrix(T_prefix) * screw_axes_[i];
        T_prefix = T_prefix * math::se3::exp(screw_axes_[i], joint_pos(i));
    }
    Eigen::Matrix4d T_ee = T_prefix * zero_config_.M;

    poe_result.T_ee = T_ee;
    poe_result.spatial_jacobian = J_s;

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

}// fr3 namespace
