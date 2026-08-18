#include "fr3_mujoco.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
#include <array>
#include <unsupported/Eigen/MatrixFunctions>

Fr3Mujoco::Fr3Mujoco(const mjModel* model, mjData* data)
    : model_(model),
      data_(data)
{
    if (model_ == nullptr || data_ == nullptr) {
        throw std::invalid_argument("Input pointer shouldn't be nullptr!");
    }

    for (int i = 0; i < kDof; i ++){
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

Eigen::Matrix3d Fr3Mujoco::skewSymmetricMatrix(const Eigen::Vector3d& p){
    Eigen::Matrix3d ss_matrix;
    ss_matrix << 0, - p(2), p(1),
                p(2), 0, - p(0),
                - p(1), p(0), 0;
    return ss_matrix;
}

Eigen::Matrix4d Fr3Mujoco::screwToSe3(const Fr3Mujoco::ScrewAxis& screwAxis){
    Eigen::Matrix4d se3Matrix = Eigen::Matrix4d::Zero();
    se3Matrix.block<3, 3>(0, 0) = skewSymmetricMatrix(screwAxis.head<3>());
    se3Matrix.block<3, 1>(0, 3) = screwAxis.tail<3>();
    return se3Matrix;
}


Eigen::Matrix<double, 6, 6> Fr3Mujoco::adjointMatrix(const Eigen::Matrix4d& T){
    Eigen::Matrix<double, 6, 6> adjoint = Eigen::Matrix<double, 6, 6>::Zero();

    Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    Eigen::Vector3d position = T.block<3, 1>(0, 3);

    adjoint.block<3, 3>(0, 0) = R;
    adjoint.block<3, 3>(3, 0) = skewSymmetricMatrix(position) * R;
    adjoint.block<3, 3>(3, 3) = R;
    return adjoint;
}

// Get pos
Fr3Mujoco::JointVector Fr3Mujoco::q() const{
    JointVector q;
    for (int i = 0; i < kDof; i ++){
        q(i) = data_->qpos[qpos_adr_[i]];
    }
    return q;
}

// Get vel
Fr3Mujoco::JointVector Fr3Mujoco::dq() const{
    JointVector dq;
    for (int i = 0; i < kDof; i ++){
        dq(i) = data_->qvel[dof_adr_[i]];
    }
    return dq;
}

// Get bias torque compensation
Fr3Mujoco::JointVector Fr3Mujoco::biasCompensation() const{
    Fr3Mujoco::JointVector torque;
    for (int i = 0; i < kDof; i ++){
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

// Compute zero configuration
Fr3Mujoco::ZeroConfiguration Fr3Mujoco::buildZeroConfiguration() const{
    ZeroConfiguration zeroConfigResult;
    Eigen::Matrix4d T_cumulative = Eigen::Matrix4d::Identity();
    
    for (int i = 0; i < kDof; i ++){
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

    for (int i = 0; i < kDof; i ++){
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
    for (int i = 0; i < kDof; i++){
        data_->ctrl[actuator_ids_[i]] = joint_torque[i];
    }
}

// Set (initial) position
void Fr3Mujoco::setPosition(const JointVector& joint_pos){
    for (int i = 0; i < kDof; i++){
        data_->qpos[qpos_adr_[i]] = joint_pos[i];
    }
}

// Forward Kinematics
Eigen::Matrix4d Fr3Mujoco::forwardKinematics(const JointVector& joint_pos) const{
    Eigen::Matrix4d T_fk = Eigen::Matrix4d::Identity();
    for (int i = 0; i < kDof; ++ i){
        T_fk = T_fk * screwToSe3(screw_axes_[i] * joint_pos(i)).exp();
    }
    T_fk = T_fk * zero_config_.M;
    return T_fk;
}

// Space Jacobian (6*kDof, where first 3 rows J_omega, second 3 rows J_velocity)
Fr3Mujoco::SpatialJacobian Fr3Mujoco::spaceJacobian(const JointVector& joint_pos) const{
    SpatialJacobian space_jacobian;
    Eigen::Matrix4d T_prefix = Eigen::Matrix4d::Identity();
    for (int i = 0; i < kDof; ++ i){
        space_jacobian.col(i) = adjointMatrix(T_prefix) * screw_axes_[i];

        T_prefix *= (screwToSe3(screw_axes_[i]) * joint_pos(i)).exp();
    }
    return space_jacobian;
}

// Position Jacobian (3*kDof)
Fr3Mujoco::Jacobian Fr3Mujoco::positionJacobian(const JointVector& joint_pos) const{
    Jacobian position_jacobian;
    Eigen::Vector3d ee_pos = forwardKinematics(joint_pos).block<3, 1>(0, 3);
    SpatialJacobian space_jacobian = spaceJacobian(joint_pos);

    position_jacobian = space_jacobian.block<3, 7>(3, 0) - skewSymmetricMatrix(ee_pos) * space_jacobian.block<3, 7>(0, 0);

    return position_jacobian;
}

// Cartisian/Geometric Jacobian (6*kDof)
Fr3Mujoco::CartesianJacobian Fr3Mujoco::cartesianJacobian(const JointVector& joint_pos) const{
    CartesianJacobian cartisian_jacobian;
    cartisian_jacobian.block<3, 7>(0, 0) = spaceJacobian(joint_pos).block<3, 7>(0, 0);
    cartisian_jacobian.block<3, 7>(3, 0) = positionJacobian(joint_pos);
    return cartisian_jacobian;
}