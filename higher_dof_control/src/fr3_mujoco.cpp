#include "fr3_mujoco.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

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

// Get ee-pos
Eigen::Vector3d Fr3Mujoco::eePosition() const{
    Eigen::Vector3d eePosition;
    eePosition(0) = data_->site_xpos[3 * ee_site_id_ + 0];
    eePosition(1) = data_->site_xpos[3 * ee_site_id_ + 1];
    eePosition(2) = data_->site_xpos[3 * ee_site_id_ + 2];

    return eePosition;
}

// Get bias torque compensation
Fr3Mujoco::JointVector Fr3Mujoco::biasCompensation() const{
    Fr3Mujoco::JointVector torque;
    for (int i = 0; i < kDof; i ++){
        torque(i) = data_->qfrc_bias[dof_adr_[i]];
    }

    return torque;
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
        data_->qpos[joint_ids_[i]] = joint_pos[i];
    }
}