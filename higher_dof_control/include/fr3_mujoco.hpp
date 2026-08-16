#pragma once
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <array>

class Fr3Mujoco{
public:
    static constexpr int kDof = 7;
    using JointVector = Eigen::Matrix<double, kDof, 1>;

    Fr3Mujoco(const mjModel* model, mjData* data);

    // Gets
    JointVector q() const;
    JointVector dq() const;
    Eigen::Vector3d eePosition() const; 
    JointVector biasCompensation() const;

    // Sets
    void setTorque(const JointVector& joint_torque);
    void setPosition(const JointVector& joint_pos);

    // TODO ee orientation

private:
    const mjModel* model_;
    mjData* data_;

    std::array<int, kDof> joint_ids_;
    std::array<int, kDof> actuator_ids_;

    int ee_site_id_;

    std::array<int, kDof> qpos_adr_;
    std::array<int, kDof> dof_adr_;
};