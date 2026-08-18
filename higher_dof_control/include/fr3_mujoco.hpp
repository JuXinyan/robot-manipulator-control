#pragma once
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <array>

class Fr3Mujoco{
public:
    static constexpr int kDof = 7;
    using JointVector = Eigen::Matrix<double, kDof, 1>;
    using SpatialJacobian = Eigen::Matrix<double, 6, kDof>;
    using CartesianJacobian = Eigen::Matrix<double, 6, kDof>;
    using Jacobian = Eigen::Matrix<double, 3, kDof>;

    Fr3Mujoco(const mjModel* model, mjData* data);

    // Gets
    JointVector q() const;
    JointVector dq() const;
    JointVector biasCompensation() const;
    // Mujoco interface (used to validate)
    Eigen::Vector3d eePosition() const; 
    Eigen::Matrix3d eeOrientation()const;

    // Sets
    void setTorque(const JointVector& joint_torque);
    void setPosition(const JointVector& joint_pos);

    // FK
    Eigen::Matrix4d forwardKinematics(const JointVector& joint_pos) const;
    // Jacobian
    SpatialJacobian spaceJacobian(const JointVector& joint_pos) const; // 6*kDof
    Jacobian positionJacobian(const JointVector& joint_pos) const; // 3*kDof
    CartesianJacobian cartesianJacobian(const JointVector& joint_pos) const; // 6*kDof

private:
    using ScrewAxis = Eigen::Matrix<double, 6, 1>;
    using ScrewAxes = std::array<ScrewAxis, kDof>;

    const mjModel* model_;
    mjData* data_;

    std::array<int, kDof> joint_ids_;
    std::array<int, kDof> actuator_ids_;
    int ee_site_id_;
    std::array<int, kDof> qpos_adr_;
    std::array<int, kDof> dof_adr_;
    
    // Data Structures
    struct ZeroConfiguration {
        std::array<Eigen::Matrix4d, kDof> T_base_body;
        Eigen::Matrix4d M;
    };

    ZeroConfiguration zero_config_;
    ScrewAxes screw_axes_;

    // Mathematical Helpers
    static Eigen::Matrix4d poseToTransform(
        const Eigen::Vector3d& position,
        const Eigen::Vector4d& quaternion
    );
    static Eigen::Matrix3d skewSymmetricMatrix(const Eigen::Vector3d& p);
    static Eigen::Matrix4d screwToSe3(const ScrewAxis& screwAxis);
    static Eigen::Matrix<double, 6, 6> adjointMatrix(const Eigen::Matrix4d& T);

    // Private Methods
    ZeroConfiguration buildZeroConfiguration() const;
    ScrewAxes buildScrewAxes() const;

};