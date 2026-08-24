#pragma once
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <array>
#include <cstddef>

#include "fr3/fr3_types.hpp"
#include "math/se3.hpp"

namespace fr3{

class Fr3Mujoco{
public:
    static constexpr std::size_t kDof = 7;

    Fr3Mujoco(const mjModel* model, mjData* data);

    // Data Structures
    struct KinematicsResult {
        Eigen::Matrix4d T_ee;
        CartesianJacobian cartesian_jacobian;
    };

    // Gets
    JointLimits jointLimits() const;
    JointVector q() const;
    JointVector dq() const;
    JointVector biasCompensation() const;
    // Mujoco interface (used to validate)
    Eigen::Vector3d eePosition() const; 
    Eigen::Matrix3d eeOrientation() const;
    Eigen::MatrixXd massMatrix() const;

    // Sets
    void setTorque(const JointVector& joint_torque);
    void setPosition(const JointVector& joint_pos);

    // FK
    KinematicsResult evaluateKinematics(const JointVector& joint_pos) const;

private:
    using ScrewAxes = std::array<math::se3::ScrewAxis, kDof>;
    using SpatialJacobian =
        Eigen::Matrix<double, 6, Eigen::Dynamic>;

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
    struct PoEKinematicsResult {
        Eigen::Matrix4d T_ee;
        SpatialJacobian spatial_jacobian;
    };

    ZeroConfiguration zero_config_;
    ScrewAxes screw_axes_;

    // Mathematical Helpers
    static Eigen::Matrix4d poseToTransform(
        const Eigen::Vector3d& position,
        const Eigen::Vector4d& quaternion
    );
    static Eigen::Matrix<double, 6, 6> adjointMatrix(const Eigen::Matrix4d& T);

    // Private Methods
    ZeroConfiguration buildZeroConfiguration() const;
    ScrewAxes buildScrewAxes() const;
    PoEKinematicsResult computePoEKinematics(const JointVector& joint_pos) const;
};

}// fr3 namespace
