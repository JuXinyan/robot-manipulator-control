#pragma once
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "fr3/fr3_types.hpp"
#include "math/collision_geometry.hpp"
#include "math/se3.hpp"
#include "robot/joint_limits.hpp"

namespace fr3{

class Fr3Mujoco{
public:
    static constexpr std::size_t kDof = 7;
    static constexpr double kCollisionSphereMaximumSpacing = 0.08;

    Fr3Mujoco(const mjModel* model, mjData* data);

    // Data Structures
    struct LinkCapsuleEndpoints {
        Eigen::Vector3d first;
        Eigen::Vector3d second;
    };
    using FixedPositionJacobian = Eigen::Matrix<double, 3, kDof>;
    struct LinkKinematics {
        LinkCapsuleEndpoints endpoints;
        FixedPositionJacobian first_position_jacobian =
            FixedPositionJacobian::Zero();
        FixedPositionJacobian second_position_jacobian =
            FixedPositionJacobian::Zero();
        Eigen::Vector3d first_jacobian_dot_times_velocity =
            Eigen::Vector3d::Zero();
        Eigen::Vector3d second_jacobian_dot_times_velocity =
            Eigen::Vector3d::Zero();
    };
    struct KinematicsResult {
        Eigen::Matrix4d T_ee;
        CartesianJacobian cartesian_jacobian;
        std::optional<CartesianJacobian> cartesian_jacobian_dot;
        std::array<LinkKinematics, kDof> link_kinematics;
    };
    struct LinkPointKinematics {
        struct Timing {
            double closest_parameter_extraction_time_us = 0.0;
            double feature_classification_time_us = 0.0;
            double cached_endpoint_kinematics_access_time_us = 0.0;
            double analytical_interpolation_time_us = 0.0;
            double derivative_perturbation_checks_time_us = 0.0;
        };
        Eigen::Vector3d position;
        PositionJacobian position_jacobian;
        Eigen::Vector3d jacobian_dot_times_velocity;
        bool uses_generalized_derivative = false;
        Timing timing;
    };
    struct LinkClearanceDerivatives {
        using ClearanceGradient = Eigen::Matrix<double, 1, kDof>;
        double clearance = 0.0;
        ClearanceGradient gradient = ClearanceGradient::Zero();
        double clearance_rate = 0.0;
        double directional_drift = 0.0;
        bool gradient_converged = false;
        bool directional_drift_converged = false;
    };
    struct LinkCollisionSphere {
        // Material point offset in the link body's local frame.  The
        // normalized segment parameter is retained for interpolation against
        // the cached capsule endpoint kinematics.
        Eigen::Vector3d local_offset = Eigen::Vector3d::Zero();
        double offset = 0.0;
        double radius = 0.0;
    };
    using LinkCollisionSphereSet =
        std::array<std::vector<LinkCollisionSphere>, kDof>;
    struct LinkCollisionSphereKinematics {
        LinkCollisionSphere sphere;
        Eigen::Vector3d center = Eigen::Vector3d::Zero();
        FixedPositionJacobian position_jacobian =
            FixedPositionJacobian::Zero();
        Eigen::Vector3d jacobian_dot_times_velocity =
            Eigen::Vector3d::Zero();
    };

    // Gets
    [[nodiscard]]
    robot::JointLimits jointLimits() const;
    JointVector q() const;
    JointVector dq() const;
    JointVector ddq() const;
    JointVector actuatorTorque() const;
    JointVector biasCompensation() const;
    // Mujoco interface (used to validate)
    Eigen::Vector3d eePosition() const; 
    Eigen::Matrix3d eeOrientation() const;
    std::vector<math::collision::ObstacleGeometry> obstacleGeometries() const;
    std::size_t obstacleCount() const;
    std::array<LinkCapsuleEndpoints, kDof> linkCapsuleEndpoints() const;
    std::array<LinkCapsuleEndpoints, kDof> linkCapsuleEndpoints(
        const JointVector& joint_pos
    ) const;
    LinkCollisionSphereSet linkCollisionSpheres(
        const std::array<double, kDof>& capsule_radii
    ) const;
    std::size_t collisionSphereCapacity() const;
    Eigen::MatrixXd massMatrix() const;
    double timeStep() const;

    // Sets
    void setTorque(const JointVector& joint_torque);
    void setPosition(const JointVector& joint_pos);

    // FK
    KinematicsResult evaluateKinematics(const JointVector& joint_pos) const;
    KinematicsResult evaluateKinematics(
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;
    std::vector<LinkCollisionSphereKinematics>
    evaluateLinkCollisionSphereKinematics(
        std::size_t link_index,
        const std::vector<LinkCollisionSphere>& spheres,
        const KinematicsResult& kinematics
    ) const;
    LinkPointKinematics evaluateLinkPointKinematics(
        std::size_t link_index,
        const Eigen::Vector3d& point_position,
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;
    LinkPointKinematics evaluateLinkPointKinematics(
        std::size_t link_index,
        double link_radius,
        const math::collision::ObstacleGeometry& obstacle_geometry,
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;
    LinkClearanceDerivatives evaluateLinkClearanceDerivatives(
        std::size_t link_index,
        double link_radius,
        const math::collision::ObstacleGeometry& obstacle_geometry,
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;
    LinkPointKinematics evaluateLinkPointKinematics(
        std::size_t link_index,
        double closest_parameter,
        const Eigen::Vector3d& closest_point,
        const KinematicsResult& kinematics,
        const JointVector& joint_vel
    ) const;
    LinkPointKinematics evaluateLinkPointKinematics(
        std::size_t link_index,
        double link_radius,
        const math::collision::ObstacleGeometry& obstacle_geometry,
        const math::collision::ClosestPoints& closest_points,
        const KinematicsResult& kinematics,
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;

private:
    using ScrewAxes = std::array<math::se3::ScrewAxis, kDof>;
    using SpatialJacobian =
        Eigen::Matrix<double, 6, Eigen::Dynamic>;

    const mjModel* model_;
    mjData* data_;

    std::array<int, kDof> joint_ids_;
    std::array<int, kDof> actuator_ids_;
    std::array<int, kDof> link_body_ids_;
    int ee_site_id_;
    std::vector<int> obstacle_geom_ids_;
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
        std::optional<SpatialJacobian> spatial_jacobian_dot;
        std::array<Eigen::Vector3d, kDof> body_positions;
    };

    ZeroConfiguration zero_config_;
    ScrewAxes screw_axes_;

    // Private Methods
    ZeroConfiguration buildZeroConfiguration() const;
    ScrewAxes buildScrewAxes() const;
    PoEKinematicsResult computePoEKinematics(const JointVector& joint_pos) const;
    PoEKinematicsResult computePoEKinematics(
        const JointVector& joint_pos,
        const JointVector& joint_vel
    ) const;
    std::array<LinkKinematics, kDof> buildLinkKinematics(
        const PoEKinematicsResult& poe_result,
        const JointVector& joint_vel
    ) const;
    LinkCapsuleEndpoints computeLinkCapsuleEndpoints(
        std::size_t link_index,
        const JointVector& joint_pos
    ) const;

};

}// fr3 namespace
