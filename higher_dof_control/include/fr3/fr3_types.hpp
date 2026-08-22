#pragma once
#include <Eigen/Dense>

namespace fr3{
    inline constexpr int kDof = 7;
    using JointVector = Eigen::Matrix<double, kDof, 1>;
    using CartesianJacobian = Eigen::Matrix<double, 6, kDof>;
    using PositionJacobian = Eigen::Matrix<double, 3, kDof>;
    using AngularJacobian = Eigen::Matrix<double, 3, kDof>;
    struct JointLimits{
        JointVector lower;
        JointVector upper;
    };
    struct CartesianState{
        Eigen::Vector3d current_cartesian_position;
        Eigen::Vector3d current_cartesian_velocity;
        Eigen::Matrix3d current_pose;
        Eigen::Vector3d current_angular_velocity;
    };
    struct CartesianReference{
        Eigen::Vector3d reference_cartesian_position;
        Eigen::Vector3d reference_cartesian_velocity;
        Eigen::Matrix3d reference_pose;
        Eigen::Vector3d reference_angular_velocity;
    };
}