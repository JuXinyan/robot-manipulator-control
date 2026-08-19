#pragma once
#include <Eigen/Dense>
#include "fr3/fr3_types.hpp"

namespace fr3{

class CartesianPositionController{
public:
    CartesianPositionController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping);
    JointVector computeTaskTorque(
        const Eigen::Vector3d& desired_position,
        const Eigen::Vector3d& desired_velocity,
        const Eigen::Vector3d& current_position,
        const Eigen::Vector3d& current_velocity,
        const PositionJacobian& position_jacobian
    ) const;

private:
    Eigen::Matrix3d stiffness_;
    Eigen::Matrix3d damping_;

};

class CartesianOrientationController{
public:
    CartesianOrientationController(
        const Eigen::Matrix3d& orientation_stiffness,
        const Eigen::Matrix3d& orientation_damping);

    JointVector computeTaskTorque(
        const Eigen::Matrix3d& desired_orientation,
        const Eigen::Vector3d& desired_angular_velocity,
        const Eigen::Matrix3d& current_orientation,
        const Eigen::Vector3d& current_angular_velocity,
        const AngularJacobian& angular_jacobian
    ) const;

private:
    Eigen::Matrix3d orientation_stiffness_;
    Eigen::Matrix3d orientation_damping_;
};

class CartesianController{
public:
    CartesianController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping,
        const Eigen::Matrix3d& orientation_stiffness,
        const Eigen::Matrix3d& orientation_damping);

    JointVector computeTaskTorque(
        const Eigen::Vector3d& desired_position,
        const Eigen::Vector3d& desired_velocity,
        const Eigen::Vector3d& current_position,
        const Eigen::Vector3d& current_velocity,

        const Eigen::Matrix3d& desired_orientation,
        const Eigen::Vector3d& desired_angular_velocity,
        const Eigen::Matrix3d& current_orientation,
        const Eigen::Vector3d& current_angular_velocity,

        const PositionJacobian& position_jacobian,
        const AngularJacobian& angular_jacobian
    ) const;

private:
    Eigen::Matrix3d stiffness_;
    Eigen::Matrix3d damping_;

    Eigen::Matrix3d orientation_stiffness_;
    Eigen::Matrix3d orientation_damping_;
};

}// fr3 namespace