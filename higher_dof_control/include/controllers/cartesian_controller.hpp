#pragma once
#include <Eigen/Dense>

namespace controllers{

class CartesianPositionController{
public:
    CartesianPositionController(
        const Eigen::Matrix3d& stiffness,
        const Eigen::Matrix3d& damping);
    Eigen::VectorXd computeTaskTorque(
        const Eigen::Vector3d& desired_position,
        const Eigen::Vector3d& desired_velocity,
        const Eigen::Vector3d& current_position,
        const Eigen::Vector3d& current_velocity,
        const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& position_jacobian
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

    Eigen::VectorXd computeTaskTorque(
        const Eigen::Matrix3d& desired_orientation,
        const Eigen::Vector3d& desired_angular_velocity,
        const Eigen::Matrix3d& current_orientation,
        const Eigen::Vector3d& current_angular_velocity,
        const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& angular_jacobian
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
        const Eigen::Matrix3d& orientation_damping,
        double position_task_weight = 1.0,
        double orientation_task_weight = 1.0);

    Eigen::VectorXd computeTaskTorque(
        const Eigen::Vector3d& desired_position,
        const Eigen::Vector3d& desired_velocity,
        const Eigen::Vector3d& current_position,
        const Eigen::Vector3d& current_velocity,

        const Eigen::Matrix3d& desired_orientation,
        const Eigen::Vector3d& desired_angular_velocity,
        const Eigen::Matrix3d& current_orientation,
        const Eigen::Vector3d& current_angular_velocity,

        const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& position_jacobian,
        const Eigen::Ref<
                const Eigen::Matrix<double, 3, Eigen::Dynamic>
                >& angular_jacobian
    ) const;

private:
    Eigen::Matrix3d stiffness_;
    Eigen::Matrix3d damping_;

    Eigen::Matrix3d orientation_stiffness_;
    Eigen::Matrix3d orientation_damping_;
    double position_task_weight_;
    double orientation_task_weight_;
};

}// namespace controllers
