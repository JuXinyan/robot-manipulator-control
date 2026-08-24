#pragma once
#include <Eigen/Dense>

#include "math/so3.hpp"

namespace math::se3{

using ScrewAxis = Eigen::Matrix<double, 6, 1>;

inline Eigen::Matrix4d hat(const ScrewAxis& screwAxis){
    Eigen::Matrix4d se3_hat_matrix = Eigen::Matrix4d::Zero();
    se3_hat_matrix.block<3, 3>(0, 0) = math::so3::hat(screwAxis.head<3>());
    se3_hat_matrix.block<3, 1>(0, 3) = screwAxis.tail<3>();
    return se3_hat_matrix;
}


// Using Rodrigous to calculate exp
inline Eigen::Matrix4d exp(const ScrewAxis& screw_axis, double theta){
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();

    const Eigen::Vector3d omega = screw_axis.head<3>();
    const Eigen::Vector3d v = screw_axis.tail<3>();
    assert(std::abs(omega.norm() - 1.0) < 1e-6);

    const Eigen::Matrix3d omega_hat = math::so3::hat(omega);

    const Eigen::Matrix3d R = math::so3::exp(omega, theta);
    Eigen::Matrix3d G = Eigen::Matrix3d::Identity() * theta
                        + (1 - std::cos(theta)) * omega_hat
                        + (theta - std::sin(theta)) * omega_hat * omega_hat;
     
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = G * v;

    return T;
}

inline Eigen::Matrix4d poseToTransform(
        const Eigen::Vector3d& position,
        const Eigen::Quaterniond& quaternion)
{
    Eigen::Matrix4d transferMatrix = Eigen::Matrix4d::Identity();

    transferMatrix.block<3, 3>(0, 0) = quaternion.normalized().toRotationMatrix();;
    transferMatrix.block<3, 1>(0, 3) = position;

    return transferMatrix;
}

inline Eigen::Matrix<double, 6, 6> AdMatrix(const Eigen::Matrix4d& T){
    Eigen::Matrix<double, 6, 6> Adjoint = Eigen::Matrix<double, 6, 6>::Zero();

    Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    Eigen::Vector3d position = T.block<3, 1>(0, 3);

    Adjoint.block<3, 3>(0, 0) = R;
    Adjoint.block<3, 3>(3, 0) = math::so3::hat(position) * R;
    Adjoint.block<3, 3>(3, 3) = R;
    return Adjoint;
}

inline Eigen::Matrix<double, 6, 6> adMatrix(const Eigen::Matrix<double, 6, 1>& V){
    Eigen::Matrix<double, 6, 6> adjoint = Eigen::Matrix<double, 6, 6>::Zero();

    Eigen::Vector3d w = V.head<3>();
    Eigen::Vector3d v = V.tail<3>();

    adjoint.block<3, 3>(0, 0) = math::so3::hat(w);
    adjoint.block<3, 3>(3, 0) = math::so3::hat(v);
    adjoint.block<3, 3>(3, 3) = math::so3::hat(w);
    return adjoint;
}

} // namespace math::se3
