#pragma once
#include <cassert>
#include <cmath>

#include <Eigen/Dense>

namespace math::so3{

// skew-symmetric matrix
inline Eigen::Matrix3d hat(const Eigen::Vector3d& vector){
    Eigen::Matrix3d hat_matrix;
    hat_matrix << 0, - vector(2), vector(1),
                vector(2), 0, - vector(0),
                - vector(1), vector(0), 0;
    return hat_matrix;
}

inline Eigen::Vector3d vee(const Eigen::Matrix3d& skew_matrix){
    assert((skew_matrix + skew_matrix.transpose()).isZero(1e-6));

    Eigen::Vector3d axis_vector;

    axis_vector(0) = skew_matrix(2, 1);
    axis_vector(1) = skew_matrix(0, 2);
    axis_vector(2) = skew_matrix(1, 0);

    return axis_vector;
}

// Using Rodrigous to calculate exp
inline Eigen::Matrix3d exp(const Eigen::Vector3d& omega, const double theta){
    assert(std::abs(omega.norm() - 1.0) < 1e-6);
    const Eigen::Matrix3d omega_hat = hat(omega);

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R += omega_hat * std::sin(theta) + (1 - std::cos(theta)) * omega_hat * omega_hat;

    return R;
}

} // namespace math::so3
