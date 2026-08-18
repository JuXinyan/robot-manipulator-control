#pragma once
#include <cassert>

#include <Eigen/Dense>

namespace so3{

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

} // namespace