#pragma once
#include <Eigen/Dense>

namespace fr3{
    inline constexpr int kDof = 7;
    using JointVector = Eigen::Matrix<double, kDof, 1>;
    using CartesianJacobian = Eigen::Matrix<double, 6, kDof>;
    using PositionJacobian = Eigen::Matrix<double, 3, kDof>;
    using AngularJacobian = Eigen::Matrix<double, 3, kDof>;
}