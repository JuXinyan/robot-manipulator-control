#pragma once
#include <Eigen/Dense>

namespace fr3{
    using JointVector = Eigen::VectorXd;
    using CartesianJacobian =
        Eigen::Matrix<double, 6, Eigen::Dynamic>;
    using PositionJacobian =
        Eigen::Matrix<double, 3, Eigen::Dynamic>;
    using AngularJacobian =
        Eigen::Matrix<double, 3, Eigen::Dynamic>;
}
