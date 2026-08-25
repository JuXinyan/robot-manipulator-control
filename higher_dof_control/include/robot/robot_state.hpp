#pragma once

#include <Eigen/Dense>

namespace robot {

struct JointState {
    Eigen::VectorXd position;
    Eigen::VectorXd velocity;
};

struct CartesianState {
    Eigen::Vector3d position;
    Eigen::Vector3d linear_velocity;
    Eigen::Matrix3d orientation;
    Eigen::Vector3d angular_velocity;
};

// Cartesian Jacobian rows are ordered as [angular; linear].
CartesianState makeCartesianState(
    const Eigen::Matrix4d& transformation,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian,
    const Eigen::Ref<const Eigen::VectorXd>& joint_velocity
);

}  // namespace robot
