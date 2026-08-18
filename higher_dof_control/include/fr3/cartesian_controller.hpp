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

}// fr3 namespace