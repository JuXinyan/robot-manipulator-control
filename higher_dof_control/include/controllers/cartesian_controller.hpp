#pragma once
#include <Eigen/Dense>

#include "robot/robot_state.hpp"
#include "tasks/cartesian_task.hpp"

namespace controllers{

struct CartesianImpedanceParameters {
    Eigen::Vector3d position_kp = Eigen::Vector3d::Constant(2700.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d::Constant(300.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d::Constant(2200.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d::Constant(60.0);
    double position_task_weight = 1.0;
    double orientation_task_weight = 1.0;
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
        const trajectory::CartesianReference& reference,
        const robot::CartesianState& state,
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
