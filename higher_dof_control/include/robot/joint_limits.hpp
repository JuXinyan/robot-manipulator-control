#pragma once

#include <Eigen/Core>

namespace robot {

struct JointBounds {
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
};

struct JointLimits {
    JointBounds position;
    JointBounds velocity;
    JointBounds acceleration;
    JointBounds torque;
};

}  // namespace robot
