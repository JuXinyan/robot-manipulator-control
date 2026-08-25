#pragma once

#include "robot/joint_limits.hpp"
#include "robot/robot_state.hpp"

namespace controllers {

struct JointAccelerationBounds {
    robot::JointBounds position_based;
    robot::JointBounds safe_velocity;
    robot::JointBounds hardware_velocity_based;
    robot::JointBounds braking_based;
    robot::JointBounds velocity_based;
    robot::JointBounds combined;

    bool isFeasible() const;
};

JointAccelerationBounds buildJointAccelerationBounds(
    const robot::JointState& joint_state,
    const robot::JointLimits& joint_limits,
    double control_timestep
);

void throwIfJointAccelerationBoundsInfeasible(
    const JointAccelerationBounds& bounds,
    const robot::JointState& joint_state,
    const robot::JointLimits& joint_limits,
    double control_timestep
);

}  // namespace controllers
