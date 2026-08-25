#include "robot/robot_state.hpp"

namespace robot {

CartesianState makeCartesianState(
    const Eigen::Matrix4d& transformation,
    const Eigen::Ref<
        const Eigen::Matrix<double, 6, Eigen::Dynamic>
        >& cartesian_jacobian,
    const Eigen::Ref<const Eigen::VectorXd>& joint_velocity
)
{
    CartesianState state;
    state.position = transformation.block<3, 1>(0, 3);
    state.linear_velocity = cartesian_jacobian.bottomRows<3>() * joint_velocity;
    state.orientation = transformation.block<3, 3>(0, 0);
    state.angular_velocity = cartesian_jacobian.topRows<3>() * joint_velocity;
    return state;
}

}  // namespace robot
