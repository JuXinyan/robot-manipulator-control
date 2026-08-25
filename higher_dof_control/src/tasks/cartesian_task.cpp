#include "tasks/cartesian_task.hpp"

#include "math/so3.hpp"

namespace tasks {

CartesianError computeCartesianError(
    const trajectory::CartesianReference& reference,
    const robot::CartesianState& state
)
{
    CartesianError error;
    error.position = reference.position - state.position;
    error.linear_velocity =
        reference.linear_velocity - state.linear_velocity;
    error.orientation = math::so3::vee(
        0.5 * (reference.orientation * state.orientation.transpose()
            - state.orientation * reference.orientation.transpose())
    );
    error.angular_velocity =
        reference.angular_velocity - state.angular_velocity;
    return error;
}

}  // namespace tasks
