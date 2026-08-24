#include <Eigen/Dense>

#include "objectives/joint_objectives.hpp"

namespace objectives
{

double jointCenteringCost(
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& lower_limits,
    const Eigen::Ref<const Eigen::VectorXd>& upper_limits
){
    const Eigen::VectorXd half_range = 0.5 * (upper_limits - lower_limits);
    const Eigen::VectorXd midpoint = 0.5 * (upper_limits + lower_limits);
    const Eigen::VectorXd normalized_offset =
        (joint_position - midpoint).cwiseQuotient(half_range);

    return normalized_offset.squaredNorm();
}

Eigen::VectorXd jointCenteringCostGradient(
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& lower_limits,
    const Eigen::Ref<const Eigen::VectorXd>& upper_limits
){
    const Eigen::VectorXd half_range = 0.5 * (upper_limits - lower_limits);
    const Eigen::VectorXd midpoint = 0.5 * (upper_limits + lower_limits);
    const Eigen::VectorXd normalized_offset =
        (joint_position - midpoint).cwiseQuotient(half_range);

    const Eigen::VectorXd gradient =
        2 * normalized_offset.cwiseQuotient(half_range);

    return gradient;
}


} // namespace objectives
