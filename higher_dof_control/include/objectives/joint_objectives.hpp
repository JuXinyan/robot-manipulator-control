#pragma once

#include <Eigen/Dense>

namespace objectives
{

double jointCenteringCost(
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& lower_limits,
    const Eigen::Ref<const Eigen::VectorXd>& upper_limits
);

Eigen::VectorXd jointCenteringCostGradient(
    const Eigen::Ref<const Eigen::VectorXd>& joint_position,
    const Eigen::Ref<const Eigen::VectorXd>& lower_limits,
    const Eigen::Ref<const Eigen::VectorXd>& upper_limits
);

} // namespace objectives
