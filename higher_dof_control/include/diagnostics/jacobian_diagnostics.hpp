#pragma once
#include <Eigen/Dense>

namespace diagnostics{

struct JacobianDiagnostics
{
    double min_singular_value;
    double max_singular_value;
    double condition_number;
    double manipulability;
};

JacobianDiagnostics analyzeJacobian(
    const Eigen::Ref<const Eigen::MatrixXd>& jacobian,
    const double moore_penrose_relative_tolerance
);


} // namespace diagnostics
