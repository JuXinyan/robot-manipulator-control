#pragma once
#include <Eigen/Dense>

#include "fr3/fr3_types.hpp"

namespace diagnostics{

struct JacobianDiagnostics
{
    double min_singular_value;
    double max_singular_value;
    double condition_number;
    double manipulability;
};

JacobianDiagnostics analyzeJacobian(
    Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>> J,
    const double moore_penrose_relative_tolerance
);


} // namespace diagnostics