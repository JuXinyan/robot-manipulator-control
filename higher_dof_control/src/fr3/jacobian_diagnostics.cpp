#include <limits>
#include <cassert>

#include <Eigen/Dense>

#include "math/linear_algebra.hpp"
#include "fr3/fr3_types.hpp"
#include "fr3/jacobian_diagnostics.hpp"

namespace diagnostics{

JacobianDiagnostics analyzeJacobian(
    Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, fr3::kDof>> J,
    const double moore_penrose_relative_tolerance
){
    assert(moore_penrose_relative_tolerance >= 0.0);

    JacobianDiagnostics diagnostics;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(J);

    const auto& singular_values = svd.singularValues();

    const double sigma_min = singular_values.minCoeff();
    const double sigma_max = singular_values.maxCoeff();

    diagnostics.min_singular_value = sigma_min;
    diagnostics.max_singular_value = sigma_max;
    
    double condition_number;
    const double threshold = moore_penrose_relative_tolerance * sigma_max;
    if (sigma_min <= threshold) {
        condition_number = std::numeric_limits<double>::infinity();
    } else {
        condition_number = sigma_max / sigma_min;
    }
    diagnostics.condition_number = condition_number;
    diagnostics.manipulability = singular_values.prod();

    return diagnostics;
}


} // namespace diagnostics