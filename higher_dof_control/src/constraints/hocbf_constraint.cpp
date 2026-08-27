#include "constraints/hocbf_constraint.hpp"

#include <cmath>
#include <stdexcept>

namespace constraints {

controllers::JointAccelerationLinearConstraint buildHocbfConstraint(
    const HocbfInput& input,
    const HocbfParameters& parameters
) {
    if (input.h_gradient.cols() <= 0) {
        throw std::invalid_argument(
            "HOCBF h gradient must contain at least one joint coefficient."
        );
    }
    if (
        !input.h_gradient.allFinite() ||
        !std::isfinite(input.h) ||
        !std::isfinite(input.h_dot) ||
        !std::isfinite(input.second_order_drift)
    ) {
        throw std::invalid_argument(
            "HOCBF inputs must contain only finite values."
        );
    }
    if (
        !std::isfinite(parameters.safety_distance) ||
        parameters.safety_distance < 0.0 ||
        !std::isfinite(parameters.k1) ||
        parameters.k1 <= 0.0 ||
        !std::isfinite(parameters.k2) ||
        parameters.k2 <= 0.0
    ) {
        throw std::invalid_argument(
            "HOCBF parameters must be finite with non-negative safety distance and positive gains."
        );
    }

    controllers::JointAccelerationLinearConstraint constraint;
    constraint.coefficients = -input.h_gradient;
    constraint.upper_bound =
        input.second_order_drift
        + (parameters.k1 + parameters.k2) * input.h_dot
        + parameters.k1 * parameters.k2 * input.h;

    if (
        !constraint.coefficients.allFinite() ||
        !std::isfinite(constraint.upper_bound)
    ) {
        throw std::runtime_error(
            "HOCBF constraint computation produced a non-finite value."
        );
    }

    return constraint;
}

}  // namespace constraints
