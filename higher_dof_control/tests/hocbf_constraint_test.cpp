#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

#include "constraints/hocbf_constraint.hpp"

namespace {

void expectNear(
    const double actual,
    const double expected,
    const char* description
)
{
    if (std::abs(actual - expected) > 1e-12) {
        throw std::runtime_error(description);
    }
}

template<typename Callable>
void expectInvalid(Callable&& callable, const char* description)
{
    try {
        callable();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(description);
}

}  // namespace

int main()
{
    constraints::HocbfInput input;
    input.h_gradient.resize(1, 3);
    input.h_gradient << 1.0, -2.0, 0.5;
    input.h = 0.4;
    input.h_dot = -0.3;
    input.second_order_drift = 1.2;

    constraints::HocbfParameters parameters;
    parameters.safety_distance = 0.9;
    parameters.k1 = 2.0;
    parameters.k2 = 3.0;

    const auto constraint = constraints::buildHocbfConstraint(
        input,
        parameters
    );
    const Eigen::RowVectorXd expected_coefficients = -input.h_gradient;
    if (constraint.coefficients.size() != 3
        || !constraint.coefficients.isApprox(
            expected_coefficients,
            1e-12
        )) {
        throw std::runtime_error("HOCBF coefficient sign or dimension failed.");
    }
    const double expected_upper_bound =
        input.second_order_drift
        + (parameters.k1 + parameters.k2) * input.h_dot
        + parameters.k1 * parameters.k2 * input.h;
    expectNear(
        constraint.upper_bound,
        expected_upper_bound,
        "HOCBF upper-bound formula failed."
    );

    Eigen::Vector3d joint_acceleration;
    joint_acceleration << 0.7, -0.2, 1.4;
    const double phi2 = constraint.upper_bound
        - (constraint.coefficients * joint_acceleration)(0, 0);
    const double expected_phi2 = expected_upper_bound
        + (input.h_gradient * joint_acceleration)(0, 0);
    expectNear(phi2, expected_phi2, "HOCBF phi2 identity failed.");

    constraints::HocbfInput empty_gradient = input;
    empty_gradient.h_gradient.resize(1, 0);
    expectInvalid(
        [&] { constraints::buildHocbfConstraint(empty_gradient, parameters); },
        "Empty HOCBF gradient was accepted."
    );

    constraints::HocbfInput nonfinite_gradient = input;
    nonfinite_gradient.h_gradient(0, 1) =
        std::numeric_limits<double>::quiet_NaN();
    expectInvalid(
        [&] {
            constraints::buildHocbfConstraint(nonfinite_gradient, parameters);
        },
        "Non-finite HOCBF gradient was accepted."
    );

    for (double constraints::HocbfInput::* member : {
             &constraints::HocbfInput::h,
             &constraints::HocbfInput::h_dot,
             &constraints::HocbfInput::second_order_drift
         }) {
        constraints::HocbfInput nonfinite_scalar = input;
        nonfinite_scalar.*member = std::numeric_limits<double>::infinity();
        expectInvalid(
            [&] {
                constraints::buildHocbfConstraint(
                    nonfinite_scalar,
                    parameters
                );
            },
            "Non-finite HOCBF scalar was accepted."
        );
    }

    constraints::HocbfParameters invalid_parameters = parameters;
    invalid_parameters.safety_distance = -1.0;
    expectInvalid(
        [&] { constraints::buildHocbfConstraint(input, invalid_parameters); },
        "Negative HOCBF safety distance was accepted."
    );
    invalid_parameters = parameters;
    invalid_parameters.k1 = 0.0;
    expectInvalid(
        [&] { constraints::buildHocbfConstraint(input, invalid_parameters); },
        "Non-positive HOCBF k1 was accepted."
    );
    invalid_parameters = parameters;
    invalid_parameters.k2 = std::numeric_limits<double>::quiet_NaN();
    expectInvalid(
        [&] { constraints::buildHocbfConstraint(input, invalid_parameters); },
        "Non-finite HOCBF k2 was accepted."
    );

    std::cout << "hocbf_constraint_test passed\n";
    return 0;
}
