#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <Eigen/Geometry>

#include "trajectory/cartesian_trajectory.hpp"

namespace {

constexpr double kTolerance = 1e-11;

void expectNear(
    const Eigen::Vector3d& actual,
    const Eigen::Vector3d& expected,
    const char* message,
    const double tolerance = kTolerance
)
{
    if ((actual - expected).norm() > tolerance) {
        throw std::runtime_error(message);
    }
}

template<typename Function>
void expectInvalidArgument(Function&& function, const char* message)
{
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

trajectory::CartesianReference legacyLineSample(
    const double cycle_period,
    const Eigen::Vector3d& start,
    const Eigen::Vector3d& end,
    const double time
)
{
    const double half_period = 0.5 * cycle_period;
    constexpr double acceleration_duration = 1.0;
    double cycle_time = std::fmod(time, cycle_period);
    if (cycle_time < 0.0) {
        cycle_time += cycle_period;
    }
    const bool is_forward = cycle_time < half_period;
    const double tau = is_forward
        ? cycle_time
        : cycle_time - half_period;
    const Eigen::Vector3d displacement = end - start;
    const Eigen::Vector3d maximum_velocity =
        displacement / (half_period - acceleration_duration);
    const double velocity_scale = std::max(
        0.0,
        std::min({
            tau / acceleration_duration,
            1.0,
            (half_period - tau) / acceleration_duration
        })
    );
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
    if (tau < acceleration_duration) {
        acceleration = maximum_velocity / acceleration_duration;
    } else if (tau > half_period - acceleration_duration) {
        acceleration = -maximum_velocity / acceleration_duration;
    }
    const double after_acceleration = std::max(
        0.0,
        tau - acceleration_duration
    );
    const double after_deceleration = std::max(
        0.0,
        tau - (half_period - acceleration_duration)
    );
    const double integrated_velocity_scale =
        (tau * tau
         - after_acceleration * after_acceleration
         - after_deceleration * after_deceleration)
        / (2.0 * acceleration_duration);
    const Eigen::Vector3d traveled =
        maximum_velocity * integrated_velocity_scale;

    trajectory::CartesianReference reference;
    if (is_forward) {
        reference.position = start + traveled;
        reference.linear_velocity = maximum_velocity * velocity_scale;
        reference.linear_acceleration = acceleration;
    } else {
        reference.position = end - traveled;
        reference.linear_velocity = -maximum_velocity * velocity_scale;
        reference.linear_acceleration = -acceleration;
    }
    return reference;
}

void verifyOriginalTrajectories()
{
    const Eigen::Vector2d axes(0.4, 0.2);
    const Eigen::Matrix3d orientation = Eigen::AngleAxisd(
        0.37,
        Eigen::Vector3d::UnitZ()
    ).toRotationMatrix();
    const Eigen::Vector3d center(0.1, -0.2, 0.7);
    constexpr double omega = 0.8;
    trajectory::EllipseTrajectory ellipse(
        omega,
        axes,
        orientation,
        center
    );
    constexpr double sample_time = 0.63;
    const double angle = omega * sample_time;
    const Eigen::Vector3d local_position(
        axes(0) * std::cos(angle),
        axes(1) * std::sin(angle),
        0.0
    );
    const Eigen::Vector3d local_velocity(
        -axes(0) * omega * std::sin(angle),
        axes(1) * omega * std::cos(angle),
        0.0
    );
    const Eigen::Vector3d local_acceleration(
        -axes(0) * omega * omega * std::cos(angle),
        -axes(1) * omega * omega * std::sin(angle),
        0.0
    );
    const auto ellipse_sample = ellipse.sample(sample_time);
    expectNear(
        ellipse_sample.position,
        center + orientation * local_position,
        "Full ellipse position behavior changed."
    );
    expectNear(
        ellipse_sample.linear_velocity,
        orientation * local_velocity,
        "Full ellipse velocity behavior changed."
    );
    expectNear(
        ellipse_sample.linear_acceleration,
        orientation * local_acceleration,
        "Full ellipse acceleration behavior changed."
    );

    constexpr double cycle_period = 5.0;
    const Eigen::Vector3d line_start(0.2, -0.1, 0.4);
    const Eigen::Vector3d line_end(-0.3, 0.5, 0.1);
    trajectory::LinearOscillationTrajectory line(
        cycle_period,
        line_start,
        line_end
    );
    for (int index = -20; index <= 120; ++index) {
        const double time = 0.05 * static_cast<double>(index);
        const auto actual = line.sample(time);
        const auto expected = legacyLineSample(
            cycle_period,
            line_start,
            line_end,
            time
        );
        expectNear(
            actual.position,
            expected.position,
            "Linear position behavior changed."
        );
        expectNear(
            actual.linear_velocity,
            expected.linear_velocity,
            "Linear velocity behavior changed."
        );
        expectNear(
            actual.linear_acceleration,
            expected.linear_acceleration,
            "Linear acceleration behavior changed."
        );
    }
}

void verifyArc(
    const double start_angle,
    const double end_angle
)
{
    const Eigen::Vector2d axes(0.4, 0.2);
    const Eigen::Matrix3d orientation = Eigen::AngleAxisd(
        -0.42,
        Eigen::Vector3d::UnitZ()
    ).toRotationMatrix();
    const Eigen::Vector3d home_position(0.3, -0.25, 0.6);
    const Eigen::Vector3d local_start(
        axes(0) * std::cos(start_angle),
        axes(1) * std::sin(start_angle),
        0.0
    );
    const Eigen::Vector3d center =
        home_position - orientation * local_start;
    constexpr double angular_speed = 0.5;
    trajectory::EllipseArcTrajectory arc(
        angular_speed,
        axes,
        orientation,
        center,
        start_angle,
        end_angle
    );
    const double cruise_traversal_duration =
        std::abs(end_angle - start_angle) / angular_speed;
    const double expected_acceleration_duration = std::min(
        1.0,
        0.5 * cruise_traversal_duration
    );
    if (std::abs(
            arc.period()
            - 2.0 * (
                cruise_traversal_duration
                + expected_acceleration_duration
            )
        ) > kTolerance) {
        throw std::runtime_error(
            "Arc period does not preserve angular-speed semantics."
        );
    }

    const auto start = arc.sample(0.0);
    expectNear(
        start.position,
        home_position,
        "Arc did not start at the anchored home position."
    );
    expectNear(
        start.linear_velocity,
        Eigen::Vector3d::Zero(),
        "Arc start velocity is nonzero."
    );

    const auto cruise = arc.sample(
        expected_acceleration_duration + 0.1 * cruise_traversal_duration
    );
    const double signed_angular_speed = std::copysign(
        angular_speed,
        end_angle - start_angle
    );
    const double cruise_angle = start_angle
        + signed_angular_speed
            * (0.1 * cruise_traversal_duration
               + 0.5 * expected_acceleration_duration);
    const Eigen::Vector3d cruise_angle_derivative(
        -axes(0) * std::sin(cruise_angle),
        axes(1) * std::cos(cruise_angle),
        0.0
    );
    expectNear(
        cruise.linear_velocity,
        orientation * (
            cruise_angle_derivative
            * signed_angular_speed
        ),
        "Arc cruise angular speed is incorrect."
    );

    constexpr double derivative_step = 1e-6;
    const double half_period = 0.5 * arc.period();
    const double derivative_times[] = {
        0.4 * expected_acceleration_duration,
        expected_acceleration_duration
            + 0.2 * cruise_traversal_duration,
        half_period - 0.4 * expected_acceleration_duration,
        half_period + 0.4 * expected_acceleration_duration
    };
    for (const double time : derivative_times) {
        const Eigen::Vector3d numerical_acceleration = (
            arc.sample(time + derivative_step).linear_velocity
            - arc.sample(time - derivative_step).linear_velocity
        ) / (2.0 * derivative_step);
        expectNear(
            arc.sample(time).linear_acceleration,
            numerical_acceleration,
            "Arc analytical acceleration does not match velocity derivative.",
            2e-6
        );
    }

    const double reversal_time = half_period;
    const Eigen::Vector3d local_end(
        axes(0) * std::cos(end_angle),
        axes(1) * std::sin(end_angle),
        0.0
    );
    const auto end = arc.sample(reversal_time);
    expectNear(
        end.position,
        center + orientation * local_end,
        "Arc did not reach the configured end angle."
    );
    expectNear(
        end.linear_velocity,
        Eigen::Vector3d::Zero(),
        "Arc endpoint reversal velocity is nonzero."
    );

    constexpr double epsilon = 1e-6;
    const auto before = arc.sample(reversal_time - epsilon);
    const auto after = arc.sample(reversal_time + epsilon);
    if (before.linear_velocity.norm() > 1e-5
        || after.linear_velocity.norm() > 1e-5
        || (before.linear_velocity + after.linear_velocity).norm() > 1e-8) {
        throw std::runtime_error(
            "Arc endpoint reversal is not velocity-continuous."
        );
    }

    const auto returned = arc.sample(arc.period());
    expectNear(
        returned.position,
        home_position,
        "Arc did not return to the configured start angle."
    );
    expectNear(
        returned.linear_velocity,
        Eigen::Vector3d::Zero(),
        "Arc return velocity is nonzero."
    );
}

void verifyArcValidation()
{
    const Eigen::Vector2d axes(0.4, 0.2);
    const Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d center = Eigen::Vector3d::Zero();
    const auto construct = [&](
        const double speed,
        const Eigen::Vector2d& selected_axes,
        const double start_angle,
        const double end_angle
    ) {
        return trajectory::EllipseArcTrajectory(
            speed,
            selected_axes,
            orientation,
            center,
            start_angle,
            end_angle
        );
    };

    expectInvalidArgument(
        [&] { construct(0.0, axes, 0.0, 1.0); },
        "Arc accepted zero angular speed."
    );
    expectInvalidArgument(
        [&] { construct(-1.0, axes, 0.0, 1.0); },
        "Arc accepted negative angular speed."
    );
    expectInvalidArgument(
        [&] { construct(1.0, Eigen::Vector2d(-0.4, 0.2), 0.0, 1.0); },
        "Arc accepted a negative ellipse axis."
    );
    expectInvalidArgument(
        [&] { construct(1.0, axes, 0.5, 0.5); },
        "Arc accepted a zero angular span."
    );
    expectInvalidArgument(
        [&] {
            construct(
                1.0,
                axes,
                -std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max()
            );
        },
        "Arc accepted an overflowing angular span."
    );
    expectInvalidArgument(
        [&] {
            construct(
                std::numeric_limits<double>::denorm_min(),
                axes,
                0.0,
                1.0
            );
        },
        "Arc accepted an overflowing traversal duration."
    );
    expectInvalidArgument(
        [&] {
            construct(
                1.0,
                axes,
                0.0,
                std::numeric_limits<double>::max()
            );
        },
        "Arc accepted an overflowing full period."
    );
    expectInvalidArgument(
        [&] {
            construct(
                std::numeric_limits<double>::max(),
                axes,
                0.0,
                1.0
            );
        },
        "Arc accepted numerically unusable phase timing."
    );
}

}  // namespace

int main()
{
    try {
        verifyOriginalTrajectories();
        verifyArc(0.0, std::numbers::pi);
        verifyArc(-0.5 * std::numbers::pi, 0.5 * std::numbers::pi);
        verifyArc(0.5 * std::numbers::pi, -0.5 * std::numbers::pi);
        verifyArc(0.0, 0.1);
        verifyArcValidation();
    } catch (const std::exception& exception) {
        std::cerr << "Cartesian trajectory test failed: "
                  << exception.what() << '\n';
        return EXIT_FAILURE;
    }

    std::cout << "Cartesian trajectory tests passed.\n";
    return EXIT_SUCCESS;
}
