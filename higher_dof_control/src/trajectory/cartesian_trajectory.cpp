#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <numbers>

#include "trajectory/cartesian_trajectory.hpp"

namespace trajectory{

namespace {

struct PingPongPhaseSample {
    double position = 0.0;
    double velocity = 0.0;
    double acceleration = 0.0;
};

PingPongPhaseSample samplePingPongPhase(
    const double time,
    const double half_period,
    const double acceleration_duration
)
{
    const double period = 2.0 * half_period;
    double cycle_time = std::fmod(time, period);
    if (cycle_time < 0.0) {
        cycle_time += period;
    }

    const bool is_forward = cycle_time < half_period;
    const double tau = is_forward
        ? cycle_time
        : cycle_time - half_period;
    const double deceleration_start =
        half_period - acceleration_duration;
    const double cruise_phase_rate =
        1.0 / (half_period - acceleration_duration);
    const double rising = tau / acceleration_duration;
    const double falling =
        (half_period - tau) / acceleration_duration;
    const double velocity_scale = std::max(
        0.0,
        std::min({rising, 1.0, falling})
    );

    double phase_acceleration = 0.0;
    if (tau < acceleration_duration) {
        phase_acceleration =
            cruise_phase_rate / acceleration_duration;
    } else if (tau > deceleration_start) {
        phase_acceleration =
            -cruise_phase_rate / acceleration_duration;
    }

    const double after_acceleration = std::max(
        0.0,
        tau - acceleration_duration
    );
    const double after_deceleration = std::max(
        0.0,
        tau - deceleration_start
    );
    const double integrated_velocity_scale =
        (tau * tau
         - after_acceleration * after_acceleration
         - after_deceleration * after_deceleration)
        / (2.0 * acceleration_duration);
    const double forward_position =
        cruise_phase_rate * integrated_velocity_scale;
    const double forward_velocity =
        cruise_phase_rate * velocity_scale;

    if (is_forward) {
        return {
            forward_position,
            forward_velocity,
            phase_acceleration
        };
    }
    return {
        1.0 - forward_position,
        -forward_velocity,
        -phase_acceleration
    };
}

}  // namespace

HoldPoseTrajectory::HoldPoseTrajectory(
    const Eigen::Vector3d& position,
    const Eigen::Matrix3d& orientation
)
    : position_(position),
      orientation_(orientation)
{
    if (!position_.allFinite() || !orientation_.allFinite()) {
        throw std::invalid_argument(
            "HoldPoseTrajectory: pose must contain finite values."
        );
    }
}

CartesianReference HoldPoseTrajectory::sample(double) const
{
    CartesianReference reference;
    reference.position = position_;
    reference.orientation = orientation_;
    return reference;
}

EllipseTrajectory::EllipseTrajectory(
    double omega, 
    const Eigen::Vector2d& ellipseSemiAxisLength,
    const Eigen::Matrix3d& ellipseOrientation, 
    const Eigen::Vector3d& ellipseCenter)
    : omega_(omega),
      ellipse_semi_axis_length_(ellipseSemiAxisLength),
      ellipse_orientation_(ellipseOrientation),
      ellipse_center_(ellipseCenter)
{    
    if (std::abs(omega_) < 1e-12) {
        throw std::invalid_argument(
            "EllipseTrajectory: omega must be non-zero."
        );
    }
    ellipse_shape_matrix_ << ellipse_semi_axis_length_(0), 0,
                             0, ellipse_semi_axis_length_(1),
                             0, 0;
}

CartesianReference EllipseTrajectory::sample(double t) const{
    CartesianReference ref;
    Eigen::Vector2d phase_vector(
        std::cos(omega_ * t), 
        std::sin(omega_ * t)
    );
    Eigen::Vector2d phase_rate_vector(
        - omega_ * std::sin(omega_ * t), 
        omega_ * std::cos(omega_ * t)
    );
    Eigen::Vector2d phase_acceleration_vector(
        -omega_ * omega_ * std::cos(omega_ * t),
        -omega_ * omega_ * std::sin(omega_ * t)
    );
    Eigen::Vector3d p_local =  ellipse_shape_matrix_ * phase_vector;
    Eigen::Vector3d p_dot_local = ellipse_shape_matrix_ * phase_rate_vector;
    Eigen::Vector3d p_ddot_local = ellipse_shape_matrix_ * phase_acceleration_vector;

    ref.position = ellipse_center_ + ellipse_orientation_ * p_local;
    ref.linear_velocity = ellipse_orientation_ * p_dot_local;
    ref.linear_acceleration = ellipse_orientation_ * p_ddot_local;

    return ref;
}

double EllipseTrajectory::period() const
{
    return 2.0 * std::numbers::pi / omega_;
}

EllipseArcTrajectory::EllipseArcTrajectory(
    const double angular_speed,
    const Eigen::Vector2d& ellipse_semi_axis_length,
    const Eigen::Matrix3d& ellipse_orientation,
    const Eigen::Vector3d& ellipse_center,
    const double start_angle,
    const double end_angle
)
    : angular_speed_(angular_speed),
      ellipse_semi_axis_length_(ellipse_semi_axis_length),
      ellipse_orientation_(ellipse_orientation),
      ellipse_center_(ellipse_center),
      start_angle_(start_angle),
      angular_span_(end_angle - start_angle)
{
    if (
        !std::isfinite(angular_speed_) ||
        angular_speed_ <= 0.0 ||
        !ellipse_semi_axis_length_.allFinite() ||
        (ellipse_semi_axis_length_.array() <= 0.0).any() ||
        !ellipse_orientation_.allFinite() ||
        !ellipse_center_.allFinite() ||
        !std::isfinite(start_angle_) ||
        !std::isfinite(end_angle) ||
        !std::isfinite(angular_span_) ||
        std::abs(angular_span_) < 1e-12
    ) {
        throw std::invalid_argument(
            "EllipseArcTrajectory: geometry, angles, and positive angular speed must be finite and non-degenerate."
        );
    }

    const double cruise_traversal_duration =
        std::abs(angular_span_) / angular_speed_;
    if (!std::isfinite(cruise_traversal_duration)) {
        throw std::invalid_argument(
            "EllipseArcTrajectory: angular span and speed produce a non-finite traversal duration."
        );
    }
    acceleration_duration_ = std::min(
        1.0,
        0.5 * cruise_traversal_duration
    );
    half_period_ =
        cruise_traversal_duration + acceleration_duration_;
    const double cruise_phase_rate =
        1.0 / cruise_traversal_duration;
    const double phase_acceleration =
        cruise_phase_rate / acceleration_duration_;
    if (
        !std::isfinite(acceleration_duration_) ||
        acceleration_duration_ <= 0.0 ||
        !std::isfinite(half_period_) ||
        half_period_ <= acceleration_duration_ ||
        half_period_ > 0.5 * std::numeric_limits<double>::max() ||
        !std::isfinite(cruise_phase_rate) ||
        !std::isfinite(phase_acceleration) ||
        !std::isfinite(angular_span_ * phase_acceleration)
    ) {
        throw std::invalid_argument(
            "EllipseArcTrajectory: timing parameters must remain finite."
        );
    }
}

double EllipseArcTrajectory::period() const
{
    return 2.0 * half_period_;
}

CartesianReference EllipseArcTrajectory::sample(const double t) const
{
    const PingPongPhaseSample phase = samplePingPongPhase(
        t,
        half_period_,
        acceleration_duration_
    );
    const double angle = start_angle_ + angular_span_ * phase.position;
    const double angle_rate = angular_span_ * phase.velocity;
    const double angle_acceleration =
        angular_span_ * phase.acceleration;

    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const Eigen::Vector3d local_position(
        ellipse_semi_axis_length_(0) * cosine,
        ellipse_semi_axis_length_(1) * sine,
        0.0
    );
    const Eigen::Vector3d local_angle_derivative(
        -ellipse_semi_axis_length_(0) * sine,
        ellipse_semi_axis_length_(1) * cosine,
        0.0
    );
    const Eigen::Vector3d local_angle_second_derivative(
        -ellipse_semi_axis_length_(0) * cosine,
        -ellipse_semi_axis_length_(1) * sine,
        0.0
    );

    CartesianReference reference;
    reference.position = ellipse_center_
        + ellipse_orientation_ * local_position;
    reference.linear_velocity = ellipse_orientation_
        * (local_angle_derivative * angle_rate);
    reference.linear_acceleration = ellipse_orientation_
        * (
            local_angle_second_derivative * angle_rate * angle_rate
            + local_angle_derivative * angle_acceleration
        );
    return reference;
}

LinearOscillationTrajectory::LinearOscillationTrajectory(
    double cycle_period,
    const Eigen::Vector3d& start_position,
    const Eigen::Vector3d& end_position)
    : cycle_period_(cycle_period),
      start_position_(start_position),
      end_position_(end_position),
      displacement_(end_position - start_position)
{
    if (std::abs(cycle_period_) < 1e-12) {
        throw std::invalid_argument(
            "LinearOscillationTrajectory: omega must be non-zero."
        );
    }
    // angular_frequency_ = 2.0 * std::acos(-1.0) / cycle_period_;
}

double LinearOscillationTrajectory::period() const
{
    return cycle_period_;
}

CartesianReference LinearOscillationTrajectory::sample(double t) const{
    const double half_period = cycle_period_ * 0.5;
    const double t_a = 1.0;
    const PingPongPhaseSample phase = samplePingPongPhase(
        t,
        half_period,
        t_a
    );

    CartesianReference reference;
    reference.position = start_position_ + phase.position * displacement_;
    reference.linear_velocity = phase.velocity * displacement_;
    reference.linear_acceleration = phase.acceleration * displacement_;
    return reference;
}


} // namespace trajectory
