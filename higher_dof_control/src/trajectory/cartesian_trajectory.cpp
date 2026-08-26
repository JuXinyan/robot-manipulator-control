#include <stdexcept>
#include <cmath>
#include <numbers>

#include "trajectory/cartesian_trajectory.hpp"

namespace trajectory{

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

Eigen::Vector3d LinearOscillationTrajectory::trapezoidalVelocity(const double tau, const double t_a) const{
    const double half_period = cycle_period_ * 0.5;
    Eigen::Vector3d v_max = displacement_ / (half_period - t_a);

    const double rising = tau/t_a;
    const double plateau = 1;
    const double falling = (half_period - tau)/t_a;

    const double velocity_scale = std::max(0.0, std::min({rising, plateau, falling}));

    return v_max * velocity_scale;
}

CartesianReference LinearOscillationTrajectory::sample(double t) const{
    const double half_period = cycle_period_ * 0.5;
    const double t_a = 1.0;

    double phase = std::fmod(t, cycle_period_);
    if (phase < 0.0) {
        phase += cycle_period_;
    }

    const bool is_forward = phase < half_period;
    const double tau = is_forward ? phase : phase - half_period;

    const Eigen::Vector3d velocity = trapezoidalVelocity(tau, t_a);
    const Eigen::Vector3d v_max = displacement_ / (half_period - t_a);
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
    if (tau < t_a) {
        acceleration = v_max / t_a;
    } else if (tau > half_period - t_a) {
        acceleration = -v_max / t_a;
    }

    const double t_decel = half_period - t_a;
    const double after_acceleration = std::max(0.0, tau - t_a);
    const double after_deceleration = std::max(0.0, tau - t_decel);

    const double integrated_velocity_scale =
        (tau * tau - after_acceleration * after_acceleration 
            - after_deceleration * after_deceleration ) / (2.0 * t_a);

    const Eigen::Vector3d traveled_displacement = v_max * integrated_velocity_scale;

    CartesianReference ref;

    if (is_forward) {
        ref.position = start_position_ + traveled_displacement;
        ref.linear_velocity = velocity;
        ref.linear_acceleration = acceleration;
    } else {
        ref.position = end_position_ - traveled_displacement;
        ref.linear_velocity = -velocity;
        ref.linear_acceleration = -acceleration;
    }

    return ref;
}


} // namespace trajectory
