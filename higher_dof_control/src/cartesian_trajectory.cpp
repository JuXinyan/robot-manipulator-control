#include "cartesian_trajectory.hpp"
#include <stdexcept>
#include <cmath>
#include <numbers>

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

EllipseTrajectory::TrajectoryPoint EllipseTrajectory::sample(double t) const
{
    TrajectoryPoint ref;
    Eigen::Vector2d phase_vector(
        std::cos(omega_ * t), 
        std::sin(omega_ * t)
    );
    Eigen::Vector2d phase_rate_vector(
        - omega_ * std::sin(omega_ * t), 
        omega_ * std::cos(omega_ * t)
    );
    Eigen::Vector3d p_local =  ellipse_shape_matrix_ * phase_vector;
    Eigen::Vector3d p_dot_local = ellipse_shape_matrix_ * phase_rate_vector;

    ref.position = ellipse_center_ + ellipse_orientation_ * p_local;
    ref.velocity = ellipse_orientation_ * p_dot_local;

    return ref;
}

double EllipseTrajectory::period() const
{
    return 2.0 * std::numbers::pi / omega_;
}