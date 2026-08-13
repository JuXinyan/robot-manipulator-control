#include "trajectory.hpp"
#include <cmath>

TrajectoryPoint generateEllipseTrajectory(
    double t, 
    double omega, 
    const Eigen::Vector2d& ellipseAxis, 
    double ellipseAngle, 
    const Eigen::Vector2d& ellipseCenter
){
    TrajectoryPoint ref;
    Eigen::Vector2d p_local;
    Eigen::Vector2d p_dot_local;
    Eigen::Vector2d p_ddot_local;
    Eigen::Matrix2d R;

    R << std::cos(ellipseAngle), -std::sin(ellipseAngle),
                        std::sin(ellipseAngle),  std::cos(ellipseAngle);

    p_local(0) = ellipseAxis(0) * std::cos(omega * t);
    p_local(1) = ellipseAxis(1) * std::sin(omega * t);

    p_dot_local(0) = - ellipseAxis(0) * omega * std::sin(omega * t);
    p_dot_local(1) = ellipseAxis(1) * omega * std::cos(omega * t);

    p_ddot_local(0) = - ellipseAxis(0) * std::pow(omega, 2) * std::cos(omega * t);
    p_ddot_local(1) = - ellipseAxis(1) * std::pow(omega, 2) * std::sin(omega * t);

    ref.position = ellipseCenter + R * p_local;
    ref.velocity = R * p_dot_local;
    ref.acceleration = R * p_ddot_local;
    return ref;
}