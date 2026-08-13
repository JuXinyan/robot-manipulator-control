#pragma once

#include <Eigen/Dense>

struct TrajectoryPoint {
    Eigen::Vector2d position;
    Eigen::Vector2d velocity;
    Eigen::Vector2d acceleration;
};

TrajectoryPoint generateEllipseTrajectory(
    double t, 
    double omega, 
    const Eigen::Vector2d& ellipseAxis, 
    double ellipseAngle, 
    const Eigen::Vector2d& ellipseCenter
);