#pragma once
#include <Eigen/Dense>

namespace trajectory{

struct CartesianTrajectoryPoint {
    Eigen::Vector3d position;
    Eigen::Vector3d velocity;
    Eigen::Vector3d acceleration;};

class EllipseTrajectory{
public:
    EllipseTrajectory(
        double omega, 
        const Eigen::Vector2d& ellipseSemiAxisLength,
        const Eigen::Matrix3d& ellipseOrientation, 
        const Eigen::Vector3d& ellipseCenter
    );
    double period() const;

    CartesianTrajectoryPoint sample(double t) const;

private:
    double omega_;
    Eigen::Vector2d ellipse_semi_axis_length_;
    Eigen::Matrix3d ellipse_orientation_;
    Eigen::Vector3d ellipse_center_;
    Eigen::Matrix<double, 3, 2> ellipse_shape_matrix_;
};

class LinearOscillationTrajectory{
public:    
    LinearOscillationTrajectory(
        double cycle_period,
        const Eigen::Vector3d& start_position,
        const Eigen::Vector3d& end_position
    );

    CartesianTrajectoryPoint sample(double t) const;

private:
    double cycle_period_;
    Eigen::Vector3d start_position_;
    Eigen::Vector3d end_position_;
    Eigen::Vector3d displacement_;

    Eigen::Vector3d trapezoidalVelocity(const double tau, const double t_a) const;
};

} // namespace trajectory