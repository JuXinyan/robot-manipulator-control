#pragma once
#include <Eigen/Dense>

class EllipseTrajectory{
public:
    struct TrajectoryPoint {
        Eigen::Vector3d position;
        Eigen::Vector3d velocity;};
    
    EllipseTrajectory(
        double omega, 
        const Eigen::Vector2d& ellipseSemiAxisLength,
        const Eigen::Matrix3d& ellipseOrientation, 
        const Eigen::Vector3d& ellipseCenter
    );
    double period() const;

    TrajectoryPoint sample(double t) const;

private:
    double omega_;
    Eigen::Vector2d ellipse_semi_axis_length_;
    Eigen::Matrix3d ellipse_orientation_;
    Eigen::Vector3d ellipse_center_;
    Eigen::Matrix<double, 3, 2> ellipse_shape_matrix_;
};
