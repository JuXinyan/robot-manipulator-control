#pragma once
#include <Eigen/Dense>

namespace trajectory{

struct CartesianReference {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d linear_velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d linear_acceleration = Eigen::Vector3d::Zero();
    Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d angular_acceleration = Eigen::Vector3d::Zero();
};

class HoldPoseTrajectory {
public:
    HoldPoseTrajectory(
        const Eigen::Vector3d& position,
        const Eigen::Matrix3d& orientation
    );

    CartesianReference sample(double t) const;

private:
    Eigen::Vector3d position_;
    Eigen::Matrix3d orientation_;
};

class EllipseTrajectory{
public:
    EllipseTrajectory(
        double omega, 
        const Eigen::Vector2d& ellipseSemiAxisLength,
        const Eigen::Matrix3d& ellipseOrientation, 
        const Eigen::Vector3d& ellipseCenter
    );
    double period() const;

    CartesianReference sample(double t) const;

private:
    double omega_;
    Eigen::Vector2d ellipse_semi_axis_length_;
    Eigen::Matrix3d ellipse_orientation_;
    Eigen::Vector3d ellipse_center_;
    Eigen::Matrix<double, 3, 2> ellipse_shape_matrix_;
};

class EllipseArcTrajectory {
public:
    // start_angle and end_angle define the traversal direction;
    // angular_speed is the positive cruise-speed magnitude.
    EllipseArcTrajectory(
        double angular_speed,
        const Eigen::Vector2d& ellipse_semi_axis_length,
        const Eigen::Matrix3d& ellipse_orientation,
        const Eigen::Vector3d& ellipse_center,
        double start_angle,
        double end_angle
    );

    double period() const;

    CartesianReference sample(double t) const;

private:
    double angular_speed_;
    Eigen::Vector2d ellipse_semi_axis_length_;
    Eigen::Matrix3d ellipse_orientation_;
    Eigen::Vector3d ellipse_center_;
    double start_angle_;
    double angular_span_;
    double half_period_;
    double acceleration_duration_;
};

class LinearOscillationTrajectory{
public:    
    LinearOscillationTrajectory(
        double cycle_period,
        const Eigen::Vector3d& start_position,
        const Eigen::Vector3d& end_position
    );
    double period() const;

    CartesianReference sample(double t) const;

private:
    double cycle_period_;
    Eigen::Vector3d start_position_;
    Eigen::Vector3d end_position_;
    Eigen::Vector3d displacement_;
};

} // namespace trajectory
