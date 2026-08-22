#pragma once

#include <filesystem>
#include <fstream>
#include <numbers>

#include <Eigen/Dense>

#include "trajectory/cartesian_trajectory.hpp"
#include "experiments/experiment_support.hpp"
#include "fr3/cartesian_controller.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "fr3/fr3_types.hpp"
#include "simulation/simulation_experiment.hpp"

namespace experiments {

struct CartesianTrackingConfig {
    fr3::JointVector home_configuration = fr3::JointVector::Zero();

    Eigen::Vector3d position_kp = Eigen::Vector3d(4000.0, 4000.0, 4000.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(500.0, 500.0, 500.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d( 1000.0, 1000.0, 1000.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d(50.0, 50.0, 50.0);

    double angular_frequency = 30.0 / 180.0 * std::numbers::pi;
    Eigen::Vector2d ellipse_axes_length = Eigen::Vector2d(0.05, 0.01);
    Eigen::Vector3d ellipse_shift_distances = Eigen::Vector3d(- 0.08, - 0.01, - 0.02);
    Eigen::Vector3d ellipse_rotation_degrees = Eigen::Vector3d(15.0, 20.0, 0.0);

    std::filesystem::path position_log_path;
    std::filesystem::path orientation_log_path;
};

class CartesianTrackingExperiment final
    : public simulation::SimulationExperiment {
public:
    CartesianTrackingExperiment(
        fr3::Fr3Mujoco& robot,
        CartesianTrackingConfig config
    );

    void onStart() override;

    void onControlStep(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void drawOverlay(mjvScene* scene) override;

private:
    fr3::Fr3Mujoco& robot_;

    CartesianTrackingConfig config_;

    fr3::CartesianController controller_;

    trajectory::EllipseTrajectory trajectory_;

    EllipseTrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_;
    Eigen::Vector3d desired_angular_velocity_ = Eigen::Vector3d::Zero();

    std::ofstream position_log_;
    std::ofstream orientation_log_;
};

}  // namespace experiments