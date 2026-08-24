#pragma once

#include <filesystem>
#include <fstream>

#include <Eigen/Dense>

#include "trajectory/cartesian_trajectory.hpp"
#include "experiments/experiment_support.hpp"
#include "controllers/cartesian_controller.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"

namespace experiments {

struct CartesianTrackingConfig : ExperimentConfig {
    Eigen::Vector3d position_kp = Eigen::Vector3d(4000.0, 4000.0, 4000.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(500.0, 500.0, 500.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d(1000.0, 1000.0, 1000.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d(50.0, 50.0, 50.0);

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

    controllers::CartesianController controller_;

    trajectory::EllipseTrajectory trajectory_;

    EllipseTrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_;
    Eigen::Vector3d desired_angular_velocity_ = Eigen::Vector3d::Zero();

    std::ofstream position_log_;
    std::ofstream orientation_log_;
};

}  // namespace experiments
