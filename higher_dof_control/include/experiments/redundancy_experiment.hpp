#pragma once

#include <filesystem>
#include <fstream>

#include <Eigen/Dense>

#include "trajectory/cartesian_trajectory.hpp"
#include "experiments/experiment_support.hpp"
#include "controllers/cartesian_controller.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"
#include "robot/joint_limits.hpp"

namespace experiments {

enum class RedundancyMode{
    Disabled,
    MoorePenrose,
    DampedLeastSquares
};

struct RedundancyExperimentConfig : ExperimentConfig {
    RedundancyExperimentConfig()
    {
        angular_frequency = 100.0 / 180.0 * std::numbers::pi;

        ellipse_axes_length = Eigen::Vector2d(0.2, 0.14);
        ellipse_shift_distances = Eigen::Vector3d(-0.08, -0.05, 0.16);
        ellipse_rotation_degrees = Eigen::Vector3d(15.0, 60.0, 15.0);
    }

    Eigen::Vector3d position_kp = Eigen::Vector3d(4500.0, 4500.0, 4500.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(500.0, 500.0, 500.0);

    RedundancyMode redundancy_mode = RedundancyMode::Disabled;

    double centering_gain = 2.0;
    double nullspace_damping = 0.1;
    double moore_penrose_relative_tolerance = 1e-4;
    double damped_least_squares_damping_factor = 0.3;

    std::filesystem::path log_path;
};

class RedundancyExperiment final
    : public simulation::SimulationExperiment {
public:
    RedundancyExperiment(
        fr3::Fr3Mujoco& robot,
        RedundancyExperimentConfig config
    );

    void onStart() override;

    void onControlStep(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void drawOverlay(mjvScene* scene) override;

private:
    void writeLogHeader();

    fr3::Fr3Mujoco& robot_;

    RedundancyExperimentConfig config_;

    robot::JointLimits joint_limits_;

    controllers::CartesianPositionController controller_;

    trajectory::EllipseTrajectory trajectory_;

    EllipseTrajectoryOverlay overlay_;

    std::ofstream log_file_;
};

}  // namespace experiments
