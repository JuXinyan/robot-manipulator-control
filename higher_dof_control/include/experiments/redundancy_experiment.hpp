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

struct RedundancyExperimentConfig
    : ExperimentConfig,
      controllers::CartesianImpedanceParameters {
    RedundancyExperimentConfig()
    {
    }
    RedundancyMode redundancy_mode = RedundancyMode::Disabled;

    double centering_gain = 2.0;
    double nullspace_damping = 0.1;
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

    void onPhysicsStepCompleted(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void onFinish() override;

    void drawOverlay(mjvScene* scene) override;

private:
    fr3::Fr3Mujoco& robot_;

    RedundancyExperimentConfig config_;

    robot::JointLimits joint_limits_;

    controllers::CartesianController controller_;

    trajectory::EllipseTrajectory trajectory_;

    TrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ExperimentLog log_;
};

}  // namespace experiments
