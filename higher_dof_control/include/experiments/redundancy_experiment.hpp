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
    }
    Eigen::Vector3d position_kp = Eigen::Vector3d(4500.0, 4500.0, 4500.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(500.0, 500.0, 500.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d(1000.0, 1000.0, 1000.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d(50.0, 50.0, 50.0);

    double position_task_weight = 1.0;
    double orientation_task_weight = 1.0;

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

    EllipseTrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ExperimentLog log_;
};

}  // namespace experiments
