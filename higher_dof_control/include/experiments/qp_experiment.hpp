#pragma once

#include "trajectory/cartesian_trajectory.hpp"
#include "experiments/experiment_support.hpp"
#include "controllers/inverse_dynamics_qp_controller.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"
#include "robot/joint_limits.hpp"

namespace experiments {

struct QpExperimentConfig : ExperimentConfig {
    QpExperimentConfig()
    {
    }
    Eigen::Vector3d position_kp = Eigen::Vector3d(300.0, 300.0, 300.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(50.0, 50.0, 50.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d(300.0, 300.0, 300.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d(30.0, 30.0, 30.0);

    double position_task_weight = 1.0;
    double orientation_task_weight = 1.0;

    double centering_gain = 10.0;
    double nullspace_damping = 0.1;
    double moore_penrose_relative_tolerance = 1e-4;
    double damped_least_squares_damping_factor = 0.3;

    std::filesystem::path log_path;
};

class QpExperiment final
    : public simulation::SimulationExperiment {
public:
    QpExperiment(
        fr3::Fr3Mujoco& robot,
        QpExperimentConfig config
    );

    void onStart() override;

    void onControlStep(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void drawOverlay(mjvScene* scene) override;

private:
    void writeLogHeader();

    fr3::Fr3Mujoco& robot_;

    QpExperimentConfig config_;

    controllers::InverseDynamicsQpController controller_;
    
    controllers::InverseDynamicsQpResult latest_control_result_;

    trajectory::EllipseTrajectory trajectory_;

    EllipseTrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    std::ofstream log_file_;
};


}  // namespace experiments
