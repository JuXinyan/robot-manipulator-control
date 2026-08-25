#pragma once

#include <array>
#include <variant>

#include "controllers/hocbf.hpp"
#include "controllers/inverse_dynamics_qp_controller.hpp"
#include "experiments/experiment_support.hpp"
#include "experiments/qp_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"
#include "trajectory/cartesian_trajectory.hpp"

namespace experiments {

enum class HocbfTrajectoryType {
    Ellipse,
    Linear
};

using HocbfTrajectory = std::variant<
    trajectory::EllipseTrajectory,
    trajectory::LinearOscillationTrajectory
>;

struct HocbfExperimentConfig : QpExperimentConfig {
    controllers::HocbfParameters hocbf;
    HocbfTrajectoryType trajectory_type = HocbfTrajectoryType::Linear;
    double linear_cycle_period = 5.0;
    Eigen::Vector3d linear_displacement = Eigen::Vector3d(0.0, 0.35, 0.0);
    std::array<double, fr3::Fr3Mujoco::kDof> link_capsule_radii = {
        0.09, 0.09, 0.08, 0.08, 0.075, 0.07, 0.06
    };

    Eigen::Vector3d position_kp = Eigen::Vector3d(4000.0, 4000.0, 4000.0);
    Eigen::Vector3d position_kd = Eigen::Vector3d(100.0, 100.0, 100.0);
    Eigen::Vector3d orientation_kp = Eigen::Vector3d(800.0, 800.0, 800.0);
    Eigen::Vector3d orientation_kd = Eigen::Vector3d(40.0, 40.0, 40.0);

    double broad_phase_threshold = 0.4;
    double activation_threshold = 0.2;

    double position_task_weight = 1;
    double orientation_task_weight = 1.2;
    double joint_acceleration_weight = 0.01;

    double centering_gain = 15.0;
    double nullspace_damping = 0.1;
};

class HocbfExperiment final
    : public simulation::SimulationExperiment {
public:
    HocbfExperiment(
        fr3::Fr3Mujoco& robot,
        HocbfExperimentConfig config
    );

    void onStart() override;

    void onControlStep(double simulation_time) override;

    void onPhysicsStepCompleted(double simulation_time) override;

    void onFrame(double simulation_time) override;

    void onFinish() override;

    void drawOverlay(mjvScene* scene) override;

private:
    fr3::Fr3Mujoco& robot_;

    HocbfExperimentConfig config_;

    controllers::InverseDynamicsQpController controller_;

    controllers::InverseDynamicsQpResult latest_control_result_;

    HocbfTrajectory trajectory_;

    TrajectoryOverlay overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ExperimentLog log_;
};

}  // namespace experiments
