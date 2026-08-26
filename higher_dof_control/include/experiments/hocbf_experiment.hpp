#pragma once

#include <array>
#include <optional>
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
    Linear,
    Hold
};

using HocbfTrajectory = std::variant<
    trajectory::EllipseTrajectory,
    trajectory::LinearOscillationTrajectory,
    trajectory::HoldPoseTrajectory
>;

struct HocbfExperimentConfig : QpExperimentConfig {
    controllers::HocbfParameters hocbf;
    HocbfTrajectoryType trajectory_type = HocbfTrajectoryType::Ellipse;
    double linear_cycle_period = 5.0;
    Eigen::Vector3d linear_displacement = Eigen::Vector3d(0.0, 0.05, 0.0);
    std::array<double, fr3::Fr3Mujoco::kDof> link_capsule_radii = {
        0.09, 0.09, 0.08, 0.08, 0.075, 0.07, 0.06
    };

    double angular_frequency = 40.0 / 180.0 * std::numbers::pi;

    Eigen::Vector2d ellipse_axes_length = Eigen::Vector2d(0.25, 0.15);
    Eigen::Vector3d ellipse_shift_distances = Eigen::Vector3d(-0.2, -0.12, +0.02);
    Eigen::Vector3d ellipse_rotation_degrees = Eigen::Vector3d(90.0, 0.0, -50.0);

    // Eigen::Vector3d position_kp = Eigen::Vector3d(4000.0, 4000.0, 4000.0);
    // Eigen::Vector3d position_kd = Eigen::Vector3d(100.0, 100.0, 100.0);
    // Eigen::Vector3d orientation_kp = Eigen::Vector3d(800.0, 800.0, 800.0);
    // Eigen::Vector3d orientation_kd = Eigen::Vector3d(40.0, 40.0, 40.0);

    double broad_phase_threshold = 0.4;
    double activation_threshold = 0.2;

    // double position_task_weight = 1.3;
    // double orientation_task_weight = 1.2;
    // double joint_acceleration_weight = 0.01;

    // double centering_gain = 10.0;
    // double nullspace_damping = 0.1;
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

    std::optional<TrajectoryOverlay> overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ExperimentLog log_;
};

}  // namespace experiments
