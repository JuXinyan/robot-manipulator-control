#pragma once

#include <array>
#include <optional>
#include <variant>

#include "constraints/hocbf_constraint.hpp"
#include "controllers/inverse_dynamics_qp_controller.hpp"
#include "experiments/experiment_support.hpp"
#include "experiments/qp_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_experiment.hpp"
#include "trajectory/cartesian_trajectory.hpp"

namespace experiments {

enum class HocbfTrajectoryType {
    Ellipse,
    EllipseArc,
    Linear,
    Hold
};

using HocbfTrajectory = std::variant<
    trajectory::EllipseTrajectory,
    trajectory::EllipseArcTrajectory,
    trajectory::LinearOscillationTrajectory,
    trajectory::HoldPoseTrajectory
>;

struct HocbfExperimentConfig : QpExperimentConfig {
    bool enable_hocbf_constraints = true;
    constraints::HocbfParameters hocbf;
    HocbfTrajectoryType trajectory_type = HocbfTrajectoryType::EllipseArc;
    double linear_cycle_period = 5.0;
    Eigen::Vector3d linear_displacement = Eigen::Vector3d(-0.1, -0.44, -0.2);
    std::array<double, fr3::Fr3Mujoco::kDof> link_capsule_radii = {
        0.09, 0.09, 0.08, 0.08, 0.075, 0.07, 0.06
    };

    double angular_frequency = 80.0 / 180.0 * std::numbers::pi;

    Eigen::Vector2d ellipse_arc_axes_length = Eigen::Vector2d(0.23, 0.25);
    // Eigen::Vector3d ellipse_arc_center_shift = Eigen::Vector3d::Zero();
    Eigen::Vector3d ellipse_arc_center_shift = Eigen::Vector3d(-0.21, -0.01, +0.02);
    Eigen::Vector3d ellipse_arc_rotation_degrees =
        Eigen::Vector3d(10.0, -10.0, -30.0);
    double ellipse_arc_angular_speed =
        70.0 / 180.0 * std::numbers::pi;
    double ellipse_arc_start_angle = -0.7 * std::numbers::pi;
    double ellipse_arc_end_angle = 0.37 * std::numbers::pi;

    double broad_phase_threshold = 0.4;
    double activation_threshold = 0.2;

    double position_task_weight = 1.8;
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

    const ControlStepProfiling& latestProfiling() const;

private:
    fr3::Fr3Mujoco& robot_;

    HocbfExperimentConfig config_;

    controllers::InverseDynamicsQpController controller_;

    controllers::InverseDynamicsQpResult latest_control_result_;

    HocbfTrajectory trajectory_;

    std::optional<TrajectoryOverlay> overlay_;

    Eigen::Matrix3d desired_orientation_ = Eigen::Matrix3d::Identity();

    ControlStepProfiling latest_profiling_;

    Eigen::Matrix<double, fr3::Fr3Mujoco::kDof, fr3::Fr3Mujoco::kDof>
        latest_hocbf_coefficients_ = Eigen::MatrixXd::Zero(
            fr3::Fr3Mujoco::kDof, fr3::Fr3Mujoco::kDof
        );
    Eigen::Matrix<double, fr3::Fr3Mujoco::kDof, 1>
        latest_hocbf_upper_bounds_ = Eigen::Matrix<
            double, fr3::Fr3Mujoco::kDof, 1
        >::Zero();
    std::array<bool, fr3::Fr3Mujoco::kDof> latest_hocbf_active_{};

    ExperimentLog log_;
};

}  // namespace experiments
