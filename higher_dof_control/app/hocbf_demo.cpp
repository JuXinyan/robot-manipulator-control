#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numbers>
#include <string_view>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "experiments/hocbf_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"

namespace {

enum class AblationGroup {
    HocbfQpResidualOff,
    HocbfQpResidualOn,
    BaselineQpResidualOff
};

void configurePillarTrajectory(
    experiments::HocbfExperimentConfig& config
)
{
    // Original ellipse + central-pillar trajectory. Keep unchanged.
    config.trajectory_type = experiments::HocbfTrajectoryType::EllipseArc;
    config.ellipse_arc_axes_length = Eigen::Vector2d(0.23, 0.25);
    config.ellipse_arc_center_shift = Eigen::Vector3d(-0.21, -0.01, 0.02);
    config.ellipse_arc_rotation_degrees =
        Eigen::Vector3d(10.0, -10.0, -30.0);
    config.ellipse_arc_angular_speed =
        120.0 / 180.0 * std::numbers::pi;
    config.ellipse_arc_start_angle = -0.7 * std::numbers::pi;
    config.ellipse_arc_end_angle = 0.37 * std::numbers::pi;
}

void configureDualSphereTrajectory(
    experiments::HocbfExperimentConfig& config
)
{
    // Edit this block to design the dual-sphere trajectory independently.
    config.trajectory_type = experiments::HocbfTrajectoryType::EllipseArc;
    config.ellipse_arc_axes_length = Eigen::Vector2d(0.33, 0.3);
    config.ellipse_arc_center_shift = Eigen::Vector3d(-0.31, -0.06, 0.02);
    config.ellipse_arc_rotation_degrees =
        Eigen::Vector3d(90.0, -20.0, -30.0);
    config.ellipse_arc_angular_speed =
        70.0 / 180.0 * std::numbers::pi;
    config.ellipse_arc_start_angle = -0.7 * std::numbers::pi;
    config.ellipse_arc_end_angle = 0.37 * std::numbers::pi;
}

std::string_view groupName(const AblationGroup group)
{
    switch (group) {
    case AblationGroup::HocbfQpResidualOff:
        return "HOCBF QP residual compensation off";
    case AblationGroup::HocbfQpResidualOn:
        return "HOCBF QP residual compensation on";
    case AblationGroup::BaselineQpResidualOff:
        return "baseline QP residual compensation off";
    }
    return "unknown";
}

std::string_view logFilename(const AblationGroup group)
{
    switch (group) {
    case AblationGroup::HocbfQpResidualOff:
        return "hocbf_qp_residual_off.csv";
    case AblationGroup::HocbfQpResidualOn:
        return "hocbf_qp_residual_on.csv";
    case AblationGroup::BaselineQpResidualOff:
        return "baseline_qp_residual_off.csv";
    }
    return "unknown.csv";
}

}  // namespace

int main(int argc, char** argv)
{
    bool ci_mode = false;
    bool headless = false;
    bool dual_sphere_mode = false;
    if (argc == 2 && std::string_view(argv[1]) == "--ci") {
        ci_mode = true;
        headless = true;
    } else if (argc == 2
               && std::string_view(argv[1]) == "--analysis") {
    } else if (argc == 2
               && std::string_view(argv[1]) == "--analysis-headless") {
        headless = true;
    } else if (argc == 2
               && std::string_view(argv[1]) == "--dual-sphere") {
        dual_sphere_mode = true;
    } else if (argc != 1) {
        std::cerr << "Usage: fr3_hocbf_demo "
                  << "[--analysis|--analysis-headless|--dual-sphere|--ci]\n";
        return EXIT_FAILURE;
    }

    const std::filesystem::path project_root = PROJECT_ROOT;
    const std::filesystem::path model_path =
        project_root / "models" / "franka_fr3"
        / (dual_sphere_mode
            ? "dual_sphere_scene.xml"
            : "obstacle_scene.xml");
    char error[1000] = {};

    mjModel* model = mj_loadXML(
        model_path.string().c_str(),
        nullptr,
        error,
        static_cast<int>(sizeof(error))
    );

    if (model == nullptr) {
        std::cerr << "Failed to load model: " << error << '\n';
        return EXIT_FAILURE;
    }

    mjData* data = mj_makeData(model);
    if (data == nullptr) {
        std::cerr << "Failed to create MuJoCo data.\n";
        mj_deleteModel(model);
        return EXIT_FAILURE;
    }

    int exit_status = EXIT_SUCCESS;

    try {
        fr3::Fr3Mujoco robot(model, data);
        std::unique_ptr<simulation::MujocoViewer> viewer;
        std::unique_ptr<simulation::SimulationRunner> runner;
        if (headless) {
            runner = std::make_unique<simulation::SimulationRunner>(
                model,
                data
            );
        } else {
            viewer = std::make_unique<simulation::MujocoViewer>(
                model,
                1200, 900,
                "HOCBF Ablation Comparison", 0
            );
            runner = std::make_unique<simulation::SimulationRunner>(
                model,
                data,
                *viewer
            );
        }

        experiments::HocbfExperimentConfig common_config;
        if (dual_sphere_mode) {
            configureDualSphereTrajectory(common_config);
        } else {
            configurePillarTrajectory(common_config);
        }
        common_config.home_configuration.resize(7);
        common_config.home_configuration <<
            0, -0.785, 0, -2.356, 0, 1.571, 0.785;
        common_config.log_mode = ci_mode
            ? experiments::ExperimentLogMode::Summary
            : experiments::ExperimentLogMode::Analysis;
        common_config.model_path = model_path;

        constexpr double experiment_duration = 25.0;
        const AblationGroup groups[] = {
            AblationGroup::HocbfQpResidualOff,
            AblationGroup::HocbfQpResidualOn,
            AblationGroup::BaselineQpResidualOff
        };
        for (const AblationGroup group : groups) {
            experiments::HocbfExperimentConfig config = common_config;
            config.enable_hocbf_constraints =
                group != AblationGroup::BaselineQpResidualOff;
            config.enable_residual_compensation =
                group == AblationGroup::HocbfQpResidualOn;
            const std::string_view log_directory = dual_sphere_mode
                ? "dual_sphere"
                : "hocbf";
            config.log_path = project_root / "logs" / log_directory
                / logFilename(group);
            if (ci_mode) {
                config.log_path = config.log_path.parent_path()
                    / (config.log_path.stem().string() + "_ci.csv");
            }

            std::cout << "Running HOCBF ablation group: "
                      << groupName(group) << '\n';
            experiments::HocbfExperiment experiment(robot, config);
            const simulation::SimulationRunResult result = headless
                ? runner->runHeadless(experiment, experiment_duration)
                : runner->run(experiment, experiment_duration);
            if (result != simulation::SimulationRunResult::Completed) {
                break;
            }
            std::cout << "Finished HOCBF ablation group: "
                      << groupName(group) << '\n';
        }
    } catch (const std::exception& exception) {
        std::cerr << "Simulation failed: "
                  << exception.what()
                  << '\n';
        exit_status = EXIT_FAILURE;
    }

    mj_deleteData(data);
    mj_deleteModel(model);

    return exit_status;
}
