#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string_view>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "experiments/hocbf_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"

namespace {

enum class AblationGroup {
    BaselineQp,
    BaselineQpResidualOff,
    BaselineQpResidualOn,
    QpHocbf
};

std::string_view groupName(const AblationGroup group)
{
    switch (group) {
    case AblationGroup::BaselineQp:
        return "baseline inverse-dynamics QP";
    case AblationGroup::BaselineQpResidualOff:
        return "baseline QP residual compensation off";
    case AblationGroup::BaselineQpResidualOn:
        return "baseline QP residual compensation on";
    case AblationGroup::QpHocbf:
        return "inverse-dynamics QP + HOCBF";
    }
    return "unknown";
}

std::string_view logFilename(const AblationGroup group)
{
    switch (group) {
    case AblationGroup::BaselineQp:
        return "baseline_inverse_dynamics_qp.csv";
    case AblationGroup::BaselineQpResidualOff:
        return "baseline_qp_residual_off.csv";
    case AblationGroup::BaselineQpResidualOn:
        return "baseline_qp_residual_on.csv";
    case AblationGroup::QpHocbf:
        return "inverse_dynamics_qp_hocbf.csv";
    }
    return "unknown.csv";
}

}  // namespace

int main(int argc, char** argv)
{
    bool ci_mode = false;
    bool headless = false;
    if (argc == 2 && std::string_view(argv[1]) == "--ci") {
        ci_mode = true;
        headless = true;
    } else if (argc == 2
               && std::string_view(argv[1]) == "--analysis") {
    } else if (argc == 2
               && std::string_view(argv[1]) == "--analysis-headless") {
        headless = true;
    } else if (argc != 1) {
        std::cerr << "Usage: fr3_hocbf_demo "
                  << "[--analysis|--analysis-headless|--ci]\n";
        return EXIT_FAILURE;
    }

    const std::filesystem::path project_root = PROJECT_ROOT;
    const std::filesystem::path model_path =
        project_root / "models" / "franka_fr3" / "obstacle_scene.xml";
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
        common_config.trajectory_type =
            experiments::HocbfTrajectoryType::EllipseArc;
        common_config.home_configuration.resize(7);
        // common_config.home_configuration <<
        //     0.0, 0.0, 0.0,
        //     -1.57079, 0.0, 1.57079,
        //     -0.7853;
        common_config.home_configuration <<
            0, -0.785, 0, -2.356, 0, 1.571, 0.785;
        common_config.log_mode = ci_mode
            ? experiments::ExperimentLogMode::Summary
            : experiments::ExperimentLogMode::Analysis;
        common_config.model_path = model_path;

        constexpr double experiment_duration = 25.0;
        const AblationGroup groups[] = {
            AblationGroup::BaselineQp,
            AblationGroup::BaselineQpResidualOff,
            AblationGroup::BaselineQpResidualOn,
            AblationGroup::QpHocbf
        };
        for (const AblationGroup group : groups) {
            experiments::HocbfExperimentConfig config = common_config;
            config.enable_hocbf_constraints =
                group == AblationGroup::QpHocbf;
            if (group == AblationGroup::BaselineQpResidualOff) {
                config.enable_residual_compensation = false;
            } else if (group == AblationGroup::BaselineQpResidualOn) {
                config.enable_residual_compensation = true;
            }
            config.log_path = project_root / "logs" / "hocbf"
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
