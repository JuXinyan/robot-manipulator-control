#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>

#include <mujoco/mujoco.h>

#include "experiments/redundancy_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"

int main()
{
    const std::filesystem::path project_root = PROJECT_ROOT;
    const std::filesystem::path model_path = project_root / "models" / "franka_fr3" / "scene_torque.xml";
    const std::filesystem::path log_directory = project_root / "logs" / "redundancy";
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
        simulation::MujocoViewer viewer(
            model,
            1200, 900,
            "Redundancy Comparison", 0);

        simulation::SimulationRunner runner(model, data, viewer);

        const bool experiment_modes[] = {true, false};
        constexpr double experiment_duration = 25.0;

        for (const bool enable_redundancy : experiment_modes) {
            experiments::RedundancyExperimentConfig config;

            config.home_configuration = fr3::JointVector(
                0.0, 0.0, 0.0,
                -1.57079, 0.0, 1.57079,
                -0.7853);
            config.enable_redundancy = enable_redundancy;
            config.log_path = log_directory / (
                enable_redundancy
                    ? "redundancy_enabled.csv"
                    : "redundancy_disabled.csv"
            );

            experiments::RedundancyExperiment experiment(robot, config);

            std::cout << "Running experiment: "
                      << config.log_path.filename()
                      << '\n';

            // =================== main loop ===================
            const auto result = runner.run(
                experiment,
                experiment_duration
            );

            if (result != simulation::SimulationRunResult::Completed) 
            {   break;}

            std::cout << "Finished experiment: "
                      << config.log_path.filename()
                      << '\n';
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