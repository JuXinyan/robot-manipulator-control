#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <filesystem>
#include <iostream>

#include <mujoco/mujoco.h>

#include "experiments/redundancy_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"

namespace{
std::string_view redundancyLogFilename(
    experiments::RedundancyMode mode
) {
    switch (mode) {
        case experiments::RedundancyMode::Disabled:
            return "redundancy_disabled.csv";
        case experiments::RedundancyMode::MoorePenrose:
            return "redundancy_enabled.csv";
        case experiments::RedundancyMode::DampedLeastSquares:
            return "redundancy_damped_least_squares.csv";
    }
    throw std::logic_error("Unknown redundancy mode.");
}
}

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

        const experiments::RedundancyMode experiment_modes[] = {
            // experiments::RedundancyMode::Disabled, 
            // experiments::RedundancyMode::MoorePenrose,
            experiments::RedundancyMode::DampedLeastSquares};
        constexpr double experiment_duration = 25.0;

        for (const experiments::RedundancyMode redundancy_mode : experiment_modes) {
            experiments::RedundancyExperimentConfig config;

            config.home_configuration.resize(7);
            config.home_configuration <<
                0.0, 0.0, 0.0,
                -1.57079, 0.0, 1.57079,
                -0.7853;
            config.redundancy_mode = redundancy_mode;
            config.log_path = log_directory / redundancyLogFilename(redundancy_mode);
            config.model_path = model_path;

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
