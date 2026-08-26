#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "experiments/hocbf_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"

int main()
{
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

        experiments::HocbfExperimentConfig config;
        config.trajectory_type =
            experiments::HocbfTrajectoryType::Ellipse;
        config.home_configuration.resize(7);
        config.home_configuration <<
            0.0, 0.0, 0.0,
            -1.57079, 0.0, 1.57079,
            -0.7853;
        config.log_path =
            project_root / "logs" / "hocbf" / "hocbf.csv";
        config.model_path = model_path;

        experiments::HocbfExperiment experiment(robot, config);
        simulation::MujocoViewer viewer(
            model,
            1200, 900,
            "HOCBF Obstacle Avoidance", 0
        );
        simulation::SimulationRunner runner(model, data, viewer);

        constexpr double experiment_duration = 25.0;
        runner.run(experiment, experiment_duration);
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
