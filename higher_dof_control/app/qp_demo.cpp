#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string_view>
#include <Eigen/Dense>

#include <mujoco/mujoco.h>

#include "simulation/simulation_experiment.hpp"
#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_runner.hpp"
#include "experiments/qp_experiment.hpp"
#include "experiments/redundancy_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"

namespace{

enum class ControlMethod {
    CartesianImpedanceWithDampedNullspace,
    ConstrainedInverseDynamicsQp
};

std::string_view qpLogFilename(
    ControlMethod control_method
) {
    switch (control_method) {
        case ControlMethod::CartesianImpedanceWithDampedNullspace:
            return "redundancy_damped_least_squares.csv";
        case ControlMethod::ConstrainedInverseDynamicsQp:
            return "inverse_dynamics_qp.csv";
    }
    throw std::invalid_argument("Unsupported control method.");
}

std::string_view controlMethodName(
    ControlMethod control_method
) {
    switch (control_method) {
        case ControlMethod::CartesianImpedanceWithDampedNullspace:
            return "Cartesian impedance + damped nullspace";
        case ControlMethod::ConstrainedInverseDynamicsQp:
            return "Constrained inverse-dynamics QP";
    }
    throw std::invalid_argument("Unsupported control method.");
}

} // namespace anonymous

int main(int argc, char** argv)
{
    bool ci_mode = false;
    bool headless = false;
    if (argc == 2 && std::string_view(argv[1]) == "--ci") {
        ci_mode = true;
        headless = true;
    } else if (argc == 2 && std::string_view(argv[1]) == "--analysis") {
        ci_mode = false;
    } else if (argc == 2 && std::string_view(argv[1]) == "--analysis-headless") {
        ci_mode = false;
        headless = true;
    } else if (argc != 1) {
        std::cerr << "Usage: fr3_qp_demo [--analysis|--analysis-headless|--ci]\n";
        return EXIT_FAILURE;
    }

    const std::filesystem::path project_root = PROJECT_ROOT;
    const std::filesystem::path model_path = project_root / "models" / "franka_fr3" / "scene_torque.xml";
    const std::filesystem::path log_directory = project_root / "logs" / "qp";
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
                "Control Method Comparison", 0
            );
            runner = std::make_unique<simulation::SimulationRunner>(
                model,
                data,
                *viewer
            );
        }

        const ControlMethod experiment_modes[] = {
                ControlMethod::CartesianImpedanceWithDampedNullspace,
                ControlMethod::ConstrainedInverseDynamicsQp};
        constexpr double experiment_duration = 25.0;

        
        for (const ControlMethod control_mode : experiment_modes) {
            std::unique_ptr<simulation::SimulationExperiment> experiment;

            Eigen::VectorXd home_configuration(7);
            home_configuration <<
                0.0, 0.0, 0.0,
                -1.57079, 0.0, 1.57079,
                -0.7853;

            std::filesystem::path log_path =
                log_directory / qpLogFilename(control_mode);
            if (ci_mode) {
                log_path = log_path.parent_path()
                    / (log_path.stem().string() + "_ci.csv");
            }

            switch (control_mode) {
                case ControlMethod::CartesianImpedanceWithDampedNullspace: {
                    experiments::RedundancyExperimentConfig config;

                    config.home_configuration = home_configuration;
                    config.redundancy_mode = experiments::RedundancyMode::DampedLeastSquares;
                    config.log_path = log_path;
                    config.log_mode = ci_mode
                        ? experiments::ExperimentLogMode::Summary
                        : experiments::ExperimentLogMode::Analysis;
                    config.model_path = model_path;
                    std::cout << "Running experiment: "
                            << controlMethodName(control_mode)
                            << '\n';

                    experiment = std::make_unique<experiments::RedundancyExperiment>(robot, config);
                    break;
                }
                
                case ControlMethod::ConstrainedInverseDynamicsQp: {
                    experiments::QpExperimentConfig config;

                    config.home_configuration = home_configuration;
                    config.log_path = log_path;
                    config.log_mode = ci_mode
                        ? experiments::ExperimentLogMode::Summary
                        : experiments::ExperimentLogMode::Analysis;
                    config.model_path = model_path;
                    std::cout << "Running experiment: "
                            << controlMethodName(control_mode)
                            << '\n';

                    experiment = std::make_unique<experiments::QpExperiment>(robot, config);
                    break;
                }
            }

            // =================== main loop ===================
            const auto result = headless
                ? runner->runHeadless(
                    *experiment,
                    experiment_duration
                )
                : runner->run(
                    *experiment,
                    experiment_duration
                );

            if (result != simulation::SimulationRunResult::Completed) 
            {   break;}

            std::cout << "Finished experiment: "
                      << controlMethodName(control_mode)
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
