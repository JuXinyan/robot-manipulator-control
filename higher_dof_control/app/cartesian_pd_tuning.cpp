#include <cstdlib>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "experiments/cartesian_pd_tuning_experiment.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "simulation/simulation_runner.hpp"

namespace {

struct CommandLineOptions : controllers::CartesianImpedanceParameters {
    Eigen::Matrix<double, 7, 1> home_configuration =
        (Eigen::Matrix<double, 7, 1>() <<
            0.0, 0.0, 0.0,
            -1.57079, 0.0, 1.57079,
            -0.7853).finished();
    Eigen::Matrix<double, 7, 1> trajectory_home_configuration =
        home_configuration;
    bool trajectory_home_set = false;
    experiments::CartesianPdTuningTrajectoryType trajectory_type =
        experiments::CartesianPdTuningTrajectoryType::Linear;
    double nominal_cycle_period = 10.0;
    double simulation_duration = 15.0;
    double orientation_amplitude_degrees = 10.0;
    double orientation_cycle_period = 10.0;
    double position_task_weight = 1.0;
    double orientation_task_weight = 1.0;
    double amplitude_scale = 1.0;
    double torque_failure_scale = 10.0;
    double velocity_failure_scale = 2.0;
    Eigen::Vector3d linear_displacement = Eigen::Vector3d(0.0, 0.2, 0.0);
    Eigen::Vector2d ellipse_axes = Eigen::Vector2d(0.06, 0.09);
    Eigen::Vector3d ellipse_shift = Eigen::Vector3d(
        -0.04549134494133358,
        -0.03152592404111726,
        -0.023165786168017806
    );
    Eigen::Vector3d ellipse_rotation = Eigen::Vector3d(-15.0, 20.0, 15.0);
    std::string scenario = "nominal";
    std::string run_id = "run";
    std::filesystem::path output_path =
        std::filesystem::path(PROJECT_ROOT) / "logs" / "tuning" /
        "cartesian_pd_tuning.csv";
    bool detailed_log = false;
    bool orientation_excitation = false;
};

void printUsage()
{
    std::cout
        << "Usage: fr3_cartesian_pd_tuning [options]\n"
        << "  --kp X Y Z                 Position stiffness gains\n"
        << "  --kd X Y Z                 Position damping gains\n"
        << "  --orientation-kp X Y Z     Orientation stiffness gains\n"
        << "  --orientation-kd X Y Z     Orientation damping gains\n"
        << "  --orientation-excitation   Enable smooth orientation motion\n"
        << "  --orientation-amplitude-deg DEGREES\n"
        << "  --orientation-period SECONDS\n"
        << "  --position-weight VALUE\n"
        << "  --orientation-weight VALUE\n"
        << "  --trajectory ellipse|linear|hold\n"
        << "  --period SECONDS           Nominal trajectory cycle period\n"
        << "  --amplitude-scale VALUE    Scale trajectory displacement\n"
        << "  --linear-displacement X Y Z\n"
        << "  --ellipse-axes A B         Ellipse semi-axes in metres\n"
        << "  --ellipse-shift X Y Z      Center shift from trajectory home\n"
        << "  --ellipse-rotation X Y Z   Ellipse rotation in degrees\n"
        << "  --home Q1 Q2 Q3 Q4 Q5 Q6 Q7\n"
        << "  --trajectory-home Q1 Q2 Q3 Q4 Q5 Q6 Q7\n"
        << "  --scenario slow|nominal|fast\n"
        << "                              Period scales: 1.5, 1.0, 0.75\n"
        << "  --duration SECONDS         Headless simulation duration\n"
        << "  --torque-failure-scale VALUE\n"
        << "  --velocity-failure-scale VALUE\n"
        << "  --output PATH              Compact result CSV path\n"
        << "  --run-id ID                Run identifier stored in the CSV\n"
        << "  --detailed-log             Keep the per-control-step CSV\n"
        << "  --help\n";
}

double parseDouble(
    const char* text,
    const std::string_view option
)
{
    std::size_t parsed_size = 0;
    const std::string value(text);
    const double parsed = std::stod(value, &parsed_size);
    if (parsed_size != value.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument(
            std::string(option) + " requires a finite number."
        );
    }
    return parsed;
}

Eigen::Vector3d parseVector3(
    int& index,
    const int argc,
    char** argv,
    const std::string_view option
)
{
    if (index + 3 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires three values."
        );
    }
    Eigen::Vector3d values;
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        values(axis) = parseDouble(argv[++index], option);
    }
    return values;
}

Eigen::Vector2d parseVector2(
    int& index,
    const int argc,
    char** argv,
    const std::string_view option
)
{
    if (index + 2 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires two values."
        );
    }
    Eigen::Vector2d values;
    for (Eigen::Index axis = 0; axis < 2; ++axis) {
        values(axis) = parseDouble(argv[++index], option);
    }
    return values;
}

Eigen::Matrix<double, 7, 1> parseHomeConfiguration(
    int& index,
    const int argc,
    char** argv
)
{
    if (index + 7 >= argc) {
        throw std::invalid_argument("--home requires seven values.");
    }
    Eigen::Matrix<double, 7, 1> values;
    for (Eigen::Index joint = 0; joint < 7; ++joint) {
        values(joint) = parseDouble(argv[++index], "--home");
    }
    return values;
}

CommandLineOptions parseCommandLine(
    const int argc,
    char** argv
)
{
    CommandLineOptions options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help") {
            printUsage();
            std::exit(EXIT_SUCCESS);
        } else if (argument == "--kp") {
            options.position_kp = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--kd") {
            options.position_kd = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--orientation-kp") {
            options.orientation_kp = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--orientation-kd") {
            options.orientation_kd = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--orientation-excitation") {
            options.orientation_excitation = true;
        } else if (argument == "--orientation-amplitude-deg") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--orientation-amplitude-deg requires one value."
                );
            }
            options.orientation_amplitude_degrees = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--orientation-period") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--orientation-period requires one value."
                );
            }
            options.orientation_cycle_period = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--position-weight") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--position-weight requires one value."
                );
            }
            options.position_task_weight = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--orientation-weight") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--orientation-weight requires one value."
                );
            }
            options.orientation_task_weight = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--trajectory") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--trajectory requires ellipse, linear, or hold."
                );
            }
            const std::string_view value(argv[index]);
            if (value == "ellipse") {
                options.trajectory_type =
                    experiments::CartesianPdTuningTrajectoryType::Ellipse;
            } else if (value == "linear") {
                options.trajectory_type =
                    experiments::CartesianPdTuningTrajectoryType::Linear;
            } else if (value == "hold") {
                options.trajectory_type =
                    experiments::CartesianPdTuningTrajectoryType::Hold;
            } else {
                throw std::invalid_argument(
                    "--trajectory requires ellipse, linear, or hold."
                );
            }
        } else if (argument == "--period") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--period requires one value."
                );
            }
            options.nominal_cycle_period = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--amplitude-scale") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--amplitude-scale requires one value."
                );
            }
            options.amplitude_scale = parseDouble(argv[index], argument);
        } else if (argument == "--linear-displacement") {
            options.linear_displacement = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--ellipse-axes") {
            options.ellipse_axes = parseVector2(index, argc, argv, argument);
        } else if (argument == "--ellipse-shift") {
            options.ellipse_shift = parseVector3(index, argc, argv, argument);
        } else if (argument == "--ellipse-rotation") {
            options.ellipse_rotation = parseVector3(
                index,
                argc,
                argv,
                argument
            );
        } else if (argument == "--home") {
            options.home_configuration = parseHomeConfiguration(
                index,
                argc,
                argv
            );
        } else if (argument == "--trajectory-home") {
            options.trajectory_home_configuration = parseHomeConfiguration(
                index,
                argc,
                argv
            );
            options.trajectory_home_set = true;
        } else if (argument == "--scenario") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--scenario requires slow, nominal, or fast."
                );
            }
            options.scenario = argv[index];
            if (
                options.scenario != "slow" &&
                options.scenario != "nominal" &&
                options.scenario != "fast"
            ) {
                throw std::invalid_argument(
                    "--scenario requires slow, nominal, or fast."
                );
            }
        } else if (argument == "--duration") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--duration requires one value."
                );
            }
            options.simulation_duration = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--torque-failure-scale") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--torque-failure-scale requires one value."
                );
            }
            options.torque_failure_scale = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--velocity-failure-scale") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--velocity-failure-scale requires one value."
                );
            }
            options.velocity_failure_scale = parseDouble(
                argv[index],
                argument
            );
        } else if (argument == "--output") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--output requires a path."
                );
            }
            options.output_path = argv[index];
        } else if (argument == "--run-id") {
            if (++index >= argc) {
                throw std::invalid_argument(
                    "--run-id requires a value."
                );
            }
            options.run_id = argv[index];
        } else if (argument == "--detailed-log") {
            options.detailed_log = true;
        } else {
            throw std::invalid_argument(
                "Unknown option: " + std::string(argument)
            );
        }
    }
    if (
        options.amplitude_scale <= 0.0 ||
        options.torque_failure_scale <= 0.0 ||
        options.velocity_failure_scale <= 0.0
    ) {
        throw std::invalid_argument(
            "Amplitude and failure scales must be positive."
        );
    }
    if ((options.ellipse_axes.array() <= 0.0).any()) {
        throw std::invalid_argument("--ellipse-axes must be positive.");
    }
    if (
        !options.linear_displacement.allFinite() ||
        options.linear_displacement.isZero()
    ) {
        throw std::invalid_argument(
            "--linear-displacement must be finite and non-zero."
        );
    }
    if (!options.trajectory_home_set) {
        options.trajectory_home_configuration = options.home_configuration;
    }
    return options;
}

double scenarioPeriodScale(const std::string_view scenario)
{
    if (scenario == "slow") {
        return 1.5;
    }
    if (scenario == "nominal") {
        return 1.0;
    }
    if (scenario == "fast") {
        return 0.75;
    }
    throw std::invalid_argument("Unknown tuning scenario.");
}

std::filesystem::path detailedLogPath(
    const std::filesystem::path& output_path
)
{
    return output_path.parent_path() /
        (output_path.stem().string() + "_detail.csv");
}

}  // namespace

int main(int argc, char** argv)
{
    CommandLineOptions options;
    try {
        options = parseCommandLine(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        printUsage();
        return EXIT_FAILURE;
    }

    const std::filesystem::path project_root = PROJECT_ROOT;
    const std::filesystem::path model_path =
        project_root / "models" / "franka_fr3" / "scene_torque.xml";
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
    std::unique_ptr<experiments::CartesianPdTuningExperiment> experiment;
    try {
        fr3::Fr3Mujoco robot(model, data);
        simulation::SimulationRunner runner(model, data);

        experiments::CartesianPdTuningConfig config;
        config.home_configuration = options.home_configuration;
        config.trajectory_home_configuration =
            options.trajectory_home_configuration;
        config.position_kp = options.position_kp;
        config.position_kd = options.position_kd;
        config.orientation_kp = options.orientation_kp;
        config.orientation_kd = options.orientation_kd;
        config.position_task_weight = options.position_task_weight;
        config.orientation_task_weight = options.orientation_task_weight;
        config.orientation_excitation = options.orientation_excitation;
        config.orientation_amplitude =
            options.orientation_amplitude_degrees *
            std::numbers::pi / 180.0;
        const double period_scale = scenarioPeriodScale(options.scenario);
        config.orientation_cycle_period =
            options.orientation_cycle_period * period_scale;
        config.trajectory_type = options.trajectory_type;
        config.ellipse_axes_length =
            options.ellipse_axes * options.amplitude_scale;
        config.ellipse_shift_distances = options.ellipse_shift;
        config.ellipse_rotation_degrees = options.ellipse_rotation;
        config.linear_displacement =
            options.linear_displacement * options.amplitude_scale;
        config.cycle_period = options.nominal_cycle_period * period_scale;
        config.simulation_duration = options.simulation_duration;
        config.torque_failure_scale = options.torque_failure_scale;
        config.velocity_failure_scale = options.velocity_failure_scale;
        config.run_id = options.run_id;
        config.scenario = options.scenario;
        config.summary_path = options.output_path;
        config.detailed_log_path = detailedLogPath(options.output_path);
        config.log_mode = options.detailed_log
            ? experiments::ExperimentLogMode::Analysis
            : experiments::ExperimentLogMode::Summary;
        config.model_path = model_path;

        experiment = std::make_unique<
            experiments::CartesianPdTuningExperiment
        >(robot, config);

        std::cout << "Running Cartesian PD tuning: "
                  << config.run_id
                  << " (" << config.scenario << ")\n";
        const auto result = runner.runHeadless(
            *experiment,
            config.simulation_duration
        );
        if (
            result != simulation::SimulationRunResult::Completed ||
            !experiment->succeeded()
        ) {
            exit_status = EXIT_FAILURE;
        }
    } catch (const std::exception& exception) {
        if (experiment != nullptr) {
            try {
                experiment->finishWithFailure(exception.what());
            } catch (const std::exception& summary_exception) {
                std::cerr << "Failed to save failure summary: "
                          << summary_exception.what() << '\n';
            }
        }
        std::cerr << "Tuning run failed: "
                  << exception.what() << '\n';
        exit_status = EXIT_FAILURE;
    }

    mj_deleteData(data);
    mj_deleteModel(model);

    if (experiment != nullptr) {
        std::cout << "Tuning result: " << options.output_path << '\n';
    }
    return exit_status;
}
