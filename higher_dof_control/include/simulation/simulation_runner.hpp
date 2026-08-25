#pragma once

#include <optional>

#include <mujoco/mujoco.h>

#include "simulation/mujoco_viewer.hpp"
#include "simulation/simulation_experiment.hpp"

namespace simulation{

enum class SimulationRunResult {
    Completed,
    WindowClosed,
    Stopped
};


class SimulationRunner {
public:
    SimulationRunner(
        const mjModel* model,
        mjData* data,
        MujocoViewer& viewer
    );

    SimulationRunner(
        const mjModel* model,
        mjData* data
    );

    SimulationRunResult run(
        SimulationExperiment& experiment,
        std::optional<double> duration_seconds = std::nullopt
    );

    SimulationRunResult runHeadless(
        SimulationExperiment& experiment,
        double duration_seconds
    );

private:
    void resetExperiment(
        SimulationExperiment& experiment
    );

    const mjModel* model_;
    mjData* data_;
    MujocoViewer* viewer_;
};

}// namespace simulation
