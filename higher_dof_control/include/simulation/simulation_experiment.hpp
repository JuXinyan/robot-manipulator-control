#pragma once

#include <mujoco/mujoco.h>

namespace simulation{

class SimulationExperiment {
public:
    virtual ~SimulationExperiment() = default;

    virtual void onStart() = 0;

    virtual void onControlStep(double simulation_time) = 0;

    virtual void onPhysicsStepCompleted(double simulation_time)
    {
    }

    virtual void onFrame(double simulation_time) = 0;

    virtual void onFinish()
    {
    }

    virtual void drawOverlay(mjvScene* scene) = 0;
};

}// namespace simulation
