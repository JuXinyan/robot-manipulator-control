#include "simulation/simulation_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace simulation {

SimulationRunner::SimulationRunner(
    const mjModel* model,
    mjData* data,
    MujocoViewer& viewer
    )
    : model_(model),
      data_(data),
      viewer_(&viewer)
{
    if (model_ == nullptr) {
        throw std::invalid_argument("SimulationRunner: model must not be null.");
    }

    if (data_ == nullptr) {
        throw std::invalid_argument("SimulationRunner: data must not be null.");
    }
}

SimulationRunner::SimulationRunner(
    const mjModel* model,
    mjData* data
    )
    : model_(model),
      data_(data),
      viewer_(nullptr)
{
    if (model_ == nullptr) {
        throw std::invalid_argument("SimulationRunner: model must not be null.");
    }

    if (data_ == nullptr) {
        throw std::invalid_argument("SimulationRunner: data must not be null.");
    }
}

void SimulationRunner::resetExperiment(
    SimulationExperiment& experiment
)
{
    mj_resetData(model_, data_);
    // Populate world-space geom/body/site transforms before onStart reads
    // scenario metadata. A second forward pass below applies any initial
    // state changes made by the experiment.
    mj_forward(model_, data_);
    if (viewer_ != nullptr) {
        viewer_->clearPerturbation();
    }
    experiment.onStart();
    mj_forward(model_, data_);
}

SimulationRunResult SimulationRunner::run(
    SimulationExperiment& experiment,
    std::optional<double> duration_seconds)
{
    if (duration_seconds.has_value()&& duration_seconds.value() <= 0.0) 
    {
        throw std::invalid_argument("SimulationRunner: duration must be positive.");
    }

    if (viewer_ == nullptr) {
        throw std::runtime_error(
            "SimulationRunner: interactive run requires a viewer."
        );
    }

    if (viewer_->shouldClose()) {
        return SimulationRunResult::WindowClosed;
    }

    resetExperiment(experiment);

    using SimulationClock = std::chrono::steady_clock;

    constexpr double target_frame_period = 1.0 / 60.0;
    constexpr double max_frame_lag = 0.1;

    const auto target_frame_duration =
        std::chrono::duration_cast<SimulationClock::duration>(
            std::chrono::duration<double>(
                target_frame_period
            )
        );

    const double physics_timestep = model_->opt.timestep;

    if (physics_timestep <= 0.0) {
        throw std::runtime_error("SimulationRunner: physics timestep must be positive.");
    }

    const int max_physics_steps_per_frame =
        static_cast<int>(
            std::ceil(target_frame_period / physics_timestep)
        );

    double physics_accumulator = 0.0;

    auto previous_frame_start = SimulationClock::now();
    auto next_frame_start = previous_frame_start;

    // ====================================================================
    // =========================== main loop ===========================
    while (!viewer_->shouldClose()) {
        if (viewer_->consumeStopRequest()) {
            experiment.onFinish();
            return SimulationRunResult::Stopped;
        }

        if (viewer_->consumeResetRequest()) {
            resetExperiment(experiment);

            physics_accumulator = 0.0;

            previous_frame_start = SimulationClock::now();
            next_frame_start = previous_frame_start;

            continue;
        }

        if (duration_seconds.has_value()&& data_->time >= duration_seconds.value()) 
        {
            experiment.onFinish();
            return SimulationRunResult::Completed;
        }

        const auto frame_start = SimulationClock::now();

        const double elapsed_wall_time =
            std::chrono::duration<double>(frame_start - previous_frame_start).count();

        previous_frame_start = frame_start;

        physics_accumulator += std::min(
            elapsed_wall_time,
            max_frame_lag);

        const auto physics_deadline = frame_start + target_frame_duration;
        int physics_steps = 0;

        // ====================================================================
        // =========================== physical loop ===========================
        while (
            physics_accumulator >= physics_timestep
            && physics_steps < max_physics_steps_per_frame
            && SimulationClock::now() < physics_deadline
            && (!duration_seconds.has_value()
                || data_->time < duration_seconds.value())) 
        {
            mj_step1(model_, data_);
            viewer_->applyPerturbation(data_);
            experiment.onControlStep(data_->time);
            mj_step2(model_, data_);
            experiment.onPhysicsStepCompleted(data_->time);

            physics_accumulator -= physics_timestep;
            ++physics_steps;
        }

        if (physics_accumulator >= physics_timestep) {
            physics_accumulator = std::fmod(physics_accumulator, physics_timestep);
        }

        viewer_->beginFrame(data_);
        experiment.drawOverlay(viewer_->scene());
        viewer_->endFrame();

        if (physics_steps > 0) {
            experiment.onFrame(data_->time);
        }

        next_frame_start += target_frame_duration;

        const auto frame_end = SimulationClock::now();

        if (frame_end < next_frame_start) {
            std::this_thread::sleep_until(next_frame_start);
        } else {
            next_frame_start = frame_end;
        }
    }

    experiment.onFinish();
    return SimulationRunResult::WindowClosed;
}

SimulationRunResult SimulationRunner::runHeadless(
    SimulationExperiment& experiment,
    const double duration_seconds
)
{
    if (duration_seconds <= 0.0) {
        throw std::invalid_argument("SimulationRunner: duration must be positive.");
    }

    resetExperiment(experiment);

    while (data_->time < duration_seconds) {
        mj_step1(model_, data_);
        experiment.onControlStep(data_->time);
        mj_step2(model_, data_);
        experiment.onPhysicsStepCompleted(data_->time);
    }

    experiment.onFinish();
    return SimulationRunResult::Completed;
}

}  // namespace simulation
