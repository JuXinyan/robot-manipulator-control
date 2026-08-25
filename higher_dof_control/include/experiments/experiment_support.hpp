#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <vector>
#include <numbers>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "trajectory/cartesian_trajectory.hpp"
#include "fr3/fr3_mujoco.hpp"

namespace experiments {

struct ExperimentConfig {
    Eigen::VectorXd home_configuration;

    double angular_frequency = 100.0 / 180.0 * std::numbers::pi;

    Eigen::Vector2d ellipse_axes_length = Eigen::Vector2d(0.17, 0.25);
    Eigen::Vector3d ellipse_shift_distances = Eigen::Vector3d(-0.1, -0.05, +0.02);
    Eigen::Vector3d ellipse_rotation_degrees = Eigen::Vector3d(- 15.0, 20.0, 15.0);
};

trajectory::EllipseTrajectory makeHomeCenteredEllipse(
    fr3::Fr3Mujoco& robot,
    const Eigen::VectorXd& home_configuration,
    double angular_frequency,
    const Eigen::Vector2d& ellipse_axes_length,
    const Eigen::Vector3d& ellipse_shift_distances,
    const Eigen::Vector3d& ellipse_rotation_degrees
);

void openFreshLog(
    std::ofstream& log_file,
    const std::filesystem::path& log_path
);

class EllipseTrajectoryOverlay {
public:
    explicit EllipseTrajectoryOverlay(
        const trajectory::EllipseTrajectory& trajectory,
        std::size_t segment_count = 100
    );

    void draw(
        mjvScene* scene
    ) const;

private:
    std::vector<mjvGeom> geometries_;
};

}  // namespace experiments
