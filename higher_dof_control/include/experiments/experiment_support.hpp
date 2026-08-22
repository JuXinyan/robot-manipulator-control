#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <vector>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "trajectory/cartesian_trajectory.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "fr3/fr3_types.hpp"

namespace experiments {

trajectory::EllipseTrajectory makeHomeCenteredEllipse(
    fr3::Fr3Mujoco& robot,
    const fr3::JointVector& home_configuration,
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