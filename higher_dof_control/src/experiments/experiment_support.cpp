#include "experiments/experiment_support.hpp"

#include <numbers>
#include <stdexcept>

#include <Eigen/Geometry>

namespace experiments {

trajectory::EllipseTrajectory makeHomeCenteredEllipse(
    fr3::Fr3Mujoco& robot,
    const fr3::JointVector& home_configuration,
    double angular_frequency,
    const Eigen::Vector2d& ellipse_axes_length,
    const Eigen::Vector3d& ellipse_shift_distances,
    const Eigen::Vector3d& ellipse_rotation_degrees
)
{
    const auto home_kinematics = robot.evaluateKinematics(home_configuration);

    const double degrees_to_radians = std::numbers::pi / 180.0;
    const Eigen::AngleAxisd rotation_x(
        ellipse_rotation_degrees(0) * degrees_to_radians,
        Eigen::Vector3d::UnitX());
    const Eigen::AngleAxisd rotation_y(
        ellipse_rotation_degrees(1) * degrees_to_radians,
        Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd rotation_z(
        ellipse_rotation_degrees(2) * degrees_to_radians,
        Eigen::Vector3d::UnitZ());

    const Eigen::Matrix3d offset_orientation = (rotation_x * rotation_y * rotation_z).toRotationMatrix();
    const Eigen::Matrix3d anchor_orientation = home_kinematics.T_ee.block<3, 3>(0, 0);
    const Eigen::Matrix3d ellipse_orientation = anchor_orientation * offset_orientation;

    const Eigen::Vector3d ellipse_center = home_kinematics.T_ee.block<3, 1>(0, 3) + ellipse_shift_distances;

    return trajectory::EllipseTrajectory(
        angular_frequency,
        ellipse_axes_length,
        ellipse_orientation,
        ellipse_center
    );
}

void openFreshLog(
    std::ofstream& log_file,
    const std::filesystem::path& log_path
)
{
    if (log_file.is_open()) {
        log_file.close();
    }
    log_file.clear();
    if (!log_path.parent_path().empty()) {
        std::filesystem::create_directories(
            log_path.parent_path()
        );
    }
    log_file.open(
        log_path,
        std::ios::out | std::ios::trunc
    );
    if (!log_file) {
        throw std::runtime_error(
            "Failed to open log file: "
            + log_path.string()
        );
    }
}

EllipseTrajectoryOverlay::EllipseTrajectoryOverlay(
    const trajectory::EllipseTrajectory& trajectory,
    std::size_t segment_count
)
    : geometries_(segment_count)
{
    if (segment_count == 0) {
        throw std::invalid_argument(
            "Trajectory overlay requires at least one segment."
        );
    }
    const double period = trajectory.period();

    const float rgba[4] = {0.2f, 0.8f, 0.2f, 1.0f};

    for (std::size_t index = 0; index < segment_count; ++index) 
    {
        const double first_time =
            period * static_cast<double>(index) / static_cast<double>(segment_count);
        const double second_time =
            period * static_cast<double>(index + 1) / static_cast<double>(segment_count);

        const auto first_point = trajectory.sample(first_time);
        const auto second_point = trajectory.sample(second_time);

        mjtNum from[3] = {first_point.position(0), first_point.position(1), first_point.position(2)};

        mjtNum to[3] = {second_point.position(0), second_point.position(1), second_point.position(2)};

        mjv_initGeom(&geometries_[index], mjGEOM_LINE, nullptr, nullptr, nullptr, rgba);
        mjv_connector(&geometries_[index], mjGEOM_LINE, 1.0, from, to);
    }
}

void EllipseTrajectoryOverlay::draw(
    mjvScene* scene
) const
{
    if (scene == nullptr) {
        throw std::invalid_argument("Trajectory overlay requires a valid scene.");
    }

    for (const mjvGeom& geometry : geometries_) {
        if (scene->ngeom >= scene->maxgeom) {
            break;
        }

        scene->geoms[scene->ngeom] = geometry;
        ++scene->ngeom;
    }
}

}  // namespace experiments