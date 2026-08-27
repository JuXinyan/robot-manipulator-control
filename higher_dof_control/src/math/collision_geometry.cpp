#include "math/collision_geometry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

namespace {

constexpr double kLengthTolerance = 1e-12;
constexpr double kSquaredLengthTolerance =
    kLengthTolerance * kLengthTolerance;
constexpr double kParameterTolerance = 1e-12;

bool isCapsuleValid(const math::collision::Capsule& capsule)
{
    return capsule.first_endpoint.allFinite()
        && capsule.second_endpoint.allFinite()
        && std::isfinite(capsule.radius)
        && capsule.radius >= 0.0;
}

bool isSphereValid(const math::collision::Sphere& sphere)
{
    return sphere.center.allFinite()
        && std::isfinite(sphere.radius)
        && sphere.radius >= 0.0;
}

bool isOrientationValid(const Eigen::Matrix3d& orientation)
{
    return orientation.allFinite()
        && (orientation.transpose() * orientation).isApprox(
            Eigen::Matrix3d::Identity(),
            1e-9
        )
        && orientation.determinant() > 0.0;
}

bool isBoxValid(const math::collision::Box& box)
{
    return isOrientationValid(box.orientation)
        && box.center.allFinite()
        && box.half_extents.allFinite()
        && (box.half_extents.array() > 0.0).all();
}

bool isPlaneValid(const math::collision::Plane& plane)
{
    return plane.point.allFinite()
        && plane.normal.allFinite()
        && std::abs(plane.normal.norm() - 1.0) <= 1e-9;
}

bool isThresholdValid(const double threshold)
{
    return std::isfinite(threshold) && threshold >= 0.0;
}

Eigen::Vector3d fallbackNormal(const Eigen::Vector3d& segment_direction)
{
    if (segment_direction.squaredNorm() <= kSquaredLengthTolerance) {
        return Eigen::Vector3d::UnitX();
    }
    return segment_direction.unitOrthogonal();
}

Eigen::Vector3d normalizedOrFallback(
    const Eigen::Vector3d& difference,
    const Eigen::Vector3d& segment_direction
)
{
    const double distance = difference.norm();
    return distance > kLengthTolerance
        ? difference / distance
        : fallbackNormal(segment_direction);
}

math::collision::Sphere obstacleSphere(
    const math::collision::ObstacleGeometry& obstacle
)
{
    return {obstacle.position, obstacle.size.x()};
}

math::collision::Capsule obstacleCapsule(
    const math::collision::ObstacleGeometry& obstacle
)
{
    const Eigen::Vector3d half_axis =
        obstacle.size.y() * obstacle.orientation.col(2);
    return {
        obstacle.position - half_axis,
        obstacle.position + half_axis,
        obstacle.size.x()
    };
}

math::collision::Box obstacleBox(
    const math::collision::ObstacleGeometry& obstacle
)
{
    return {
        obstacle.position,
        obstacle.orientation,
        obstacle.size
    };
}

math::collision::Plane obstaclePlane(
    const math::collision::ObstacleGeometry& obstacle
)
{
    return {
        obstacle.position,
        obstacle.orientation.col(2)
    };
}

bool isObstacleGeometryValid(
    const math::collision::ObstacleGeometry& obstacle
)
{
    if (
        !obstacle.position.allFinite() ||
        !obstacle.size.allFinite() ||
        (obstacle.size.array() < 0.0).any()
    ) {
        return false;
    }
    if (!isOrientationValid(obstacle.orientation)) {
        return false;
    }
    switch (obstacle.type) {
        case math::collision::GeometryType::Sphere:
            return isSphereValid(obstacleSphere(obstacle));
        case math::collision::GeometryType::Capsule:
            return isCapsuleValid(obstacleCapsule(obstacle));
        case math::collision::GeometryType::Box:
            return isBoxValid(obstacleBox(obstacle));
        case math::collision::GeometryType::Plane:
            return isPlaneValid(obstaclePlane(obstacle));
    }
    return false;
}

struct SegmentBoxPoints {
    Eigen::Vector3d segment_point;
    Eigen::Vector3d box_point;
    Eigen::Vector3d box_normal = Eigen::Vector3d::Zero();
    double signed_distance = 0.0;
    double segment_parameter = 0.0;
};

SegmentBoxPoints closestSegmentBoxPoints(
    const Eigen::Vector3d& first_endpoint,
    const Eigen::Vector3d& second_endpoint,
    const math::collision::Box& box
)
{
    const Eigen::Vector3d local_start =
        box.orientation.transpose() * (first_endpoint - box.center);
    const Eigen::Vector3d local_end =
        box.orientation.transpose() * (second_endpoint - box.center);
    const Eigen::Vector3d local_direction = local_end - local_start;

    std::array<double, 8> breakpoints{0.0, 1.0};
    std::size_t breakpoint_count = 2;
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        if (std::abs(local_direction(axis)) <= kLengthTolerance) {
            continue;
        }
        for (const double sign : {-1.0, 1.0}) {
            const double parameter =
                (sign * box.half_extents(axis) - local_start(axis))
                / local_direction(axis);
            if (parameter > 0.0 && parameter < 1.0) {
                breakpoints[breakpoint_count] = parameter;
                ++breakpoint_count;
            }
        }
    }
    for (std::size_t index = 1; index < breakpoint_count; ++index) {
        const double value = breakpoints[index];
        std::size_t insertion_index = index;
        while (
            insertion_index > 0 &&
            breakpoints[insertion_index - 1] > value
        ) {
            breakpoints[insertion_index] =
                breakpoints[insertion_index - 1];
            --insertion_index;
        }
        breakpoints[insertion_index] = value;
    }
    std::size_t unique_breakpoint_count = 1;
    for (std::size_t index = 1; index < breakpoint_count; ++index) {
        if (
            std::abs(
                breakpoints[unique_breakpoint_count - 1]
                - breakpoints[index]
            ) > kParameterTolerance
        ) {
            breakpoints[unique_breakpoint_count] = breakpoints[index];
            ++unique_breakpoint_count;
        }
    }
    breakpoint_count = unique_breakpoint_count;

    double best_parameter = 0.0;
    double best_distance_squared = std::numeric_limits<double>::infinity();
    auto consider = [&](const double parameter) {
        const double clamped_parameter = std::clamp(parameter, 0.0, 1.0);
        const Eigen::Vector3d segment_point =
            local_start + clamped_parameter * local_direction;
        const Eigen::Vector3d box_point = segment_point.cwiseMax(
            -box.half_extents
        ).cwiseMin(box.half_extents);
        const double distance_squared =
            (segment_point - box_point).squaredNorm();
        if (distance_squared < best_distance_squared) {
            best_distance_squared = distance_squared;
            best_parameter = clamped_parameter;
        }
    };

    for (std::size_t index = 0; index + 1 < breakpoint_count; ++index) {
        const double interval_start = breakpoints[index];
        const double interval_end = breakpoints[index + 1];
        consider(interval_start);
        consider(interval_end);

        const double midpoint = 0.5 * (interval_start + interval_end);
        const Eigen::Vector3d midpoint_point =
            local_start + midpoint * local_direction;
        Eigen::Vector3d active_direction = Eigen::Vector3d::Zero();
        Eigen::Vector3d active_offset = Eigen::Vector3d::Zero();
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            if (midpoint_point(axis) < -box.half_extents(axis)) {
                active_direction(axis) = local_direction(axis);
                active_offset(axis) =
                    local_start(axis) + box.half_extents(axis);
            } else if (midpoint_point(axis) > box.half_extents(axis)) {
                active_direction(axis) = local_direction(axis);
                active_offset(axis) =
                    local_start(axis) - box.half_extents(axis);
            }
        }
        const double denominator = active_direction.squaredNorm();
        if (denominator > kSquaredLengthTolerance) {
            consider(std::clamp(
                -active_direction.dot(active_offset) / denominator,
                interval_start,
                interval_end
            ));
        }
    }

    if (best_distance_squared > kSquaredLengthTolerance) {
        const Eigen::Vector3d local_segment_point =
            local_start + best_parameter * local_direction;
        const Eigen::Vector3d local_box_point =
            local_segment_point.cwiseMax(-box.half_extents)
                .cwiseMin(box.half_extents);
        return {
            box.center + box.orientation * local_segment_point,
            box.center + box.orientation * local_box_point,
            Eigen::Vector3d::Zero(),
            std::sqrt(best_distance_squared)
        };
    }

    std::array<double, 6> slopes;
    std::array<double, 6> offsets;
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        slopes[2 * axis] = local_direction(axis);
        offsets[2 * axis] = local_start(axis) - box.half_extents(axis);
        slopes[2 * axis + 1] = -local_direction(axis);
        offsets[2 * axis + 1] = -local_start(axis) - box.half_extents(axis);
    }

    std::array<double, 17> signed_distance_candidates{0.0, 1.0};
    std::size_t signed_distance_candidate_count = 2;
    for (std::size_t first = 0; first < slopes.size(); ++first) {
        for (std::size_t second = first + 1;
             second < slopes.size();
             ++second) {
            const double slope_difference = slopes[first] - slopes[second];
            if (std::abs(slope_difference) <= kLengthTolerance) {
                continue;
            }
            const double parameter =
                (offsets[second] - offsets[first]) / slope_difference;
            if (parameter > 0.0 && parameter < 1.0) {
                signed_distance_candidates[signed_distance_candidate_count] =
                    parameter;
                ++signed_distance_candidate_count;
            }
        }
    }

    double deepest_parameter = best_parameter;
    double deepest_signed_distance = std::numeric_limits<double>::infinity();
    std::size_t deepest_face = 0;
    for (std::size_t candidate_index = 0;
         candidate_index < signed_distance_candidate_count;
         ++candidate_index) {
        const double parameter =
            signed_distance_candidates[candidate_index];
        double signed_distance = -std::numeric_limits<double>::infinity();
        std::size_t active_face = 0;
        for (std::size_t face = 0; face < slopes.size(); ++face) {
            const double face_distance =
                slopes[face] * parameter + offsets[face];
            if (face_distance > signed_distance) {
                signed_distance = face_distance;
                active_face = face;
            }
        }
        if (
            signed_distance <= kLengthTolerance &&
            signed_distance < deepest_signed_distance
        ) {
            deepest_parameter = parameter;
            deepest_signed_distance = signed_distance;
            deepest_face = active_face;
        }
    }

    if (!std::isfinite(deepest_signed_distance)) {
        throw std::runtime_error(
            "Failed to determine a signed segment-box contact witness."
        );
    }

    const Eigen::Vector3d local_segment_point =
        local_start + deepest_parameter * local_direction;
    Eigen::Vector3d local_box_point = local_segment_point;
    Eigen::Vector3d local_box_normal = Eigen::Vector3d::Zero();
    const Eigen::Index face_axis =
        static_cast<Eigen::Index>(deepest_face / 2);
    const double face_sign = deepest_face % 2 == 0 ? 1.0 : -1.0;
    local_box_point(face_axis) = face_sign * box.half_extents(face_axis);
    local_box_normal(face_axis) = face_sign;

    return {
        box.center + box.orientation * local_segment_point,
        box.center + box.orientation * local_box_point,
        box.orientation * local_box_normal,
        deepest_signed_distance,
        deepest_parameter
    };
}

}  // namespace

namespace math::collision {

void validateCapsule(const Capsule& capsule)
{
    if (!isCapsuleValid(capsule)) {
        throw std::invalid_argument(
            "Capsule geometry must contain finite endpoints and a non-negative radius."
        );
    }
}

void validateSphere(const Sphere& sphere)
{
    if (!isSphereValid(sphere)) {
        throw std::invalid_argument(
            "Sphere geometry must contain a finite center and a non-negative radius."
        );
    }
}

void validateOrientation(const Eigen::Matrix3d& orientation)
{
    if (!isOrientationValid(orientation)) {
        throw std::invalid_argument(
            "Geometry orientation must be a finite proper rotation matrix."
        );
    }
}

void validateBox(const Box& box)
{
    validateOrientation(box.orientation);
    if (
        !box.center.allFinite() ||
        !box.half_extents.allFinite() ||
        (box.half_extents.array() <= 0.0).any()
    ) {
        throw std::invalid_argument(
            "Box geometry must contain a finite center and positive half extents."
        );
    }
}

void validatePlane(const Plane& plane)
{
    if (!isPlaneValid(plane)) {
        throw std::invalid_argument(
            "Plane geometry must contain a finite point and a unit normal."
        );
    }
}

void validateObstacleGeometry(const ObstacleGeometry& obstacle)
{
    if (
        !obstacle.position.allFinite() ||
        !obstacle.size.allFinite() ||
        (obstacle.size.array() < 0.0).any()
    ) {
        throw std::invalid_argument(
            "Obstacle geometry position and size must be finite, with non-negative size components."
        );
    }
    validateOrientation(obstacle.orientation);
    switch (obstacle.type) {
        case GeometryType::Sphere:
            validateSphere(obstacleSphere(obstacle));
            return;
        case GeometryType::Capsule:
            validateCapsule(obstacleCapsule(obstacle));
            return;
        case GeometryType::Box:
            validateBox(obstacleBox(obstacle));
            return;
        case GeometryType::Plane:
            validatePlane(obstaclePlane(obstacle));
            return;
    }
    throw std::invalid_argument("Unsupported obstacle geometry type.");
}

std::string_view geometryTypeName(const GeometryType type)
{
    switch (type) {
        case GeometryType::Sphere:
            return "sphere";
        case GeometryType::Capsule:
            return "capsule";
        case GeometryType::Box:
            return "box";
        case GeometryType::Plane:
            return "plane";
    }
    throw std::invalid_argument("Unsupported obstacle geometry type.");
}

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Capsule& obstacle,
    const double threshold
)
{
    assert(isCapsuleValid(robot));
    assert(isCapsuleValid(obstacle));
    assert(isThresholdValid(threshold));
    const Eigen::Vector3d robot_center =
        0.5 * (robot.first_endpoint + robot.second_endpoint);
    const Eigen::Vector3d obstacle_center =
        0.5 * (obstacle.first_endpoint + obstacle.second_endpoint);
    const double robot_bounding_radius =
        0.5 * (robot.second_endpoint - robot.first_endpoint).norm()
        + robot.radius;
    const double obstacle_bounding_radius =
        0.5 * (obstacle.second_endpoint - obstacle.first_endpoint).norm()
        + obstacle.radius;
    return (robot_center - obstacle_center).norm()
        - robot_bounding_radius
        - obstacle_bounding_radius <= threshold;
}

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Sphere& obstacle,
    const double threshold
)
{
    assert(isCapsuleValid(robot));
    assert(isSphereValid(obstacle));
    assert(isThresholdValid(threshold));
    return passesBoundingSphereBroadPhase(
        robot,
        Capsule{obstacle.center, obstacle.center, obstacle.radius},
        threshold
    );
}

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Box& obstacle,
    const double threshold
)
{
    assert(isCapsuleValid(robot));
    assert(isBoxValid(obstacle));
    assert(isThresholdValid(threshold));
    return passesBoundingSphereBroadPhase(
        robot,
        Sphere{obstacle.center, obstacle.half_extents.norm()},
        threshold
    );
}

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Plane& obstacle,
    const double threshold
)
{
    assert(isCapsuleValid(robot));
    assert(isPlaneValid(obstacle));
    assert(isThresholdValid(threshold));
    return true;
}

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const ObstacleGeometry& obstacle,
    const double threshold
)
{
    assert(isCapsuleValid(robot));
    assert(isObstacleGeometryValid(obstacle));
    assert(isThresholdValid(threshold));
    switch (obstacle.type) {
        case GeometryType::Sphere:
            return passesBoundingSphereBroadPhase(
                robot, obstacleSphere(obstacle), threshold
            );
        case GeometryType::Capsule:
            return passesBoundingSphereBroadPhase(
                robot, obstacleCapsule(obstacle), threshold
            );
        case GeometryType::Box:
            return passesBoundingSphereBroadPhase(
                robot, obstacleBox(obstacle), threshold
            );
        case GeometryType::Plane:
            return passesBoundingSphereBroadPhase(
                robot, obstaclePlane(obstacle), threshold
            );
    }
    throw std::invalid_argument("Unsupported obstacle geometry type.");
}

ClosestPoints closestPoints(
    const Capsule& robot,
    const Capsule& obstacle
)
{
    assert(isCapsuleValid(robot));
    assert(isCapsuleValid(obstacle));

    const Eigen::Vector3d robot_direction =
        robot.second_endpoint - robot.first_endpoint;
    const Eigen::Vector3d obstacle_direction =
        obstacle.second_endpoint - obstacle.first_endpoint;
    const Eigen::Vector3d start_difference =
        robot.first_endpoint - obstacle.first_endpoint;
    const double robot_length_squared = robot_direction.squaredNorm();
    const double obstacle_length_squared = obstacle_direction.squaredNorm();
    const double obstacle_projection =
        obstacle_direction.dot(start_difference);

    double robot_parameter = 0.0;
    double robot_parameter_raw = 0.0;
    double obstacle_parameter = 0.0;
    if (
        robot_length_squared <= kSquaredLengthTolerance &&
        obstacle_length_squared <= kSquaredLengthTolerance
    ) {
        robot_parameter = 0.0;
        obstacle_parameter = 0.0;
    } else if (robot_length_squared <= kSquaredLengthTolerance) {
        obstacle_parameter = std::clamp(
            obstacle_projection / obstacle_length_squared,
            0.0,
            1.0
        );
    } else {
        const double robot_projection =
            robot_direction.dot(start_difference);
        if (obstacle_length_squared <= kSquaredLengthTolerance) {
            robot_parameter_raw =
                -robot_projection / robot_length_squared;
            robot_parameter = std::clamp(
                robot_parameter_raw, 0.0, 1.0
            );
        } else {
            const double direction_dot =
                robot_direction.dot(obstacle_direction);
            const double denominator =
                robot_length_squared * obstacle_length_squared
                - direction_dot * direction_dot;
            if (denominator > kSquaredLengthTolerance) {
                robot_parameter_raw = (
                    direction_dot * obstacle_projection
                    - robot_projection * obstacle_length_squared
                ) / denominator;
                robot_parameter = std::clamp(
                    robot_parameter_raw, 0.0, 1.0
                );
            }
            obstacle_parameter =
                (direction_dot * robot_parameter + obstacle_projection)
                / obstacle_length_squared;
            if (obstacle_parameter < 0.0) {
                obstacle_parameter = 0.0;
                robot_parameter_raw = -robot_projection / robot_length_squared;
                robot_parameter = std::clamp(
                    robot_parameter_raw,
                    0.0,
                    1.0
                );
            } else if (obstacle_parameter > 1.0) {
                obstacle_parameter = 1.0;
                robot_parameter_raw =
                    (direction_dot - robot_projection) / robot_length_squared;
                robot_parameter = std::clamp(
                    robot_parameter_raw,
                    0.0,
                    1.0
                );
            }
        }
    }

    const Eigen::Vector3d robot_point =
        robot.first_endpoint + robot_parameter * robot_direction;
    const Eigen::Vector3d obstacle_point =
        obstacle.first_endpoint + obstacle_parameter * obstacle_direction;
    const Eigen::Vector3d difference = robot_point - obstacle_point;
    const double centerline_distance = difference.norm();
    return {
        robot_point,
        obstacle_point,
        normalizedOrFallback(difference, robot_direction),
        centerline_distance - robot.radius - obstacle.radius,
        robot_parameter_raw
    };
}

ClosestPoints closestPoints(
    const Capsule& robot,
    const Sphere& obstacle
)
{
    assert(isCapsuleValid(robot));
    assert(isSphereValid(obstacle));
    return closestPoints(
        robot,
        Capsule{obstacle.center, obstacle.center, obstacle.radius}
    );
}

ClosestPoints closestPoints(
    const Capsule& robot,
    const Box& obstacle
)
{
    assert(isCapsuleValid(robot));
    assert(isBoxValid(obstacle));
    const SegmentBoxPoints points = closestSegmentBoxPoints(
        robot.first_endpoint,
        robot.second_endpoint,
        obstacle
    );
    const Eigen::Vector3d difference =
        points.segment_point - points.box_point;
    const Eigen::Vector3d normal = points.signed_distance <= kLengthTolerance
        ? points.box_normal
        : normalizedOrFallback(
            difference,
            robot.second_endpoint - robot.first_endpoint
        );
    return {
        points.segment_point,
        points.box_point,
        normal,
        points.signed_distance - robot.radius,
        points.segment_parameter
    };
}

ClosestPoints closestPoints(
    const Capsule& robot,
    const Plane& obstacle
)
{
    assert(isCapsuleValid(robot));
    assert(isPlaneValid(obstacle));
    const double first_distance = obstacle.normal.dot(
        robot.first_endpoint - obstacle.point
    );
    const double second_distance = obstacle.normal.dot(
        robot.second_endpoint - obstacle.point
    );
    const Eigen::Vector3d robot_point =
        first_distance <= second_distance
        ? robot.first_endpoint
        : robot.second_endpoint;
    const double robot_parameter =
        first_distance <= second_distance ? 0.0 : 1.0;
    const double signed_distance = std::min(
        first_distance,
        second_distance
    );
    return {
        robot_point,
        robot_point - signed_distance * obstacle.normal,
        obstacle.normal,
        signed_distance - robot.radius,
        robot_parameter
    };
}

ClosestPoints closestPoints(
    const Capsule& robot,
    const ObstacleGeometry& obstacle
)
{
    assert(isCapsuleValid(robot));
    assert(isObstacleGeometryValid(obstacle));
    switch (obstacle.type) {
        case GeometryType::Sphere:
            return closestPoints(robot, obstacleSphere(obstacle));
        case GeometryType::Capsule:
            return closestPoints(robot, obstacleCapsule(obstacle));
        case GeometryType::Box:
            return closestPoints(robot, obstacleBox(obstacle));
        case GeometryType::Plane:
            return closestPoints(robot, obstaclePlane(obstacle));
    }
    throw std::invalid_argument("Unsupported obstacle geometry type.");
}

ClosestPoints closestPoints(
    const Sphere& robot,
    const Sphere& obstacle
)
{
    assert(isSphereValid(robot));
    assert(isSphereValid(obstacle));
    return closestPoints(
        Capsule{robot.center, robot.center, robot.radius},
        obstacle
    );
}

ClosestPoints closestPoints(
    const Sphere& robot,
    const Capsule& obstacle
)
{
    assert(isSphereValid(robot));
    assert(isCapsuleValid(obstacle));
    return closestPoints(
        Capsule{robot.center, robot.center, robot.radius},
        obstacle
    );
}

ClosestPoints closestPoints(
    const Sphere& robot,
    const Box& obstacle
)
{
    assert(isSphereValid(robot));
    assert(isBoxValid(obstacle));
    return closestPoints(
        Capsule{robot.center, robot.center, robot.radius},
        obstacle
    );
}

ClosestPoints closestPoints(
    const Sphere& robot,
    const Plane& obstacle
)
{
    assert(isSphereValid(robot));
    assert(isPlaneValid(obstacle));
    return closestPoints(
        Capsule{robot.center, robot.center, robot.radius},
        obstacle
    );
}

ClosestPoints closestPoints(
    const Sphere& robot,
    const ObstacleGeometry& obstacle
)
{
    assert(isSphereValid(robot));
    assert(isObstacleGeometryValid(obstacle));
    switch (obstacle.type) {
        case GeometryType::Sphere:
            return closestPoints(robot, obstacleSphere(obstacle));
        case GeometryType::Capsule:
            return closestPoints(robot, obstacleCapsule(obstacle));
        case GeometryType::Box:
            return closestPoints(robot, obstacleBox(obstacle));
        case GeometryType::Plane:
            return closestPoints(robot, obstaclePlane(obstacle));
    }
    throw std::invalid_argument("Unsupported obstacle geometry type.");
}

SphereDistanceDerivatives evaluateSphereDistanceDerivatives(
    const Sphere& robot,
    const ObstacleGeometry& obstacle
)
{
    validateSphere(robot);
    validateObstacleGeometry(obstacle);

    SphereDistanceDerivatives result;
    if (obstacle.type == GeometryType::Sphere) {
        const Sphere obstacle_sphere = obstacleSphere(obstacle);
        result.obstacle_point = obstacle_sphere.center;
        result.residual = robot.center - obstacle_sphere.center;
        result.squared_distance = result.residual.squaredNorm();
        result.centerline_distance = std::sqrt(result.squared_distance);
        result.obstacle_radius = obstacle_sphere.radius;
        result.clearance = result.centerline_distance
            - robot.radius
            - result.obstacle_radius;
        result.gradient_wrt_center = 2.0 * result.residual;
        result.hessian_wrt_center = 2.0 * Eigen::Matrix3d::Identity();
        result.uses_squared_distance = true;
        return result;
    }

    if (obstacle.type == GeometryType::Capsule) {
        const Capsule obstacle_capsule = obstacleCapsule(obstacle);
        const Eigen::Vector3d direction =
            obstacle_capsule.second_endpoint
            - obstacle_capsule.first_endpoint;
        const double direction_squared = direction.squaredNorm();
        const double raw_parameter = direction_squared <= kSquaredLengthTolerance
            ? 0.0
            : (robot.center - obstacle_capsule.first_endpoint).dot(direction)
                / direction_squared;
        const double parameter = std::clamp(raw_parameter, 0.0, 1.0);
        result.obstacle_point = obstacle_capsule.first_endpoint
            + parameter * direction;
        result.residual = robot.center - result.obstacle_point;
        result.squared_distance = result.residual.squaredNorm();
        result.centerline_distance = std::sqrt(result.squared_distance);
        result.obstacle_radius = obstacle_capsule.radius;
        result.clearance = result.centerline_distance
            - robot.radius
            - result.obstacle_radius;
        result.gradient_wrt_center = 2.0 * result.residual;
        if (
            direction_squared > kSquaredLengthTolerance &&
            parameter > 0.0 &&
            parameter < 1.0
        ) {
            const Eigen::Vector3d axis = direction / std::sqrt(direction_squared);
            result.hessian_wrt_center = 2.0 * (
                Eigen::Matrix3d::Identity() - axis * axis.transpose()
            );
        } else {
            result.hessian_wrt_center =
                2.0 * Eigen::Matrix3d::Identity();
        }
        result.uses_squared_distance = true;
        return result;
    }

    const ClosestPoints closest = closestPoints(robot, obstacle);
    result.obstacle_point = closest.obstacle_point;
    result.residual = robot.center - closest.obstacle_point;
    result.clearance = closest.clearance;
    result.gradient_wrt_center = closest.normal;
    result.hessian_wrt_center = Eigen::Matrix3d::Zero();

    if (obstacle.type == GeometryType::Box) {
        const Box box = obstacleBox(obstacle);
        const Eigen::Vector3d local_center =
            box.orientation.transpose() * (robot.center - box.center);
        const bool outside = (
            (local_center.array().abs() > box.half_extents.array())
        ).any();
        if (outside) {
            Eigen::Matrix3d local_hessian = Eigen::Matrix3d::Zero();
            for (Eigen::Index axis = 0; axis < 3; ++axis) {
                if (std::abs(local_center(axis)) > box.half_extents(axis)) {
                    local_hessian(axis, axis) = 2.0;
                }
            }
            result.squared_distance = result.residual.squaredNorm();
            result.centerline_distance = std::sqrt(result.squared_distance);
            result.gradient_wrt_center = 2.0 * result.residual;
            result.hessian_wrt_center =
                box.orientation * local_hessian * box.orientation.transpose();
            result.uses_squared_distance = true;
            return result;
        }
    }

    // Box interiors and planes retain the signed clearance branch.  In
    // particular, squaring a plane distance would make the opposite side
    // appear safe and permit the sphere to pass through the wall.
    result.squared_distance = 0.0;
    result.centerline_distance = result.clearance + robot.radius;
    result.uses_squared_distance = false;
    return result;
}

}  // namespace math::collision
