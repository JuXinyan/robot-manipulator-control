#pragma once

#include <limits>
#include <string_view>

#include <Eigen/Core>

namespace math::collision {

enum class GeometryType {
    Sphere,
    Capsule,
    Box,
    Plane
};

struct Capsule {
    Eigen::Vector3d first_endpoint;
    Eigen::Vector3d second_endpoint;
    double radius = 0.0;
};

struct Sphere {
    Eigen::Vector3d center;
    double radius = 0.0;
};

struct Box {
    Eigen::Vector3d center;
    Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d half_extents = Eigen::Vector3d::Zero();
};

struct Plane {
    Eigen::Vector3d point;
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
};

struct ObstacleGeometry {
    GeometryType type = GeometryType::Sphere;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d size = Eigen::Vector3d::Zero();
};

struct ClosestPoints {
    // Robot and obstacle witness points. Capsule/sphere witnesses lie on
    // their medial geometry; clearance accounts for their swept radii.
    Eigen::Vector3d robot_point;
    Eigen::Vector3d obstacle_point;
    // Separating direction pointing away from the obstacle.
    Eigen::Vector3d normal;
    double clearance = 0.0;
    // Unclamped parameter of the robot segment witness when the narrow phase
    // can provide it.  A NaN means that only the selected bounded witness is
    // available; callers may then derive a conservative feature margin.
    double robot_parameter = std::numeric_limits<double>::quiet_NaN();
};

// Differential information for the point-to-obstacle squared distance used
// by the collision-sphere HOCBF.  For spherical/capsule obstacles,
// squared_distance is the squared distance to the obstacle medial geometry
// and hessian_wrt_center is its feature-local Hessian.  Box interiors and
// planes deliberately use the signed-distance branch instead; squaring those
// distances would make the unsafe side appear safe again.
struct SphereDistanceDerivatives {
    Eigen::Vector3d obstacle_point = Eigen::Vector3d::Zero();
    Eigen::Vector3d residual = Eigen::Vector3d::Zero();
    Eigen::Vector3d gradient_wrt_center = Eigen::Vector3d::Zero();
    Eigen::Matrix3d hessian_wrt_center = Eigen::Matrix3d::Zero();
    double squared_distance = 0.0;
    double centerline_distance = 0.0;
    double obstacle_radius = 0.0;
    double clearance = 0.0;
    bool uses_squared_distance = false;
};

void validateCapsule(const Capsule& capsule);
void validateSphere(const Sphere& sphere);
void validateOrientation(const Eigen::Matrix3d& orientation);
void validateBox(const Box& box);
void validatePlane(const Plane& plane);
void validateObstacleGeometry(const ObstacleGeometry& obstacle);

std::string_view geometryTypeName(GeometryType type);

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Capsule& obstacle,
    double threshold
);

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Sphere& obstacle,
    double threshold
);

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Box& obstacle,
    double threshold
);

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const Plane& obstacle,
    double threshold
);

bool passesBoundingSphereBroadPhase(
    const Capsule& robot,
    const ObstacleGeometry& obstacle,
    double threshold
);

ClosestPoints closestPoints(
    const Capsule& robot,
    const Capsule& obstacle
);

ClosestPoints closestPoints(
    const Capsule& robot,
    const Sphere& obstacle
);

ClosestPoints closestPoints(
    const Capsule& robot,
    const Box& obstacle
);

ClosestPoints closestPoints(
    const Capsule& robot,
    const Plane& obstacle
);

ClosestPoints closestPoints(
    const Capsule& robot,
    const ObstacleGeometry& obstacle
);

ClosestPoints closestPoints(
    const Sphere& robot,
    const Sphere& obstacle
);

ClosestPoints closestPoints(
    const Sphere& robot,
    const Capsule& obstacle
);

ClosestPoints closestPoints(
    const Sphere& robot,
    const Box& obstacle
);

ClosestPoints closestPoints(
    const Sphere& robot,
    const Plane& obstacle
);

ClosestPoints closestPoints(
    const Sphere& robot,
    const ObstacleGeometry& obstacle
);

SphereDistanceDerivatives evaluateSphereDistanceDerivatives(
    const Sphere& robot,
    const ObstacleGeometry& obstacle
);

}  // namespace math::collision
