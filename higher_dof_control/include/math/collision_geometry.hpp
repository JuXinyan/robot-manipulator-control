#pragma once

#include <Eigen/Core>

namespace math::collision {

struct Capsule {
    Eigen::Vector3d first_endpoint;
    Eigen::Vector3d second_endpoint;
    double radius = 0.0;
};

struct CapsuleClosestPoints {
    Eigen::Vector3d first_point;
    Eigen::Vector3d second_point;
    double first_parameter = 0.0;
    double second_parameter = 0.0;
    double centerline_distance = 0.0;
    double clearance = 0.0;
};

bool passesBoundingSphereBroadPhase(
    const Capsule& first,
    const Capsule& second,
    double threshold
);

CapsuleClosestPoints closestPoints(
    const Capsule& first,
    const Capsule& second
);

}  // namespace math::collision
