#include "math/collision_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

void validateCapsule(
    const math::collision::Capsule& capsule
)
{
    if (
        !capsule.first_endpoint.allFinite() ||
        !capsule.second_endpoint.allFinite() ||
        !std::isfinite(capsule.radius) ||
        capsule.radius < 0.0
    ) {
        throw std::invalid_argument(
            "Capsule geometry must contain finite endpoints and a non-negative radius."
        );
    }
}

}  // namespace

namespace math::collision {

bool passesBoundingSphereBroadPhase(
    const Capsule& first,
    const Capsule& second,
    const double threshold
)
{
    validateCapsule(first);
    validateCapsule(second);
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw std::invalid_argument(
            "The broad-phase threshold must be finite and non-negative."
        );
    }

    const Eigen::Vector3d first_center =
        0.5 * (first.first_endpoint + first.second_endpoint);
    const Eigen::Vector3d second_center =
        0.5 * (second.first_endpoint + second.second_endpoint);
    const double first_bounding_radius =
        0.5 * (first.second_endpoint - first.first_endpoint).norm()
        + first.radius;
    const double second_bounding_radius =
        0.5 * (second.second_endpoint - second.first_endpoint).norm()
        + second.radius;

    const double bounding_sphere_clearance =
        (first_center - second_center).norm()
        - first_bounding_radius
        - second_bounding_radius;
    return bounding_sphere_clearance <= threshold;
}

CapsuleClosestPoints closestPoints(
    const Capsule& first,
    const Capsule& second
)
{
    validateCapsule(first);
    validateCapsule(second);

    constexpr double segment_tolerance = 1e-12;

    const Eigen::Vector3d first_direction =
        first.second_endpoint - first.first_endpoint;
    const Eigen::Vector3d second_direction =
        second.second_endpoint - second.first_endpoint;
    const Eigen::Vector3d start_difference =
        first.first_endpoint - second.first_endpoint;

    const double first_length_squared = first_direction.squaredNorm();
    const double second_length_squared = second_direction.squaredNorm();
    const double second_projection = second_direction.dot(start_difference);

    double first_parameter = 0.0;
    double second_parameter = 0.0;

    if (
        first_length_squared <= segment_tolerance &&
        second_length_squared <= segment_tolerance
    ) {
        first_parameter = 0.0;
        second_parameter = 0.0;
    } else if (first_length_squared <= segment_tolerance) {
        first_parameter = 0.0;
        second_parameter = std::clamp(
            second_projection / second_length_squared,
            0.0,
            1.0
        );
    } else {
        const double first_projection =
            first_direction.dot(start_difference);
        if (second_length_squared <= segment_tolerance) {
            second_parameter = 0.0;
            first_parameter = std::clamp(
                -first_projection / first_length_squared,
                0.0,
                1.0
            );
        } else {
            const double direction_dot =
                first_direction.dot(second_direction);
            const double denominator =
                first_length_squared * second_length_squared
                - direction_dot * direction_dot;

            if (denominator > segment_tolerance) {
                first_parameter = std::clamp(
                    (
                        direction_dot * second_projection
                        - first_projection * second_length_squared
                    ) / denominator,
                    0.0,
                    1.0
                );
            }

            second_parameter =
                (direction_dot * first_parameter + second_projection)
                / second_length_squared;

            if (second_parameter < 0.0) {
                second_parameter = 0.0;
                first_parameter = std::clamp(
                    -first_projection / first_length_squared,
                    0.0,
                    1.0
                );
            } else if (second_parameter > 1.0) {
                second_parameter = 1.0;
                first_parameter = std::clamp(
                    (direction_dot - first_projection)
                        / first_length_squared,
                    0.0,
                    1.0
                );
            }
        }
    }

    CapsuleClosestPoints result;
    result.first_parameter = first_parameter;
    result.second_parameter = second_parameter;
    result.first_point = first.first_endpoint
        + first_parameter * first_direction;
    result.second_point = second.first_endpoint
        + second_parameter * second_direction;
    result.centerline_distance =
        (result.first_point - result.second_point).norm();
    result.clearance = result.centerline_distance
        - first.radius
        - second.radius;
    return result;
}

}  // namespace math::collision
