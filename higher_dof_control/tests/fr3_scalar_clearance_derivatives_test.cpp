#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "fr3/fr3_mujoco.hpp"
#include "math/collision_geometry.hpp"

namespace {

using ClearanceGradient = Eigen::Matrix<
    double,
    1,
    fr3::Fr3Mujoco::kDof
>;

constexpr double kLinkRadius = 0.01;

void require(const bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool nearAbsRel(
    const double actual,
    const double expected,
    const double absolute_tolerance,
    const double relative_tolerance
)
{
    return std::abs(actual - expected)
        <= absolute_tolerance
            + relative_tolerance * std::max(
                std::abs(actual),
                std::abs(expected)
            );
}

math::collision::Capsule linkCapsule(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const fr3::JointVector& joint_position
)
{
    const auto endpoints = robot.linkCapsuleEndpoints(joint_position)[
        link_index
    ];
    return {
        endpoints.first,
        endpoints.second,
        kLinkRadius
    };
}

math::collision::ClosestPoints directClosestPoints(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const math::collision::ObstacleGeometry& obstacle,
    const fr3::JointVector& joint_position
)
{
    return math::collision::closestPoints(
        linkCapsule(robot, link_index, joint_position),
        obstacle
    );
}

double directClearance(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const math::collision::ObstacleGeometry& obstacle,
    const fr3::JointVector& joint_position
)
{
    return directClosestPoints(
        robot,
        link_index,
        obstacle,
        joint_position
    ).clearance;
}

ClearanceGradient directCenteredGradient(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const math::collision::ObstacleGeometry& obstacle,
    const fr3::JointVector& joint_position,
    const double step
)
{
    ClearanceGradient gradient = ClearanceGradient::Zero();
    for (std::size_t joint_index = 0;
         joint_index < fr3::Fr3Mujoco::kDof;
         ++joint_index) {
        const Eigen::Index index = static_cast<Eigen::Index>(joint_index);
        fr3::JointVector plus = joint_position;
        fr3::JointVector minus = joint_position;
        plus(index) += step;
        minus(index) -= step;
        gradient(static_cast<Eigen::Index>(joint_index)) = (
            directClearance(robot, link_index, obstacle, plus)
            - directClearance(robot, link_index, obstacle, minus)
        ) / (2.0 * step);
    }
    return gradient;
}

double directDirectionalDrift(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const math::collision::ObstacleGeometry& obstacle,
    const fr3::JointVector& joint_position,
    const fr3::JointVector& joint_velocity,
    const double maximum_joint_perturbation
)
{
    const double velocity_norm = joint_velocity.cwiseAbs().maxCoeff();
    if (velocity_norm <= 1e-10) {
        return 0.0;
    }
    const double time_step = maximum_joint_perturbation / velocity_norm;
    const fr3::JointVector perturbation = time_step * joint_velocity;
    return (
        directClearance(
            robot,
            link_index,
            obstacle,
            joint_position + perturbation
        )
        - 2.0 * directClearance(
            robot,
            link_index,
            obstacle,
            joint_position
        )
        + directClearance(
            robot,
            link_index,
            obstacle,
            joint_position - perturbation
        )
    ) / (time_step * time_step);
}

math::collision::ObstacleGeometry makeSmoothCapsuleObstacle(
    const fr3::Fr3Mujoco& robot,
    const std::size_t link_index,
    const fr3::JointVector& joint_position
)
{
    const auto endpoints = robot.linkCapsuleEndpoints(joint_position)[
        link_index
    ];
    const Eigen::Vector3d direction =
        endpoints.second - endpoints.first;
    require(direction.norm() > 1e-8, "Smooth test link segment is degenerate.");
    const Eigen::Vector3d axis = direction.normalized();
    const Eigen::Vector3d transverse = axis.unitOrthogonal();
    const Eigen::Vector3d obstacle_axis =
        axis.cross(transverse).normalized();

    Eigen::Matrix3d orientation;
    orientation.col(0) = axis;
    orientation.col(1) = transverse;
    orientation.col(2) = obstacle_axis;

    math::collision::ObstacleGeometry obstacle;
    obstacle.type = math::collision::GeometryType::Capsule;
    obstacle.position = 0.5 * (endpoints.first + endpoints.second)
        + 0.12 * transverse;
    obstacle.orientation = orientation;
    obstacle.size << 0.012, 0.035, 0.0;
    return obstacle;
}

math::collision::ObstacleGeometry makePointObstacle(
    const Eigen::Vector3d& center
)
{
    math::collision::ObstacleGeometry obstacle;
    obstacle.type = math::collision::GeometryType::Capsule;
    obstacle.position = center;
    obstacle.orientation = Eigen::Matrix3d::Identity();
    obstacle.size << 0.005, 0.0, 0.0;
    return obstacle;
}

struct TransitionCandidate {
    std::size_t link_index = 0;
    std::size_t joint_index = 0;
    bool crossing_first_endpoint = true;
    fr3::JointVector endpoint_configuration;
    fr3::JointVector interior_configuration;
    math::collision::ObstacleGeometry obstacle;
};

std::optional<TransitionCandidate> findEndpointInteriorTransition(
    const fr3::Fr3Mujoco& robot,
    const fr3::JointVector& nominal_configuration
)
{
    constexpr std::array<double, 5> spans = {
        0.02, 0.05, 0.1, 0.25, 0.5
    };
    constexpr std::array<double, 7> longitudinal_offsets = {
        -0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08
    };

    for (std::size_t link_index = 0;
         link_index < fr3::Fr3Mujoco::kDof;
         ++link_index) {
        const auto endpoints = robot.linkCapsuleEndpoints(
            nominal_configuration
        )[link_index];
        const Eigen::Vector3d segment =
            endpoints.second - endpoints.first;
        if (segment.norm() <= 1e-8) {
            continue;
        }
        const Eigen::Vector3d axis = segment.normalized();
        const Eigen::Vector3d transverse = axis.unitOrthogonal();

        for (const bool anchor_first : {true, false}) {
            const Eigen::Vector3d anchor = anchor_first
                ? endpoints.first
                : endpoints.second;
            for (const double longitudinal_offset : longitudinal_offsets) {
                const math::collision::ObstacleGeometry obstacle =
                    makePointObstacle(
                        anchor
                        + longitudinal_offset * axis
                        + 0.04 * transverse
                    );
                for (std::size_t joint_index = 0;
                     joint_index < fr3::Fr3Mujoco::kDof;
                     ++joint_index) {
                    for (const double span : spans) {
                        fr3::JointVector left = nominal_configuration;
                        fr3::JointVector right = nominal_configuration;
                        const Eigen::Index index =
                            static_cast<Eigen::Index>(joint_index);
                        left(index) -= span;
                        right(index) += span;
                        const double left_parameter =
                            directClosestPoints(
                                robot,
                                link_index,
                                obstacle,
                                left
                            ).robot_parameter;
                        const double right_parameter =
                            directClosestPoints(
                                robot,
                                link_index,
                                obstacle,
                                right
                            ).robot_parameter;
                        if (!std::isfinite(left_parameter)
                            || !std::isfinite(right_parameter)) {
                            continue;
                        }

                        const bool left_first_endpoint =
                            left_parameter < -1e-3;
                        const bool right_first_endpoint =
                            right_parameter < -1e-3;
                        const bool left_first_interior =
                            left_parameter > 1e-3
                            && left_parameter < 0.999;
                        const bool right_first_interior =
                            right_parameter > 1e-3
                            && right_parameter < 0.999;
                        if (
                            (left_first_endpoint && right_first_interior)
                            || (right_first_endpoint && left_first_interior)
                        ) {
                            const bool endpoint_is_left =
                                left_first_endpoint;
                            return TransitionCandidate{
                                link_index,
                                joint_index,
                                true,
                                endpoint_is_left ? left : right,
                                endpoint_is_left ? right : left,
                                obstacle
                            };
                        }

                        const bool left_second_endpoint =
                            left_parameter > 1.001;
                        const bool right_second_endpoint =
                            right_parameter > 1.001;
                        const bool left_second_interior =
                            left_parameter > 0.001
                            && left_parameter < 0.999;
                        const bool right_second_interior =
                            right_parameter > 0.001
                            && right_parameter < 0.999;
                        if (
                            (left_second_endpoint && right_second_interior)
                            || (right_second_endpoint && left_second_interior)
                        ) {
                            const bool endpoint_is_left =
                                left_second_endpoint;
                            return TransitionCandidate{
                                link_index,
                                joint_index,
                                false,
                                endpoint_is_left ? left : right,
                                endpoint_is_left ? right : left,
                                obstacle
                            };
                        }
                    }
                }
            }
        }
    }
    return std::nullopt;
}

fr3::JointVector transitionConfiguration(
    const fr3::Fr3Mujoco& robot,
    const TransitionCandidate& candidate
)
{
    fr3::JointVector endpoint = candidate.endpoint_configuration;
    fr3::JointVector interior = candidate.interior_configuration;
    const Eigen::Index index = static_cast<Eigen::Index>(
        candidate.joint_index
    );
    const double target = candidate.crossing_first_endpoint ? 0.0 : 1.0;
    double endpoint_value = directClosestPoints(
        robot,
        candidate.link_index,
        candidate.obstacle,
        endpoint
    ).robot_parameter - target;
    double interior_value = directClosestPoints(
        robot,
        candidate.link_index,
        candidate.obstacle,
        interior
    ).robot_parameter - target;
    require(
        (endpoint_value < 0.0 && interior_value > 0.0)
            || (endpoint_value > 0.0 && interior_value < 0.0),
        "Transition bracket lost its endpoint/interior sign change."
    );

    for (int iteration = 0; iteration < 60; ++iteration) {
        fr3::JointVector midpoint = 0.5 * (endpoint + interior);
        const double midpoint_value = directClosestPoints(
            robot,
            candidate.link_index,
            candidate.obstacle,
            midpoint
        ).robot_parameter - target;
        if (!std::isfinite(midpoint_value)) {
            throw std::runtime_error(
                "Endpoint/interior transition search became non-finite."
            );
        }
        if (std::abs(midpoint_value) <= 1e-12) {
            return midpoint;
        }
        if ((endpoint_value < 0.0) == (midpoint_value < 0.0)) {
            endpoint = midpoint;
            endpoint_value = midpoint_value;
        } else {
            interior = midpoint;
            interior_value = midpoint_value;
        }
    }
    return 0.5 * (endpoint + interior);
}

void checkSmoothCase(
    fr3::Fr3Mujoco& robot,
    const fr3::JointVector& nominal_configuration
)
{
    constexpr std::size_t link_index = 3;
    const auto obstacle = makeSmoothCapsuleObstacle(
        robot,
        link_index,
        nominal_configuration
    );
    const auto base_points = directClosestPoints(
        robot,
        link_index,
        obstacle,
        nominal_configuration
    );
    require(
        base_points.robot_parameter > 0.1
            && base_points.robot_parameter < 0.9,
        "Smooth capsule-capsule witness is not interior."
    );

    fr3::JointVector joint_velocity(fr3::Fr3Mujoco::kDof);
    joint_velocity << 0.13, -0.08, 0.17, -0.11, 0.09, -0.06, 0.04;
    const auto result = robot.evaluateLinkClearanceDerivatives(
        link_index,
        kLinkRadius,
        obstacle,
        nominal_configuration,
        joint_velocity
    );
    const double direct_base_clearance = directClearance(
        robot,
        link_index,
        obstacle,
        nominal_configuration
    );
    require(
        nearAbsRel(result.clearance, direct_base_clearance, 1e-12, 0.0),
        "Smooth scalar clearance disagrees with the direct evaluator."
    );

    const ClearanceGradient reference_gradient = directCenteredGradient(
        robot,
        link_index,
        obstacle,
        nominal_configuration,
        1e-6
    );
    for (Eigen::Index index = 0; index < reference_gradient.size(); ++index) {
        require(
            nearAbsRel(
                result.gradient(index),
                reference_gradient(index),
                2e-4,
                1e-2
            ),
            "Smooth gradient disagrees with the independent centered reference."
        );
    }

    const double reference_rate =
        (reference_gradient * joint_velocity)(0, 0);
    require(
        nearAbsRel(result.clearance_rate, reference_rate, 1e-6, 1e-2),
        "Smooth clearance rate disagrees with the independent reference."
    );

    const double reference_drift = directDirectionalDrift(
        robot,
        link_index,
        obstacle,
        nominal_configuration,
        joint_velocity,
        5e-5
    );
    require(
        nearAbsRel(result.directional_drift, reference_drift, 2e-3, 2e-2),
        "Smooth directional drift disagrees with the independent reference."
    );
    require(
        result.gradient_converged && result.directional_drift_converged,
        "Smooth capsule-capsule finite differences did not converge."
    );

    const ClearanceGradient coarse_gradient = directCenteredGradient(
        robot,
        link_index,
        obstacle,
        nominal_configuration,
        1e-5
    );
    const ClearanceGradient fine_gradient = directCenteredGradient(
        robot,
        link_index,
        obstacle,
        nominal_configuration,
        5e-6
    );
    for (Eigen::Index index = 0; index < fine_gradient.size(); ++index) {
        require(
            nearAbsRel(
                coarse_gradient(index),
                fine_gradient(index),
                5e-6,
                1e-2
            ),
            "Smooth coarse/fine gradient steps did not converge."
        );
    }
    const double coarse_drift = directDirectionalDrift(
        robot,
        link_index,
        obstacle,
        nominal_configuration,
        joint_velocity,
        1e-4
    );
    require(
        nearAbsRel(
            coarse_drift,
            result.directional_drift,
            1e-3,
            2e-2
        ),
        "Smooth coarse/fine directional drift steps did not converge."
    );
}

void checkZeroVelocityCase(
    fr3::Fr3Mujoco& robot,
    const fr3::JointVector& nominal_configuration
)
{
    constexpr std::size_t link_index = 3;
    const auto obstacle = makeSmoothCapsuleObstacle(
        robot,
        link_index,
        nominal_configuration
    );
    const fr3::JointVector zero_velocity =
        fr3::JointVector::Zero(fr3::Fr3Mujoco::kDof);
    const auto zero_result = robot.evaluateLinkClearanceDerivatives(
        link_index,
        kLinkRadius,
        obstacle,
        nominal_configuration,
        zero_velocity
    );
    require(
        std::abs(zero_result.clearance_rate) <= 1e-14,
        "Zero velocity did not produce a zero clearance rate."
    );
    require(
        zero_result.directional_drift == 0.0
            && zero_result.directional_drift_converged,
        "Zero velocity did not suppress directional drift."
    );

    const fr3::JointVector near_zero_velocity =
        fr3::JointVector::Constant(fr3::Fr3Mujoco::kDof, 1e-11);
    const auto near_zero_result = robot.evaluateLinkClearanceDerivatives(
        link_index,
        kLinkRadius,
        obstacle,
        nominal_configuration,
        near_zero_velocity
    );
    require(
        std::abs(near_zero_result.clearance_rate) <= 1e-10,
        "Near-zero velocity did not produce a near-zero clearance rate."
    );
    require(
        near_zero_result.directional_drift == 0.0
            && near_zero_result.directional_drift_converged,
        "Near-zero velocity did not suppress directional drift."
    );
}

void checkEndpointInteriorTransition(
    fr3::Fr3Mujoco& robot,
    const fr3::JointVector& nominal_configuration
)
{
    const std::optional<TransitionCandidate> candidate =
        findEndpointInteriorTransition(robot, nominal_configuration);
    require(
        candidate.has_value(),
        "Could not construct a stable endpoint/interior transition bracket."
    );

    const fr3::JointVector transition = transitionConfiguration(
        robot,
        *candidate
    );
    const auto transition_points = directClosestPoints(
        robot,
        candidate->link_index,
        candidate->obstacle,
        transition
    );
    const double target = candidate->crossing_first_endpoint ? 0.0 : 1.0;
    require(
        std::isfinite(transition_points.robot_parameter)
            && std::abs(transition_points.robot_parameter - target) < 1e-6,
        "Transition bisection did not reach the endpoint/interior boundary."
    );

    fr3::JointVector joint_velocity =
        fr3::JointVector::Zero(fr3::Fr3Mujoco::kDof);
    joint_velocity(static_cast<Eigen::Index>(candidate->joint_index)) = 0.35;
    const auto result = robot.evaluateLinkClearanceDerivatives(
        candidate->link_index,
        kLinkRadius,
        candidate->obstacle,
        transition,
        joint_velocity
    );
    require(
        std::isfinite(result.clearance)
            && result.gradient.allFinite()
            && std::isfinite(result.clearance_rate)
            && std::isfinite(result.directional_drift),
        "Transition scalar derivative output is non-finite."
    );

    const double direct_base_clearance = directClearance(
        robot,
        candidate->link_index,
        candidate->obstacle,
        transition
    );
    require(
        nearAbsRel(result.clearance, direct_base_clearance, 1e-12, 0.0),
        "Transition scalar clearance disagrees with the direct evaluator."
    );

    // Re-evaluate every fine centered sample independently through the
    // public endpoint path.  This checks the returned fine stencil without
    // imposing a classical derivative-convergence requirement at the kink.
    const ClearanceGradient fine_gradient = directCenteredGradient(
        robot,
        candidate->link_index,
        candidate->obstacle,
        transition,
        5e-6
    );
    for (std::size_t joint_index = 0;
         joint_index < fr3::Fr3Mujoco::kDof;
         ++joint_index) {
        const Eigen::Index index = static_cast<Eigen::Index>(joint_index);
        fr3::JointVector plus = transition;
        fr3::JointVector minus = transition;
        plus(index) += 5e-6;
        minus(index) -= 5e-6;
        const auto plus_points = directClosestPoints(
            robot,
            candidate->link_index,
            candidate->obstacle,
            plus
        );
        const auto minus_points = directClosestPoints(
            robot,
            candidate->link_index,
            candidate->obstacle,
            minus
        );
        require(
            std::isfinite(plus_points.clearance)
                && std::isfinite(minus_points.clearance),
            "Transition fine stencil clearance is non-finite."
        );
        require(
            nearAbsRel(
                result.gradient(index),
                fine_gradient(index),
                5e-7,
                1e-5
            ),
            "Transition returned gradient does not match its fine scalar stencil."
        );
    }

    const double fine_drift = directDirectionalDrift(
        robot,
        candidate->link_index,
        candidate->obstacle,
        transition,
        joint_velocity,
        5e-5
    );
    require(
        nearAbsRel(result.directional_drift, fine_drift, 5e-6, 1e-5),
        "Transition returned drift does not match its fine scalar stencil."
    );
}

std::filesystem::path modelPath()
{
    const std::array<std::filesystem::path, 2> candidates = {
        std::filesystem::path("models/franka_fr3/obstacle_scene.xml"),
        std::filesystem::path(
            "higher_dof_control/models/franka_fr3/obstacle_scene.xml"
        )
    };
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("Cannot locate obstacle_scene.xml.");
}

}  // namespace

int main()
{
    mjModel* model = nullptr;
    mjData* data = nullptr;
    try {
        char error[1000] = {};
        const std::filesystem::path path = modelPath();
        model = mj_loadXML(
            path.string().c_str(),
            nullptr,
            error,
            static_cast<int>(sizeof(error))
        );
        if (model == nullptr) {
            throw std::runtime_error(
                std::string("Failed to load model: ") + error
            );
        }
        data = mj_makeData(model);
        if (data == nullptr) {
            throw std::runtime_error("Failed to allocate MuJoCo data.");
        }
        if (model->nkey > 0) {
            mj_resetDataKeyframe(model, data, 0);
        }
        mj_forward(model, data);

        fr3::Fr3Mujoco robot(model, data);
        const fr3::JointVector nominal_configuration = robot.q();
        require(
            nominal_configuration.size()
                == static_cast<Eigen::Index>(fr3::Fr3Mujoco::kDof),
            "Unexpected FR3 joint dimension in test fixture."
        );

        checkSmoothCase(robot, nominal_configuration);
        checkZeroVelocityCase(robot, nominal_configuration);
        checkEndpointInteriorTransition(robot, nominal_configuration);
    } catch (const std::exception& exception) {
        if (data != nullptr) {
            mj_deleteData(data);
        }
        if (model != nullptr) {
            mj_deleteModel(model);
        }
        std::cerr << exception.what() << '\n';
        return 1;
    }

    mj_deleteData(data);
    mj_deleteModel(model);
    std::cout << "fr3_scalar_clearance_derivatives_test passed\n";
    return 0;
}
