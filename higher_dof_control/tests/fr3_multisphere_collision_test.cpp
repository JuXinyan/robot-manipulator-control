#include <array>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <iostream>
#include <stdexcept>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "fr3/fr3_mujoco.hpp"
#include "math/collision_geometry.hpp"

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::filesystem::path modelPath()
{
    for (const std::filesystem::path path : {
        std::filesystem::path("models/franka_fr3/obstacle_scene.xml"),
        std::filesystem::path(
            "higher_dof_control/models/franka_fr3/obstacle_scene.xml"
        )
    }) {
        if (std::filesystem::exists(path)) {
            return path;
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
        model = mj_loadXML(
            modelPath().string().c_str(), nullptr, error, sizeof(error)
        );
        require(model != nullptr, error);
        data = mj_makeData(model);
        require(data != nullptr, "Failed to allocate MuJoCo data.");
        if (model->nkey > 0) {
            mj_resetDataKeyframe(model, data, 0);
        }
        mj_forward(model, data);

        fr3::Fr3Mujoco robot(model, data);
        const std::array<double, fr3::Fr3Mujoco::kDof> radii = {
            0.09, 0.09, 0.08, 0.08, 0.075, 0.07, 0.06
        };
        const auto spheres = robot.linkCollisionSpheres(radii);

        for (int configuration_index = 0; configuration_index < 12;
             ++configuration_index) {
            fr3::JointVector q = robot.q();
            for (Eigen::Index joint = 0; joint < q.size(); ++joint) {
                q(joint) += 0.07 * std::sin(
                    0.31 * static_cast<double>(configuration_index + 1)
                    * static_cast<double>(joint + 1)
                );
            }
            const auto endpoints = robot.linkCapsuleEndpoints(q);
            const auto kinematics = robot.evaluateKinematics(
                q, fr3::JointVector::Zero(fr3::Fr3Mujoco::kDof)
            );
            for (std::size_t link = 0; link < fr3::Fr3Mujoco::kDof; ++link) {
                const auto sphere_kinematics =
                    robot.evaluateLinkCollisionSphereKinematics(
                        link, spheres[link], kinematics
                    );
                for (int sample = 0; sample <= 200; ++sample) {
                    const double parameter = sample / 200.0;
                    const Eigen::Vector3d point =
                        (1.0 - parameter) * endpoints[link].first
                        + parameter * endpoints[link].second;
                    double best = std::numeric_limits<double>::infinity();
                    for (const auto& sphere : sphere_kinematics) {
                        best = std::min(
                            best,
                            (point - sphere.center).norm()
                                - sphere.sphere.radius
                        );
                    }
                    require(
                        best <= 1e-9,
                        "Multi-sphere union does not cover the capsule."
                    );
                }
            }
        }

        math::collision::Plane plane;
        plane.point.setZero();
        plane.normal = Eigen::Vector3d::UnitZ();
        const auto above = math::collision::closestPoints(
            math::collision::Sphere{Eigen::Vector3d(0.0, 0.0, 0.1), 0.01},
            plane
        );
        const auto below = math::collision::closestPoints(
            math::collision::Sphere{Eigen::Vector3d(0.0, 0.0, -0.1), 0.01},
            plane
        );
        require(above.clearance > 0.0, "Plane positive-side clearance invalid.");
        require(below.clearance < 0.0, "Plane signed clearance was lost.");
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
    std::cout << "fr3_multisphere_collision_test passed\n";
    return 0;
}
