#include <iostream>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "fr3/fr3_mujoco.hpp"
#include "fr3/fr3_types.hpp"

// MuJoCo data structures
mjModel* m = NULL;                  // MuJoCo model
mjData* d = NULL;                   // MuJoCo data
mjvCamera cam;                      // abstract camera
mjvOption opt;                      // visualization options
mjvScene scn;                       // abstract scene
mjvFigure fig;
mjrContext con;                     // custom GPU context


int main(int argc, const char** argv) {

    // ======================= Model & Data ===================
    char error[1000];
    m = mj_loadXML("models/franka_fr3/scene_torque.xml", nullptr, error, 1000);
    if (!m) {
        std::cerr << "Failed to load model: " << error << std::endl;
        return EXIT_FAILURE;
    }

    // make data
    d = mj_makeData(m);

    // ====================== Robot Preparations ======================
    fr3::Fr3Mujoco robot(m, d);

    // Set home position as current position
    // fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853); // official home
    fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.1);
    robot.setPosition(q_home);
    fr3::Fr3Mujoco::KinematicsResult home_kinematics = robot.evaluateKinematics(q_home);
    fr3::CartesianJacobian J_c_home = home_kinematics.cartesian_jacobian;

    std::cout << "Home Position: \n" 
            << "Jacobian: \n"
            << J_c_home << "\n"
            << "Homogenious Transfermation Matrix: \n"
            << home_kinematics.T_ee << "\n"
            << std::endl;

    // ====================== SVD Validation ======================
    Eigen::JacobiSVD<Eigen::MatrixXd> J_svd(
        J_c_home, Eigen::ComputeFullU | Eigen::ComputeFullV
    );

    Eigen::MatrixXd U = J_svd.matrixU();
    Eigen::VectorXd S = J_svd.singularValues();
    Eigen::MatrixXd V = J_svd.matrixV();

    // Evaluate nullity (J_c * v[6] = 0)
    std::cout << "v_7: " << V.col(6) << std::endl;
    // std::cout << "Jacobian * v_7" << J_c_home * V.col(6) << std::endl;

    // Small shift
    const double epsilon = 1e-1;
    fr3::JointVector q_test_null = q_home + epsilon * V.col(6);
    fr3::JointVector q_test_normal = q_home + epsilon * V.col(2);

    fr3::Fr3Mujoco::KinematicsResult kinematics_test_null = robot.evaluateKinematics(q_test_null);
    fr3::Fr3Mujoco::KinematicsResult kinematics_test_normal = robot.evaluateKinematics(q_test_normal);
    std::cout << "After null space small shift...\n" 
            << "Jacobian: \n"
            << kinematics_test_null.cartesian_jacobian << "\n"
            << "Homogenious Transfermation Matrix: \n"
            << kinematics_test_null.T_ee << "\n"
            << std::endl;
    std::cout << "After normal small shift...\n" 
            << "Jacobian: \n"
            << kinematics_test_normal.cartesian_jacobian << "\n"
            << "Homogenious Transfermation Matrix: \n"
            << kinematics_test_normal.T_ee << "\n"
            << std::endl;

    mj_deleteData(d);
    mj_deleteModel(m);
}