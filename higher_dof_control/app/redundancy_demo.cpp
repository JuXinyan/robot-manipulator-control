// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <Eigen/Dense>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "fr3/cartesian_controller.hpp"
#include "fr3/redundancy.hpp"

#include "cartesian_trajectory.hpp"

// Self-defined variables
const double null_speed = 0.1;
const double experiment_duration = 50.0;

// trajectory parameters
double cycle_period = 5.0;
Eigen::Vector3d start_position;
Eigen::Vector3d end_position;
// ellipse
double deg_to_rad = std::numbers::pi / 180.0;
double omega = 50 / 180.0 * std::numbers::pi;
Eigen::Vector2d ellipseAxesLength(0.2, 0.14);
Eigen::Vector3d ellipseRotate(35, 45, 15);

// Control parameters
Eigen::Vector3d kp_p(4500, 4500, 4500), kd_p(500, 500, 500);
Eigen::Vector3d kp_o(1000, 1000, 1000), kd_o(50, 50, 50);
double k_center = 2.0;
double d_null = 0.1;

// MuJoCo data structures
mjModel* m = NULL;                  // MuJoCo model
mjData* d = NULL;                   // MuJoCo data
mjvCamera cam;                      // abstract camera
mjvOption opt;                      // visualization options
mjvScene scn;                       // abstract scene
mjvFigure fig;
mjrContext con;                     // custom GPU context

// mouse interaction
bool button_left = false;
bool button_middle = false;
bool button_right =  false;
double lastx = 0;
double lasty = 0;

bool simulation_running = true;

// keyboard callback
void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
  // backspace: reset simulation
  if (act==GLFW_PRESS && key==GLFW_KEY_BACKSPACE) {
    mj_resetData(m, d);
    mj_forward(m, d);
  }

  if (key == GLFW_KEY_ENTER) {
    simulation_running = false;
  }

  // Esc: quit the whole application
  if (key == GLFW_KEY_ESCAPE) {
      glfwSetWindowShouldClose(window, GLFW_TRUE);
  }
}


// mouse button callback
void mouse_button(GLFWwindow* window, int button, int act, int mods) {
  // update button state
  button_left = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS);
  button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE)==GLFW_PRESS);
  button_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT)==GLFW_PRESS);

  // update mouse position
  glfwGetCursorPos(window, &lastx, &lasty);
}


// mouse move callback
void mouse_move(GLFWwindow* window, double xpos, double ypos) {
  // no buttons down: nothing to do
  if (!button_left && !button_middle && !button_right) {
    return;
  }

  // compute mouse displacement, save
  double dx = xpos - lastx;
  double dy = ypos - lasty;
  lastx = xpos;
  lasty = ypos;

  // get current window size
  int width, height;
  glfwGetWindowSize(window, &width, &height);

  // get shift key state
  bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT)==GLFW_PRESS ||
                    glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT)==GLFW_PRESS);

  // determine action based on mouse button
  mjtMouse action;
  if (button_right) {
    action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
  } else if (button_left) {
    action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
  } else {
    action = mjMOUSE_ZOOM;
  }

  // move camera
  mjv_moveCamera(m, action, dx/height, dy/height, &cam);
}


// scroll callback
void scroll(GLFWwindow* window, double xoffset, double yoffset) {
  // emulate vertical mouse motion = 5% of window height
  mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05*yoffset, &cam);
}


// Draw control reference trajectory
void drawTrajectory(
    mjvScene* scene,
    const trajectory::EllipseTrajectory& trajectory)
{
    static constexpr int numSegments = 100;
    static mjvGeom cachedGeoms[numSegments];
    static bool cacheInitialized = false;

    if (!cacheInitialized) {
        const double period = trajectory.period();
        const float rgba[4] = {
            0.2f,
            0.8f,
            0.2f,
            1.0f
        };

        for (int i = 0; i < numSegments; ++i) {
            const double t1 =
                period * static_cast<double>(i) / numSegments;

            const double t2 =
                period * static_cast<double>(i + 1) / numSegments;

            const auto point1 = trajectory.sample(t1);
            const auto point2 = trajectory.sample(t2);

            mjtNum from[3] = {
                point1.position(0),
                point1.position(1),
                point1.position(2)
            };

            mjtNum to[3] = {
                point2.position(0),
                point2.position(1),
                point2.position(2)
            };

            mjv_initGeom(
                &cachedGeoms[i],
                mjGEOM_LINE,
                nullptr,
                nullptr,
                nullptr,
                rgba
            );

            mjv_connector(
                &cachedGeoms[i],
                mjGEOM_LINE,
                1.0,
                from,
                to
            );
        }

        cacheInitialized = true;
    }

    for (int i = 0; i < numSegments; ++i) {
        if (scene->ngeom >= scene->maxgeom) {
            break;
        }

        scene->geoms[scene->ngeom] = cachedGeoms[i];
        scene->ngeom++;
    }
}


// ====================================================================
void writeLog(std::ostream& log_file,
            const double time,
            const Eigen::Matrix4d& T_ee,
            const fr3::JointVector& q_current,
            const Eigen::Vector3d& cartesian_target,
            const double centering_cost
){
    log_file << time;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file << "," << T_ee(row, column);
        }
    }
    for (int i = 0; i < fr3::kDof; ++i) {
        log_file << "," << q_current(i);
    }
    for (int i = 0; i < 3; ++i) {
        log_file << "," << cartesian_target(i);
    }
    log_file << "," << centering_cost;
    log_file << "\n";
}

void writeLogHeader(std::ostream& log_file) {
    log_file << "time";

    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file << ",T_" << row << column;
        }
    }

    for (int i = 0; i < fr3::kDof; ++i) {
        log_file << ",current_q" << i + 1;
    }

    for (int i = 0; i < 3; ++i) {
        log_file << ",cartesian_target" << i + 1;
    }

    log_file << ",centering_cost\n";
}

// ====================================================================
// =========================== main function ===========================
int main(int argc, const char** argv) {
    const std::filesystem::path log_directory =
        std::filesystem::path(PROJECT_ROOT) / "logs" / "redundancy";

    std::filesystem::create_directories(log_directory);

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
    // fr3::JointVector kp, kd;
    // kp << 450, 450, 350, 350, 200, 200, 200;
    // kd << 45, 45, 35, 35, 20, 20, 20;
    // fr3::JointVector qvel_ref = fr3::JointVector::Zero();
    Eigen::Matrix3d kp_cartesian_p = kp_p.asDiagonal();
    Eigen::Matrix3d kd_cartesian_p = kd_p.asDiagonal();
    Eigen::Matrix3d kp_cartesian_o = kp_o.asDiagonal();
    Eigen::Matrix3d kd_cartesian_o = kd_o.asDiagonal();

    // Set home position as current position
    fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853); // official home
    robot.setPosition(q_home);
    fr3::Fr3Mujoco::KinematicsResult home_kinematics = robot.evaluateKinematics(q_home);

    // fr3::CartesianController cartesian_controller(kp_cartesian_p, kd_cartesian_p, 
    //                                                 kp_cartesian_o, kd_cartesian_o);
    // Eigen::Matrix3d R_d = home_kinematics.T_ee.block<3, 3>(0, 0);
    // Eigen::Vector3d omega_d(0, 0, 0);

    fr3::CartesianPositionController position_controller(kp_cartesian_p, kd_cartesian_p);

      // ====================== Set trajectory ======================
    // start_position = home_kinematics.T_ee.block<3, 1>(0, 3);
    // end_position = home_kinematics.T_ee.block<3, 1>(0, 3) + Eigen::Vector3d(-0.1, -0.1, -0.06);
    // trajectory::LinearOscillationTrajectory traj_ref(cycle_period, start_position, end_position);

    // ellipsoid
    Eigen::AngleAxisd rot_x(ellipseRotate(0) * deg_to_rad, Eigen::Vector3d::UnitX());
    Eigen::AngleAxisd rot_y(ellipseRotate(1) * deg_to_rad, Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd rot_z(ellipseRotate(2) * deg_to_rad, Eigen::Vector3d::UnitZ());
    Eigen::Matrix3d offset_orientation = (rot_x * rot_y * rot_z).toRotationMatrix();

    Eigen::Vector3d ellipseCenter = home_kinematics.T_ee.block<3, 1>(0, 3);
    Eigen::Matrix3d anchorOrientation = home_kinematics.T_ee.block<3, 3>(0, 0);
    Eigen::Matrix3d ellipseOrientation = anchorOrientation * offset_orientation;

    trajectory::EllipseTrajectory traj_ref(omega, ellipseAxesLength, ellipseOrientation, ellipseCenter);

    fr3::Fr3Mujoco::JointLimits joint_limits = robot.jointLimits();

    // ====================================================================
    // init GLFW
    if (!glfwInit()) {
        mju_error("Could not initialize GLFW");
    }

    // create window, make OpenGL context current, request v-sync
    GLFWwindow* window = glfwCreateWindow(1200, 900, "Demo", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // initialize visualization data structures
    mjv_defaultCamera(&cam);
    cam.lookat[0] = 0.0;
    cam.lookat[1] = 0.0;
    cam.lookat[2] = 0.45;
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);
    mjv_defaultFigure(&fig);

    // create scene and context
    mjv_makeScene(m, &scn, 2000);
    mjr_makeContext(m, &con, mjFONTSCALE_150);

    // install GLFW mouse and keyboard callbacks
    glfwSetKeyCallback(window, keyboard);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetScrollCallback(window, scroll);

    // Initialize figure object
    mju_strncpy(fig.title, "Joint Positions", sizeof(fig.title));
    mju_strncpy(fig.xlabel, "Time [s]", sizeof(fig.xlabel));
    for (int i = 0; i < fr3::kDof; ++ i){
        std::string joint_name = "q" + std::to_string(i + 1);
        mju_strncpy(fig.linename[i], joint_name.c_str(), sizeof(fig.linename[i]));
    }
    fig.flg_legend = 1;
    fig.flg_ticklabel[0] = 1; // scale
    fig.flg_ticklabel[1] = 1;
    fig.gridsize[0] = 5; // grid
    mju_strncpy(fig.xformat, "%.2f", sizeof(fig.xformat)); // x-y format
    mju_strncpy(fig.yformat, "%.3f", sizeof(fig.yformat));
    fig.flg_symmetric = 0;

    // ====================================================================
    // =========================== main loop ===========================
    // run main loop, target real-time simulation and 60 fps rendering
    // std::cout << "Curr Position: \n" << std::endl;
    // while (!glfwWindowShouldClose(window) && simulation_running) {
    const bool experiment_modes[] = {true, false};

    for (const bool enable_redundancy : experiment_modes) {
        if (glfwWindowShouldClose(window) || !simulation_running) {
            break;
        }

        mj_resetData(m, d);
        robot.setPosition(q_home);
        mj_forward(m, d);

        const std::string log_filename = enable_redundancy
            ? "redundancy_enabled.csv"
            : "redundancy_disabled.csv";

        const std::filesystem::path log_path = log_directory / log_filename;
        std::ofstream log_file(log_path);

        if (!log_file) {
            std::cerr << "Failed to open log file: " << log_path << '\n';
            return EXIT_FAILURE;
        }

        writeLogHeader(log_file);

        std::cout << "Running experiment: "
            << log_filename
            << '\n';

        while (!glfwWindowShouldClose(window) && simulation_running && d->time < experiment_duration) {
        // advance interactive simulation for 1/60 sec
        //  Assuming MuJoCo can simulate faster than real-time, which it usually can,
        //  this loop will finish on time for the next frame to be rendered at 60 fps.
        //  Otherwise add a cpu timer and exit this loop when it is time to render.
        mjtNum simstart = d->time;
        // ====================================================================
        while (d->time - simstart < 1.0 / 60.0
            && d->time < experiment_duration
        ) {
            mj_step1(m, d);

            const fr3::JointVector q = robot.q();
            const fr3::JointVector dq = robot.dq();

            // Task torque
            trajectory::CartesianTrajectoryPoint traj_ref_at_t = traj_ref.sample(d->time);
            Eigen::Vector3d p_d = traj_ref_at_t.position;
            Eigen::Vector3d v_d = traj_ref_at_t.velocity;

            const fr3::Fr3Mujoco::KinematicsResult kinematics_result = robot.evaluateKinematics(q);
            const Eigen::Matrix4d T_ee = kinematics_result.T_ee;
            const fr3::CartesianJacobian J_c = kinematics_result.cartesian_jacobian;

            Eigen::Vector3d p = T_ee.block<3, 1>(0, 3);
            fr3::PositionJacobian J_p = J_c.bottomRows<3>();
            Eigen::Vector3d v = J_p * dq;

            Eigen::Matrix3d R = T_ee.block<3, 3>(0, 0);
            fr3::AngularJacobian J_omega = J_c.topRows<3>();
            Eigen::Vector3d omega = J_omega * dq;

            // Null space torque
            fr3::JointVector tau_null = fr3::JointVector::Zero();
            if (enable_redundancy) {
                const fr3::JointVector grad = redundancy::jointCenteringCostGradient(q, joint_limits);
                const Eigen::Matrix<double, fr3::kDof, fr3::kDof> N = redundancy::nullSpaceProjector(J_c, 1e-4);
                const fr3::JointVector tau_secondary = -k_center * grad - d_null * dq;
                tau_null = N.transpose() * tau_secondary;
            }

            // total torque
            // robot.setTorque(
            //     cartesian_controller.computeTaskTorque(
            //         p_d, v_d, p, v, 
            //         R_d, omega_d, R, omega, 
            //         J_p, J_omega) 
            //     + tau_null
            //     + robot.biasCompensation()
            // );
            robot.setTorque(
                position_controller.computeTaskTorque(
                    p_d, v_d, p, v, J_p) 
                + tau_null
                + robot.biasCompensation()
            );

            mj_step2(m, d);
        }

        // get framebuffer viewport
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

        // update scene and render
        mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
        drawTrajectory(&scn, traj_ref);
        mjr_render(viewport, &scn, &con);

        // ====================================================================
        // Log
        const fr3::JointVector q_log = robot.q();
        const fr3::Fr3Mujoco::KinematicsResult kinematics_log = robot.evaluateKinematics(q_log);
        const Eigen::Vector3d cartesian_target = traj_ref.sample(d->time).position;
        double centering_cost = redundancy::jointCenteringCost(q_log, joint_limits);
        writeLog(log_file, d->time, kinematics_log.T_ee, q_log, cartesian_target, centering_cost);

        // swap OpenGL buffers (blocking call due to v-sync)
        glfwSwapBuffers(window);

        // process pending GUI events, call GLFW callbacks
        glfwPollEvents();
        }

        std::cout << "Finished experiment: "
            << log_filename << '\n';
    }
    //free visualization storage
    mjv_freeScene(&scn);
    mjr_freeContext(&con);

    // free MuJoCo model and data
    mj_deleteData(d);
    mj_deleteModel(m);

    // terminate GLFW (crashes with Linux NVidia drivers)
#if defined(__APPLE__) || defined(_WIN32)
  glfwTerminate();
#endif

  return EXIT_SUCCESS;
}
