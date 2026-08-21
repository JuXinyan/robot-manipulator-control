// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file_position except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <thread>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <Eigen/Geometry>
#include <numbers>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "fr3/cartesian_controller.hpp"
#include "cartesian_trajectory.hpp"
#include "math/so3.hpp"

// MuJoCo data structures
mjModel* m = NULL;                  // MuJoCo model
mjData* d = NULL;                   // MuJoCo data
mjvCamera cam;                      // abstract camera
mjvOption opt;                      // visualization options
mjvScene scn;                       // abstract scene
mjvFigure fig;
mjrContext con;                     // custom GPU context

// trajectory parameters
double deg_to_rad = std::numbers::pi / 180.0;
double omega = 30.0 / 180.0 * std::numbers::pi;
Eigen::Vector2d ellipseAxesLength(0.05, 0.01);

// Control parameters
Eigen::Vector3d kp_p(4000, 4000, 4000), kd_p(500, 500, 500);
Eigen::Vector3d kp_o(1000, 1000, 1000), kd_o(50, 50, 50);

// mouse interaction
bool button_left = false;
bool button_middle = false;
bool button_right =  false;
double lastx = 0;
double lasty = 0;

// keyboard callback
void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
  // backspace: reset simulation
  if (act==GLFW_PRESS && key==GLFW_KEY_BACKSPACE) {
    mj_resetData(m, d);
    mj_forward(m, d);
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
// =========================== main function ===========================
int main(int argc, const char** argv) {
  // ======================= Prepare SL ===================
  std::filesystem::path log_path_position = std::filesystem::path(PROJECT_ROOT) / "logs" / "data_position.csv";
  std::filesystem::path log_path_orientation = std::filesystem::path(PROJECT_ROOT) / "logs" / "data_orientation.csv";
  std::ofstream file_position(log_path_position);
  std::ofstream file_orientation(log_path_orientation);
  file_position << "time,desired_x,desired_y,desired_z,actual_x,actual_y,actual_z\n";
  file_orientation
      << "time,"
      << "e_R_x,e_R_y,e_R_z,"
      << "e_R_norm,"
      << "desired_wx,desired_wy,desired_wz,"
      << "actual_wx,actual_wy,actual_wz\n";

  double log_time = 0.0;

  Eigen::Vector3d log_p_d = Eigen::Vector3d::Zero();
  Eigen::Vector3d log_p   = Eigen::Vector3d::Zero();

  Eigen::Vector3d log_e_R     = Eigen::Vector3d::Zero();
  Eigen::Vector3d log_omega_d = Eigen::Vector3d::Zero();
  Eigen::Vector3d log_omega   = Eigen::Vector3d::Zero();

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
  Eigen::Matrix3d kp_cartesian_p = kp_p.asDiagonal();
  Eigen::Matrix3d kd_cartesian_p = kd_p.asDiagonal();
  Eigen::Matrix3d kp_cartesian_o = kp_o.asDiagonal();
  Eigen::Matrix3d kd_cartesian_o = kd_o.asDiagonal();

  // Set home position as current position
  fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853);
  robot.setPosition(q_home);
  // std::cout << "Initial joint positions: " << q_home.transpose() << std::endl;

  fr3::CartesianController cartesian_controller(kp_cartesian_p, kd_cartesian_p, 
                                                kp_cartesian_o, kd_cartesian_o);
  fr3::Fr3Mujoco::KinematicsResult home_kinematics = robot.evaluateKinematics(q_home);
  fr3::CartesianJacobian J_c_home = home_kinematics.cartesian_jacobian;

  // ====================== Set trajectory ======================
  Eigen::AngleAxisd rot_x(15.0 * deg_to_rad, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd rot_y(20.0 * deg_to_rad, Eigen::Vector3d::UnitY());
  Eigen::Matrix3d offsetOrientation = (rot_x * rot_y).toRotationMatrix();

  Eigen::Vector3d ellipseCenter = home_kinematics.T_ee.block<3, 1>(0, 3);
  Eigen::Matrix3d anchorOrientation = home_kinematics.T_ee.block<3, 3>(0, 0);
  Eigen::Matrix3d ellipseOrientation = anchorOrientation * offsetOrientation;

  trajectory::EllipseTrajectory traj_ref(omega, ellipseAxesLength, ellipseOrientation, ellipseCenter);

  Eigen::Matrix3d R_d = home_kinematics.T_ee.block<3, 3>(0, 0);
  Eigen::Vector3d omega_d(0, 0, 0);

  // init GLFW
  if (!glfwInit()) {
    mju_error("Could not initialize GLFW");
  }

  // create window and make OpenGL context current
  GLFWwindow* window = glfwCreateWindow(1200, 900, "Demo", NULL, NULL);
  glfwMakeContextCurrent(window);
  // Render pacing is handled explicitly below so it stays at 60 Hz even on
  // displays whose refresh rate is higher than 60 Hz.
  glfwSwapInterval(0);

  // initialize visualization data structures
  mjv_defaultCamera(&cam);
  cam.lookat[0] = 0.0;
  cam.lookat[1] = 0.0;
  cam.lookat[2] = 0.45;
  mjv_defaultOption(&opt);
  // Collision geoms are still active in physics, but the visual meshes in
  // group 2 already provide the same visible robot surface.
  opt.geomgroup[3] = 0;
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

  // ====================================================================
  // =========================== main loop ===========================
  using SimulationClock = std::chrono::steady_clock;
  constexpr double targetFramePeriod = 1.0 / 60.0;
  constexpr double maxFrameLag = 0.1;
  const auto targetFrameDuration =
      std::chrono::duration_cast<SimulationClock::duration>(
          std::chrono::duration<double>(targetFramePeriod)
      );
  const double physicsTimestep = m->opt.timestep;
  const int maxPhysicsStepsPerFrame =
      static_cast<int>(std::ceil(targetFramePeriod / physicsTimestep));

  double physicsAccumulator = 0.0;
  const auto initialFrameStart = SimulationClock::now();
  auto previousFrameStart = initialFrameStart;
  auto nextFrameStart = initialFrameStart;

  // run main loop, target real-time simulation and 60 fps rendering
  while (!glfwWindowShouldClose(window)) {
    const auto frameStart = SimulationClock::now();
    const double elapsedWallTime = std::chrono::duration<double>(
        frameStart - previousFrameStart
    ).count();
    previousFrameStart = frameStart;

    physicsAccumulator += std::min(elapsedWallTime, maxFrameLag);
    const auto physicsDeadline = frameStart + targetFrameDuration;

    int physicsSteps = 0;
    // ====================================================================
    while (
        physicsAccumulator >= physicsTimestep
        && physicsSteps < maxPhysicsStepsPerFrame
        && SimulationClock::now() < physicsDeadline
    ) {
      mj_step1(m, d);

      const fr3::JointVector q = robot.q();
      const fr3::JointVector dq = robot.dq();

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
      Eigen::Vector3d e_R = so3::vee(
        0.5 * ( R_d * R.transpose() - R * R_d.transpose())
      );
      
      robot.setTorque(
          cartesian_controller.computeTaskTorque(
            p_d, v_d, p, v, 
            R_d, omega_d, R, omega, 
            J_p, J_omega) 
          + robot.biasCompensation()
      );

      // Save only the latest physics-step data
      log_time = d->time;
      log_p_d = p_d;
      log_p = p;

      log_e_R = e_R;
      log_omega_d = omega_d;
      log_omega = omega;

      mj_step2(m, d);
      physicsAccumulator -= physicsTimestep;
      physicsSteps++;
    }

    // Drop excessive backlog instead of letting physics starve rendering and
    // window event handling for many consecutive frames.
    if (physicsAccumulator >= physicsTimestep) {
      physicsAccumulator = std::fmod(
          physicsAccumulator,
          physicsTimestep
      );
    }

    // get framebuffer viewport
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    // update scene and render
    mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
    drawTrajectory(&scn, traj_ref);
    mjr_render(viewport, &scn, &con);

    if (physicsSteps > 0) {
      file_position
          << log_time << ","
          << log_p_d(0) << ","
          << log_p_d(1) << ","
          << log_p_d(2) << ","
          << log_p(0) << ","
          << log_p(1) << ","
          << log_p(2) << "\n";

      file_orientation
          << log_time << ","
          << log_e_R(0) << ","
          << log_e_R(1) << ","
          << log_e_R(2) << ","
          << log_e_R.norm() << ","
          << log_omega_d(0) << ","
          << log_omega_d(1) << ","
          << log_omega_d(2) << ","
          << log_omega(0) << ","
          << log_omega(1) << ","
          << log_omega(2) << "\n";
    }

    // Present immediately; the explicit limiter below controls render rate.
    glfwSwapBuffers(window);

    // process pending GUI events, call GLFW callbacks
    glfwPollEvents();

    nextFrameStart += targetFrameDuration;
    const auto frameEnd = SimulationClock::now();
    if (frameEnd < nextFrameStart) {
      std::this_thread::sleep_until(nextFrameStart);
    } else {
      // Do not accumulate missed render frames after a temporary stall.
      nextFrameStart = frameEnd;
    }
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
