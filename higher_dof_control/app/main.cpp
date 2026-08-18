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

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <fstream>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <Eigen/Geometry>
#include <numbers>

#include "fr3/fr3_types.hpp"
#include "fr3/fr3_mujoco.hpp"
#include "fr3/cartesian_controller.hpp"
#include "ellipse_trajectory.hpp"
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
    const EllipseTrajectory& trajectory)
{
    const int numSegments = 100;
    const double period = trajectory.period();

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

        if (scene->ngeom >= scene->maxgeom) {
            break;
        }

        mjvGeom* geom = &scene->geoms[scene->ngeom];

        float rgba[4] = {
            0.2f,
            0.8f,
            0.2f,
            1.0f
        };

        mjv_initGeom(
            geom,
            mjGEOM_LINE,
            nullptr,
            nullptr,
            nullptr,
            rgba
        );

        mjv_connector(
            geom,
            mjGEOM_LINE,
            1.0,
            from,
            to
        );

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
      << "orientation_error_x,orientation_error_y,orientation_error_z,"
      << "orientation_error_norm,"
      << "desired_wx,desired_wy,desired_wz,"
      << "actual_wx,actual_wy,actual_wz\n";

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
  // kp << 4500, 4500, 3500, 3500, 2000, 2000, 2000;
  // kd << 450, 450, 350, 350, 200, 200, 200;
  Eigen::Matrix3d kp_cartesian_p = kp_p.asDiagonal();
  Eigen::Matrix3d kd_cartesian_p = kd_p.asDiagonal();
  Eigen::Matrix3d kp_cartesian_o = kp_o.asDiagonal();
  Eigen::Matrix3d kd_cartesian_o = kd_o.asDiagonal();

  // Set home position as current position
  fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853);
  robot.setPosition(q_home);
  // std::cout << "Initial joint positions: " << q_home.transpose() << std::endl;

  fr3::CartesianPositionController position_controller(kp_cartesian_p, kd_cartesian_p);
  fr3::CartesianOrientationController orientation_controller(kp_cartesian_o, kd_cartesian_o);

  // ====================== Set trajectory ======================
  Eigen::AngleAxisd rot_x(15.0 * deg_to_rad, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd rot_y(20.0 * deg_to_rad, Eigen::Vector3d::UnitY());
  Eigen::Matrix3d offsetOrientation = (rot_x * rot_y).toRotationMatrix();

  Eigen::Vector3d ellipseCenter = robot.forwardKinematics(q_home).block<3, 1>(0, 3);
  Eigen::Matrix3d anchorOrientation = robot.forwardKinematics(q_home).block<3, 3>(0, 0);
  Eigen::Matrix3d ellipseOrientation = anchorOrientation * offsetOrientation;

  EllipseTrajectory traj_ref(omega, ellipseAxesLength, ellipseOrientation, ellipseCenter);

  Eigen::Matrix3d desired_orientation = robot.forwardKinematics(q_home).block<3, 3>(0, 0);
  Eigen::Vector3d desired_angular_velocity(0, 0, 0);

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

  // ====================================================================
  // =========================== main loop ===========================
  // run main loop, target real-time simulation and 60 fps rendering
  while (!glfwWindowShouldClose(window)) {
    // advance interactive simulation for 1/60 sec
    //  Assuming MuJoCo can simulate faster than real-time, which it usually can,
    //  this loop will finish on time for the next frame to be rendered at 60 fps.
    //  Otherwise add a cpu timer and exit this loop when it is time to render.
    mjtNum simstart = d->time;
    // ====================================================================
    while (d->time - simstart < 1.0/60.0) {
      mj_step1(m, d);

      fr3::JointVector q_curr = robot.q();

      Eigen::Vector3d desired_position = traj_ref.sample(d->time).position;
      Eigen::Vector3d desired_velocity = traj_ref.sample(d->time).velocity;
      Eigen::Vector3d current_position = robot.forwardKinematics(q_curr).block<3, 1>(0, 3);
      fr3::PositionJacobian position_jacobian = robot.positionJacobian(q_curr);
      Eigen::Vector3d current_velocity = position_jacobian * robot.dq();

      Eigen::Matrix3d current_orientation = robot.forwardKinematics(q_curr).block<3, 3>(0, 0);
      fr3::AngularJacobian angular_jacobian = robot.cartesianJacobian(q_curr).topRows<3>();
      Eigen::Vector3d current_angular_velocity = angular_jacobian * robot.dq();
      Eigen::Vector3d orientation_error = so3::vee(
        0.5 * (
            desired_orientation * current_orientation.transpose()
            - current_orientation * desired_orientation.transpose()
        )
      );

      robot.setTorque(
          orientation_controller.computeTaskTorque(
            desired_orientation, 
            desired_angular_velocity, 
            current_orientation, 
            current_angular_velocity, 
            angular_jacobian) 
          + position_controller.computeTaskTorque(
            desired_position, 
            desired_velocity, 
            current_position, 
            current_velocity, 
            position_jacobian) 
          + robot.biasCompensation()
      );

      file_position << d->time << "," 
           << desired_position(0) << "," 
           << desired_position(1) << "," 
           << desired_position(2) << "," 
           << current_position(0) << "," 
           << current_position(1) << "," 
           << current_position(2) << "\n";
      file_orientation
            << d->time << ","
            << orientation_error(0) << ","
            << orientation_error(1) << ","
            << orientation_error(2) << ","
            << orientation_error.norm() << ","
            << desired_angular_velocity(0) << ","
            << desired_angular_velocity(1) << ","
            << desired_angular_velocity(2) << ","
            << current_angular_velocity(0) << ","
            << current_angular_velocity(1) << ","
            << current_angular_velocity(2) << "\n";
      // std::cout << (desired_position - current_position) << '\n';
      // std::cout << torque.transpose() << '\n';

      mj_step2(m, d);
    }
    // std::cout << robot.biasCompensation().transpose() << '\n';

    // get framebuffer viewport
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    // update scene and render
    mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
    drawTrajectory(&scn, traj_ref);
    mjr_render(viewport, &scn, &con);

    // swap OpenGL buffers (blocking call due to v-sync)
    glfwSwapBuffers(window);

    // process pending GUI events, call GLFW callbacks
    glfwPollEvents();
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