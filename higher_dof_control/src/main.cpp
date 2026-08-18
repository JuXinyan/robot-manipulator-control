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
#include <iostream>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <Eigen/Geometry>
#include <numbers>

#include "fr3_types.hpp"
#include "fr3_mujoco.hpp"
#include "cartesian_controller.hpp"
#include "cartesian_trajectory.hpp"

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
double omega = 72.0 / 180.0 * std::numbers::pi;
Eigen::Vector2d ellipseAxesLength(0.3, 0.1);

// Control parameters
Eigen::Vector3d kp(300, 300, 300), kd(100, 100, 100);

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
  Eigen::Matrix3d kp_cartesian = kp.asDiagonal();
  Eigen::Matrix3d kd_cartesian = kd.asDiagonal();
  fr3::JointVector qvel_ref = fr3::JointVector::Zero();

  // Set home position as current position
  fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853);
  robot.setPosition(q_home);
  // std::cout << "Initial joint positions: " << q_home.transpose() << std::endl;

  fr3::CartesianPositionController controller(kp_cartesian, kd_cartesian);

  // ====================== Set trajectory ======================
  Eigen::AngleAxisd rot_x(15.0 * deg_to_rad, Eigen::Vector3d::UnitX());
  Eigen::AngleAxisd rot_y(20.0 * deg_to_rad, Eigen::Vector3d::UnitY());
  Eigen::Matrix3d offsetOrientation = (rot_x * rot_y).toRotationMatrix();

  Eigen::Vector3d ellipseCenter = robot.forwardKinematics(q_home).block<3, 1>(0, 3);
  Eigen::Matrix3d anchorOrientation = robot.forwardKinematics(q_home).block<3, 3>(0, 0);
  Eigen::Matrix3d ellipseOrientation = anchorOrientation * offsetOrientation;

  EllipseTrajectory traj_ref(omega, ellipseAxesLength, ellipseOrientation, ellipseCenter);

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
  // mju_strncpy(fig.title, "Joint Positions", sizeof(fig.title));
  // mju_strncpy(fig.xlabel, "Time [s]", sizeof(fig.xlabel));
  // for (int i = 0; i < fr3::kDof; ++ i){
  //   std::string joint_name = "q" + std::to_string(i + 1);
  //   mju_strncpy(fig.linename[i], joint_name.c_str(), sizeof(fig.linename[i]));
  // }
  mju_strncpy(fig.title, "Cartesian Position Tracking", sizeof(fig.title));
  mju_strncpy(fig.xlabel, "Time [s]", sizeof(fig.xlabel));

  mju_strncpy(fig.linename[0], "x desired", sizeof(fig.linename[0]));
  mju_strncpy(fig.linename[1], "x actual",  sizeof(fig.linename[1]));
  mju_strncpy(fig.linename[2], "y desired", sizeof(fig.linename[2]));
  mju_strncpy(fig.linename[3], "y actual",  sizeof(fig.linename[3]));
  mju_strncpy(fig.linename[4], "z desired", sizeof(fig.linename[4]));
  mju_strncpy(fig.linename[5], "z actual",  sizeof(fig.linename[5]));
  fig.flg_legend = 1;
  fig.flg_ticklabel[0] = 1; // scale
  fig.flg_ticklabel[1] = 1;
  fig.gridsize[0] = 5; // grid
  int plot_point = 0;
  mju_strncpy(fig.xformat, "%.2f", sizeof(fig.xformat)); // x-y format
  mju_strncpy(fig.yformat, "%.3f", sizeof(fig.yformat));
  fig.flg_symmetric = 0;

  // ====================================================================
  // =========================== main loop ===========================
  // run main loop, target real-time simulation and 60 fps rendering
  while (!glfwWindowShouldClose(window) && simulation_running) {
    // advance interactive simulation for 1/60 sec
    //  Assuming MuJoCo can simulate faster than real-time, which it usually can,
    //  this loop will finish on time for the next frame to be rendered at 60 fps.
    //  Otherwise add a cpu timer and exit this loop when it is time to render.
    mjtNum simstart = d->time;
    // ====================================================================
    while (d->time - simstart < 1.0/60.0) {
      mj_step1(m, d);

      fr3::JointVector q_curr = robot.q();
      fr3::JointVector q_bias_compensation = robot.biasCompensation();

      Eigen::Vector3d desired_position = traj_ref.sample(d->time).position;
      Eigen::Vector3d desired_velocity = traj_ref.sample(d->time).velocity;
      Eigen::Vector3d current_position = robot.forwardKinematics(q_curr).block<3, 1>(0, 3);
      fr3::PositionJacobian position_jacobian = robot.positionJacobian(q_curr);
      Eigen::Vector3d current_velocity = position_jacobian * robot.dq();
      robot.setTorque(
          controller.computeTaskTorque(
            desired_position, desired_velocity, current_position, current_velocity, position_jacobian) 
          + robot.biasCompensation()
      );
      // std::cout << (desired_position - current_position) << '\n';
      // std::cout << torque.transpose() << '\n';

      // TODO: Change to last xx points before shut down
      // if (plot_point < mjMAXLINEPNT){
      //   for (int i = 0; i < fr3::kDof; ++ i){
      //       fig.linedata[i][2 * plot_point] = d->time;
      //       fig.linedata[i][2 * plot_point + 1] = q_curr(i);
      //     }
      //   plot_point ++;
      // }
      if (plot_point < mjMAXLINEPNT) {
          for (int axis = 0; axis < 3; ++axis) {

              const int desired_line = 2 * axis;
              const int actual_line  = 2 * axis + 1;

              fig.linedata[desired_line][2 * plot_point] = d->time;
              fig.linedata[desired_line][2 * plot_point + 1] =
                  desired_position(axis);

              fig.linedata[actual_line][2 * plot_point] = d->time;
              fig.linedata[actual_line][2 * plot_point + 1] =
                  current_position(axis);
          }

          plot_point++;
      }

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

  glfwSetWindowSize(window, 1000, 650);
  glfwSetWindowTitle(window, "FR3 Joint Positions");
  // get analytical windows viewport
  // for (int i = 0; i < fr3::kDof; ++i) {
  //   fig.linepnt[i] = plot_point;
  // }
  for (int i = 0; i < 6; ++i) {
    fig.linepnt[i] = plot_point;
  }

  // ====================================================================
  // =========================== plot loop ===========================
  while (!glfwWindowShouldClose(window)){
    mjrRect plot_viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &plot_viewport.width, &plot_viewport.height);
    mjr_figure(plot_viewport, &fig, &con);

    glfwSwapBuffers(window);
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