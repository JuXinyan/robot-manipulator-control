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

#include "fr3/fr3_mujoco.hpp"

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

  // Robot Preparations
  fr3::Fr3Mujoco robot(m, d);
  const Eigen::Index joint_count = robot.q().size();
  Eigen::VectorXd kp(joint_count), kd(joint_count);
  kp << 4500, 4500, 3500, 3500, 2000, 2000, 2000;
  kd << 450, 450, 350, 350, 200, 200, 200;
  Eigen::VectorXd qvel_ref = Eigen::VectorXd::Zero(joint_count);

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
  for (Eigen::Index i = 0; i < joint_count; ++i){
    std::string joint_name = "q" + std::to_string(i + 1);
    mju_strncpy(fig.linename[i], joint_name.c_str(), sizeof(fig.linename[i]));
  }
  fig.flg_legend = 1;
  fig.flg_ticklabel[0] = 1; // scale
  fig.flg_ticklabel[1] = 1;
  fig.gridsize[0] = 5; // grid
  int plot_point = 0;
  mju_strncpy(fig.xformat, "%.2f", sizeof(fig.xformat)); // x-y format
  mju_strncpy(fig.yformat, "%.3f", sizeof(fig.yformat));
  fig.flg_symmetric = 0;

  Eigen::VectorXd q_home(joint_count);
  q_home << 0, 0, 0, -1.57079, 0, 1.57079, -0.7853;
  // std::cout << "Initial joint positions: " << q_home.transpose() << std::endl;

  // Set initial position as home position
  robot.setPosition(q_home);

  // ====================================================================
  // Test FK
  Eigen::Matrix4d T_fk = robot.evaluateKinematics(q_home).T_ee;
  // std::cout << "FK ee position:\n"
  //       << T_fk.block<3, 1>(0, 3) << '\n';

  mj_forward(m, d);
  Eigen::Vector3d eePos = robot.eePosition();
  Eigen::Matrix3d eeOrient = robot.eeOrientation();
  // std::cout << "MuJoCo ee position:\n"
  //     << eePos << '\n';
  std::cout << "FK position max error: "
            << (T_fk.block<3, 1>(0, 3) - eePos).cwiseAbs().maxCoeff()
            << '\n'
            << "FK orientation max error: "
            << (T_fk.block<3, 3>(0, 0) - eeOrient).cwiseAbs().maxCoeff()
            << '\n';

  // ====================================================================
  // Test Position Jacobian
  const Eigen::MatrixXd cartesian_jacob =
    robot.evaluateKinematics(q_home).cartesian_jacobian;

// std::cout << "Computed Cartesian Jacobian:\n"
//           << cartesian_jacob << '\n';

  // MuJoCo Cartesian Jacobian
  mj_forward(m, d);

  int end_effector_id =
      mj_name2id(m, mjOBJ_SITE, "attachment_site");

  if (end_effector_id == -1) {
      throw std::runtime_error("Can't find attachment_site.");
  }

  std::vector<mjtNum> jacp(3 * m->nv);
  std::vector<mjtNum> jacr(3 * m->nv);

  mj_jacSite(
      m,
      d,
      jacp.data(),
      jacr.data(),
      end_effector_id
  );

  using MuJoCoJacobianBlock =
      Eigen::Matrix<
          mjtNum,
          3,
          Eigen::Dynamic,
          Eigen::RowMajor
      >;

  Eigen::Map<const MuJoCoJacobianBlock>
      mujoco_jacp(jacp.data(), 3, m->nv);

  Eigen::Map<const MuJoCoJacobianBlock>
      mujoco_jacr(jacr.data(), 3, m->nv);

  Eigen::Matrix<mjtNum, 6, Eigen::Dynamic>
      mujoco_cartesian_jacobian(6, m->nv);

  mujoco_cartesian_jacobian.topRows<3>() = mujoco_jacr;
  mujoco_cartesian_jacobian.bottomRows<3>() = mujoco_jacp;

  // std::cout << "MuJoCo Cartesian Jacobian:\n"
  //           << mujoco_cartesian_jacobian << '\n';
  std::cout << "Cartesian Jacobian max error: "
          << (cartesian_jacob - mujoco_cartesian_jacobian).cwiseAbs().maxCoeff()
          << '\n';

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

      const Eigen::VectorXd q_curr = robot.q();
      const Eigen::VectorXd q_bias_compensation = robot.biasCompensation();

      // TODO Change to last xx points before shut down
      if (plot_point < mjMAXLINEPNT){
        for (Eigen::Index i = 0; i < joint_count; ++i){
            fig.linedata[i][2 * plot_point] = d->time;
            fig.linedata[i][2 * plot_point + 1] = q_curr(i);
          }
        plot_point ++;
      }
      
      Eigen::VectorXd torque = kp.cwiseProduct(q_home - q_curr)
                                      + kd.cwiseProduct(qvel_ref - robot.dq())
                                      + robot.biasCompensation();
      robot.setTorque(torque);
      // std::cout << torque.transpose() << '\n';

      mj_step2(m, d);
    }
    // std::cout << (q_home - robot.q()).transpose() << '\n';
    // std::cout << robot.biasCompensation().transpose() << '\n';

    // get framebuffer viewport
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    // update scene and render
    mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
    mjr_render(viewport, &scn, &con);

    // swap OpenGL buffers (blocking call due to v-sync)
    glfwSwapBuffers(window);

    // process pending GUI events, call GLFW callbacks
    glfwPollEvents();
  }

  glfwSetWindowSize(window, 1000, 650);
  glfwSetWindowTitle(window, "FR3 Joint Positions");
  // get analytical windows viewport
  for (Eigen::Index i = 0; i < joint_count; ++i) {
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
