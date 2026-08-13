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
#include <cmath>
#include <vector>
#include <numbers>

#include <Eigen/Dense>
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "trajectory.hpp"

// MuJoCo data structures
mjModel* m = NULL;                  // MuJoCo model
mjData* d = NULL;                   // MuJoCo data
mjvCamera cam;                      // abstract camera
mjvOption opt;                      // visualization options
mjvScene scn;                       // abstract scene
mjrContext con;                     // custom GPU context

// mouse interaction
bool button_left = false;
bool button_middle = false;
bool button_right =  false;
double lastx = 0;
double lasty = 0;

// Trajectory & Control parameters
// double omega = 72.0 / 180.0 * std::numbers::pi;
// double ellipseAngle = 45.0 / 180.0 * std::numbers::pi;
// Eigen::Vector2d ellipseAxis(0.7, 0.45);
// Eigen::Vector2d ellipseCenter(1.6, 0.5);
double omega = 72.0 / 180.0 * std::numbers::pi;
double ellipseAngle = 45.0 / 180.0 * std::numbers::pi;
Eigen::Vector2d ellipseAxis(1.75, 1.25);
Eigen::Vector2d ellipseCenter(0.4, 0.4);

// keyboard callback
void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
  // backspace: reset simulation
  if (act==GLFW_PRESS && key==GLFW_KEY_BACKSPACE) {
    mj_resetData(m, d);
    mj_forward(m, d);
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
  mjv_moveCamera(m, action, dx/height, dy/height, &scn, &cam);
}


// scroll callback
void scroll(GLFWwindow* window, double xoffset, double yoffset) {
  // emulate vertical mouse motion = 5% of window height
  mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05*yoffset, &scn, &cam);
}


// Draw control reference trajectory
void drawTrajectory(
    mjvScene* scene,
    double omega,
    const Eigen::Vector2d& ellipseAxis,
    double ellipseAngle,
    const Eigen::Vector2d& ellipseCenter
) {
    const int numSegments = 100;

    const double period =
        2.0 * std::numbers::pi / omega;

    for (int i = 0; i < numSegments; ++i) {

        double t1 =
            period * static_cast<double>(i)
            / numSegments;

        double t2 =
            period * static_cast<double>(i + 1)
            / numSegments;

        TrajectoryPoint point1 =
            generateEllipseTrajectory(
                t1,
                omega,
                ellipseAxis,
                ellipseAngle,
                ellipseCenter
            );

        TrajectoryPoint point2 =
            generateEllipseTrajectory(
                t2,
                omega,
                ellipseAxis,
                ellipseAngle,
                ellipseCenter
            );

        mjtNum from[3] = {
            point1.position(0),
            point1.position(1),
            0.0
        };

        mjtNum to[3] = {
            point2.position(0),
            point2.position(1),
            0.0
        };

        if (scene->ngeom >= scene->maxgeom) {
            break;
        }

        mjvGeom* geom =
            &scene->geoms[scene->ngeom];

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
// ====================================================================
int main(int argc, const char** argv) {
  // ======================= Model & Data ===================
  char error[1000];
  m = mj_loadXML("models/arm2dof.xml", nullptr, error, 1000);
  if (!m) {
      std::cerr << "Failed to load model: " << error << std::endl;
      return EXIT_FAILURE;
  }

  // make data
  d = mj_makeData(m);

  // ====================================================================
  // ========================= Useful Variables =========================
  // joint ID
  int joint1_id = mj_name2id(m, mjOBJ_JOINT, "shoulder"); // link0 to link1
  int joint2_id = mj_name2id(m, mjOBJ_JOINT, "elbow");    // link1 to link2

  // link ID
  int link1_id = mj_name2id(m, mjOBJ_BODY, "link1");
  int link2_id = mj_name2id(m, mjOBJ_BODY, "link2");

  // site ID
  int end_effector_id = mj_name2id(m, mjOBJ_SITE, "end_effector");

  // Actuator ID
  int joint1_actuator_id = mj_name2id(m, mjOBJ_ACTUATOR, "shoulder_motor");
  int joint2_actuator_id = mj_name2id(m, mjOBJ_ACTUATOR, "elbow_motor");

  // Check ID
  if (joint1_id == -1 ||
      joint2_id == -1 ||
      link1_id == -1 ||
      link2_id == -1 ||
      joint1_actuator_id == -1 ||
      joint2_actuator_id == -1 ||
      end_effector_id == -1) {
    std::cerr << "Failed to find MuJoCo object ID.\n";
    return EXIT_FAILURE;
  }

  int joint1_qpos_addr = m->jnt_qposadr[joint1_id];
  int joint2_qpos_addr = m->jnt_qposadr[joint2_id];
  int joint1_dof_addr = m->jnt_dofadr[joint1_id];
  int joint2_dof_addr = m->jnt_dofadr[joint2_id];

  double link1_mass = m->body_mass[link1_id];
  double link2_mass = m->body_mass[link2_id];

  const mjtNum* body2_pos_in_body1 = m->body_pos + 3 * link2_id;
  const mjtNum* ee_pos_in_body2 = m->site_pos + 3 * end_effector_id;

  double link1_len = std::hypot(
    body2_pos_in_body1[0],
    body2_pos_in_body1[1],
    body2_pos_in_body1[2]
  );

  double link2_len = std::hypot(
    ee_pos_in_body2[0],
    ee_pos_in_body2[1],
    ee_pos_in_body2[2]
  );

  std::vector<mjtNum> jacp(3 * m->nv);

  Eigen::Matrix2d kp;
  kp << 4000, 0, 0, 4000;  
  Eigen::Matrix2d kd;
  kd << 300, 0, 0, 300;

  // ====================================================================
  // ======================= Dynamics Validation =======================
  d->qpos[joint1_qpos_addr] = 0.4;
  d->qpos[joint2_qpos_addr] = 0.0;

  d->qvel[joint1_dof_addr] = 0.0;
  d->qvel[joint2_dof_addr] = 0.0;

  mj_forward(m, d);
  const mjtNum* c1_pos = m->body_ipos + 3 * link1_id;
  double c1 = std::hypot(c1_pos[0], c1_pos[1], c1_pos[2]);
  const mjtNum* c2_pos = m->body_ipos + 3 * link2_id;
  double c2 = std::hypot(c2_pos[0], c2_pos[1], c2_pos[2]);

  double g = - m->opt.gravity[1];
  double theta_1 = d->qpos[joint1_qpos_addr]; 
  double theta_2 = d->qpos[joint2_qpos_addr];

  // Computational gravitational torque
  double tau_g1 = link1_mass * g * c1 * std::cos(theta_1)
   + link2_mass * g * (link1_len * std::cos(theta_1) + c2 * std::cos(theta_1 + theta_2));
  double tau_g2 = link2_mass * g * (c2 * std::cos(theta_1 + theta_2));

  // MuJoCo reference (q_dot=0 causing qfrc_bias only determined by gravity)
  double tau_mujoco1 = d->qfrc_bias[joint1_dof_addr];
  double tau_mujoco2 = d->qfrc_bias[joint2_dof_addr];

  // std::cout << "Manual gravity torque: " << tau_g1 << ", " << tau_g2 << "\n";
  // std::cout << "MuJoCo gravity torque: " << tau_mujoco1 << ", " << tau_mujoco2 << "\n";

  if (std::abs(tau_g1 - tau_mujoco1) > 1e-6 || std::abs(tau_g2 - tau_mujoco2) > 1e-6) {
      std::cout << "Gravity torque error: "
                << std::abs(tau_g1 - tau_mujoco1) << ", "
                << std::abs(tau_g2 - tau_mujoco2) << "\n";
  }
  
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
  cam.distance = 10.0;
  mjv_defaultOption(&opt);
  mjv_defaultScene(&scn);
  mjr_defaultContext(&con);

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
    while (d->time - simstart < 1.0/60.0) {
      // ====================================================================
      // ====================== joint-space PD Control ======================
      mj_forward(m, d); 
      // 1. Feedback
      TrajectoryPoint ref = generateEllipseTrajectory(
        d->time, omega, ellipseAxis, ellipseAngle, ellipseCenter
      );
      Eigen::Vector2d ref_pos = ref.position;
      Eigen::Vector2d ref_vel = ref.velocity;
      Eigen::Vector2d ref_acc = ref.acceleration;

      theta_1 = d->qpos[joint1_qpos_addr]; 
      theta_2 = d->qpos[joint2_qpos_addr];
      double theta_dot1 = d->qvel[joint1_dof_addr]; 
      double theta_dot2 = d->qvel[joint2_dof_addr];

      Eigen::MatrixXd jacobian(2, 2);
      mj_jacSite(m, d, jacp.data(), nullptr, end_effector_id);
      jacobian(0, 0) = jacp[0 * m->nv + 0];
      jacobian(0, 1) = jacp[0 * m->nv + 1];
      jacobian(1, 0) = jacp[1 * m->nv + 0];
      jacobian(1, 1) = jacp[1 * m->nv + 1];

      double x_true = d->site_xpos[3 * end_effector_id + 0];
      double y_true = d->site_xpos[3 * end_effector_id + 1];
      Eigen::Vector2d true_pos(x_true, y_true);
      Eigen::Vector2d joint_vel(theta_dot1, theta_dot2);
      Eigen::Vector2d true_vel = jacobian * joint_vel;

      Eigen::Vector2d tau_fb;
      tau_fb = jacobian.transpose() * (kp * (ref_pos - true_pos) + kd * (ref_vel - true_vel));

      // 2. Feedforward gravity compensation
      // !! Below is not pure gravity compensation, MuJoCo' bias force is Coriollis + gravity.
      // double tau_ff1 = d->qfrc_bias[joint1_dof_addr];
      // double tau_ff2 = d->qfrc_bias[joint2_dof_addr];
      // Eigen::Vector2d tau_ff(tau_ff1, tau_ff2);
      // Manually Compute
      double tau_g1 = link1_mass * g * c1 * std::cos(theta_1)
                    + link2_mass * g * (link1_len * std::cos(theta_1) + c2 * std::cos(theta_1 + theta_2));
      double tau_g2 = link2_mass * g * (c2 * std::cos(theta_1 + theta_2));
      Eigen::Vector2d tau_ff(tau_g1, tau_g2);

      // 3. Add torque together with feedforward
      Eigen::Vector2d tau_applied;
      tau_applied = tau_fb + tau_ff;
      
      // 4. Finally: apply computed torque to MuJoCo
      d->ctrl[joint1_actuator_id] = tau_applied(0);
      d->ctrl[joint2_actuator_id] = tau_applied(1);
      
      mj_step(m, d);
    }

    // get framebuffer viewport
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    // update scene and render
    mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
    drawTrajectory(&scn, omega, ellipseAxis, ellipseAngle, ellipseCenter);
    mjr_render(viewport, &scn, &con);

    // swap OpenGL buffers (blocking call due to v-sync)
    glfwSwapBuffers(window);

    // process pending GUI events, call GLFW callbacks
    glfwPollEvents();


    // ====================================================================
    // =========================== FK Validation ===========================
    mj_forward(m, d); // 消除mj_step导致的d->qxx[]步调不一致问题
    // mj_step干的是先算derived data (如kinematics)，随后积分更新 非-derived-data q为q_new
    // 导致后面调用derived-data时候调用的是old frame中的q_new值索引
    // mj_forward用q_new重新算一遍derived data，更新derived-data，和 非-derived-data 步调一致

    // Get Joint angular values, calculating FK numerically
    // double theta_1 = d->qpos[joint1_qpos_addr];
    // double theta_2 = d->qpos[joint2_qpos_addr];
    theta_1 = d->qpos[joint1_qpos_addr];
    theta_2 = d->qpos[joint2_qpos_addr];
    double x_ee_fk = link1_len * std::cos(theta_1) + link2_len * std::cos(theta_1 + theta_2);
    double y_ee_fk = link1_len * std::sin(theta_1) + link2_len * std::sin(theta_1 + theta_2);

    // Compare with World Frame MuJoCo value
    double x_ee = d->site_xpos[3 * end_effector_id + 0];
    double y_ee = d->site_xpos[3 * end_effector_id + 1];

    // std::cout << "FK End-effector position, x: " << x_ee_fk << ", y: " << y_ee_fk << std::endl;
    // std::cout << "World End-effector position, x: " << x_ee << ", y: " << y_ee << std::endl;

    if (std::abs(x_ee - x_ee_fk) > 1e-7 || std::abs(y_ee - y_ee_fk) > 1e-7) {
      std::cout << "Difference!!!" << "e_x: " << x_ee - x_ee_fk << ", e_y: " << y_ee - y_ee_fk << std::endl;
    }

    // ====================================================================
    // ======================== Jacobian Validation ========================
    // Closed-form Jacobian
    double j11 = -link1_len * std::sin(theta_1) - link2_len * std::sin(theta_1 + theta_2);
    double j12 = - link2_len * std::sin(theta_1 + theta_2);
    double j21 = link1_len * std::cos(theta_1) + link2_len * std::cos(theta_1 + theta_2);
    double j22 = link2_len * std::cos(theta_1 + theta_2);
    Eigen::MatrixXd jacobian(2,2);
    jacobian(0, 0) = j11;
    jacobian(0, 1) = j12;
    jacobian(1, 0) = j21;
    jacobian(1, 1) = j22;

    // World Frame MuJoCo Jacobian
    Eigen::MatrixXd jacobian_mujoco(2, 2);
    mj_jacSite(m, d, jacp.data(), nullptr, end_effector_id);
    jacobian_mujoco(0, 0) = jacp[0 * m->nv + 0];
    jacobian_mujoco(0, 1) = jacp[0 * m->nv + 1];
    jacobian_mujoco(1, 0) = jacp[1 * m->nv + 0];
    jacobian_mujoco(1, 1) = jacp[1 * m->nv + 1];

    // std::cout << "Closed-form Jacobian:\n" << jacobian << "\n";
    // std::cout << "MuJoCo Jacobian:\n" << jacobian_mujoco << "\n";

    if ((jacobian - jacobian_mujoco).cwiseAbs().maxCoeff() > 1e-6){
      std::cout << "Jacobian error:\n" << jacobian - jacobian_mujoco << "\n";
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
