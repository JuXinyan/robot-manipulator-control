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

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <Eigen/Dense>

#include "fr3/fr3_mujoco.hpp"
#include "fr3/fr3_types.hpp"

// Self-defined variables
const double null_speed = 0.1;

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
    // ======================= Prepare SL ===================
    std::filesystem::path log_directory =
        std::filesystem::path(PROJECT_ROOT) / "logs" / "redundancy";
    std::filesystem::create_directories(log_directory);
    std::filesystem::path log_path = log_directory / "data_redundancy.csv";
    std::ofstream log_file(log_path);
    log_file << "time";
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            log_file << ",T_" << row << column;
        }
    }
    for (int i = 0; i < fr3::kDof; ++i) {
        log_file << ",target_q" << i + 1;
    }
    for (int i = 0; i < fr3::kDof; ++i) {
        log_file << ",current_q" << i + 1;
    }
    log_file << "\n";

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
    fr3::JointVector kp, kd;
    kp << 450, 450, 350, 350, 200, 200, 200;
    kd << 45, 45, 35, 35, 20, 20, 20;
    fr3::JointVector qvel_ref = fr3::JointVector::Zero();

    // Set home position as current position
    fr3::JointVector q_home(0, 0, 0, -1.57079, 0, 1.57079, -0.7853); // official home
    robot.setPosition(q_home);
    fr3::Fr3Mujoco::KinematicsResult home_kinematics = robot.evaluateKinematics(q_home);
    fr3::JointVector q_ref = q_home;

    auto writeLog = [&](const Eigen::Matrix4d& T_ee,
                        const fr3::JointVector& q_target,
                        const fr3::JointVector& q_current) {
        log_file << d->time;
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 4; ++column) {
                log_file << "," << T_ee(row, column);
            }
        }
        for (int i = 0; i < fr3::kDof; ++i) {
            log_file << "," << q_target(i);
        }
        for (int i = 0; i < fr3::kDof; ++i) {
            log_file << "," << q_current(i);
        }
        log_file << "\n";
    };

    writeLog(home_kinematics.T_ee, q_ref, q_home);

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
    int plot_point = 0;
    mju_strncpy(fig.xformat, "%.2f", sizeof(fig.xformat)); // x-y format
    mju_strncpy(fig.yformat, "%.3f", sizeof(fig.yformat));
    fig.flg_symmetric = 0;

    // ====================================================================
    // =========================== main loop ===========================
    // run main loop, target real-time simulation and 60 fps rendering
    // std::cout << "Curr Position: \n" << std::endl;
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
            
            // TODO Change to last xx points before shut down
            if (plot_point < mjMAXLINEPNT){
                for (int i = 0; i < fr3::kDof; ++ i){
                    fig.linedata[i][2 * plot_point] = d->time;
                    fig.linedata[i][2 * plot_point + 1] = q_curr(i);
                }
                plot_point ++;
            }

            fr3::Fr3Mujoco::KinematicsResult kinematics_current = robot.evaluateKinematics(q_ref);
            fr3::CartesianJacobian J_c_ref = kinematics_current.cartesian_jacobian;

            Eigen::JacobiSVD<Eigen::MatrixXd> J_svd(
                J_c_ref, Eigen::ComputeFullU | Eigen::ComputeFullV
            );

            Eigen::MatrixXd U = J_svd.matrixU();
            Eigen::VectorXd S = J_svd.singularValues();
            Eigen::MatrixXd V = J_svd.matrixV();

            q_ref = q_ref + (null_speed * m->opt.timestep) * V.col(6);

            fr3::JointVector torque = kp.cwiseProduct(q_ref - q_curr)
                                            + kd.cwiseProduct(qvel_ref - robot.dq())
                                            + robot.biasCompensation();
            robot.setTorque(torque);

            // std::cout << kinematics_current.T_ee << "\n"
            //         << std::endl;

            mj_step2(m, d);
        }

        // get framebuffer viewport
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

        // update scene and render
        mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
        mjr_render(viewport, &scn, &con);

        const fr3::JointVector q_log = robot.q();
        const fr3::Fr3Mujoco::KinematicsResult kinematics_log =
            robot.evaluateKinematics(q_log);
        writeLog(kinematics_log.T_ee, q_ref, q_log);

        // swap OpenGL buffers (blocking call due to v-sync)
        glfwSwapBuffers(window);

        // process pending GUI events, call GLFW callbacks
        glfwPollEvents();
    }

    glfwSetWindowSize(window, 1000, 650);
    glfwSetWindowTitle(window, "FR3 Joint Positions");
    // get analytical windows viewport
    for (int i = 0; i < fr3::kDof; ++i) {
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
