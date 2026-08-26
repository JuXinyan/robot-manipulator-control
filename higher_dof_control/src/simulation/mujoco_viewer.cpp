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

#include <cmath>
#include <stdexcept>

#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>

#include "simulation/mujoco_viewer.hpp"

namespace simulation{

MujocoViewer::MujocoViewer(
        const mjModel* model,
        int width,
        int height,
        const char* title,
        int swap_interval
    )
    : model_(model)
{
    if (model_ == nullptr) {
        throw std::invalid_argument("Model must not be null.");
    }
    if (!glfwInit()) {
        throw std::runtime_error("Could not initialize GLFW");
    }
    window_ = glfwCreateWindow(width, height, title, nullptr, nullptr);

    if (window_ == nullptr) {
        throw std::runtime_error("Could not create GLFW window.");
    }

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(swap_interval);

    // initialize visualization data structures
    mjv_defaultCamera(&camera_);
    camera_.lookat[0] = 0.0;
    camera_.lookat[1] = 0.0;
    camera_.lookat[2] = 0.45;
    mjv_defaultOption(&option_);
    option_.frame = mjFRAME_WORLD;
    // Collision geoms are still active in physics, but the visual meshes in
    // group 2 already provide the same visible robot surface.
    option_.geomgroup[3] = 0;
    mjv_defaultPerturb(&perturb_);
    mjv_defaultScene(&scene_);
    mjr_defaultContext(&context_);

    // create scene and context
    mjv_makeScene(model_, &scene_, 2000);
    mjr_makeContext(model_, &context_, mjFONTSCALE_150);

    // callback
    glfwSetWindowUserPointer(window_, this);

    glfwSetKeyCallback(window_, &MujocoViewer::keyboardCallback);
    glfwSetCursorPosCallback(window_, &MujocoViewer::mouseMoveCallback);
    glfwSetMouseButtonCallback(window_, &MujocoViewer::mouseButtonCallback);
    glfwSetScrollCallback(window_, &MujocoViewer::scrollCallback);
}

MujocoViewer::~MujocoViewer(){
    //free visualization storage
    mjv_freeScene(&scene_);
    mjr_freeContext(&context_);

    glfwDestroyWindow(window_);

    // terminate GLFW (crashes with Linux NVidia drivers)
#if defined(__APPLE__) || defined(_WIN32)
    glfwTerminate();
#endif
}

bool MujocoViewer::shouldClose() const{
    return glfwWindowShouldClose(window_);
}

bool MujocoViewer::consumeResetRequest(){
    const bool requested = reset_requested_;
    reset_requested_ = false;
    return requested;
}

bool MujocoViewer::consumeStopRequest(){
    const bool requested = stop_requested_;
    stop_requested_ = false;
    return requested;
}

void MujocoViewer::beginFrame(mjData* data){
    if (data == nullptr) {
        throw std::invalid_argument(
            "MuJoCo data must not be null."
        );
    }
    data_ = data;
    mjv_updateScene(
        model_,
        data_,
        &option_,
        &perturb_,
        &camera_,
        mjCAT_ALL,
        &scene_
    );
}

mjvScene* MujocoViewer::scene(){
    return &scene_;
}

void MujocoViewer::endFrame(){
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window_, &viewport.width, &viewport.height);

    if (viewport.width > 0 && viewport.height > 0) {
        mjr_render(viewport, &scene_, &context_);

        // Present immediately; the explicit limiter below controls render rate.
        glfwSwapBuffers(window_);
    }
    // process pending GUI events, call GLFW callbacks
    glfwPollEvents();
}

void MujocoViewer::applyPerturbation(mjData* data)
{
    if (data == nullptr) {
        throw std::invalid_argument(
            "MuJoCo data must not be null."
        );
    }

    mju_zero(data->xfrc_applied, 6 * model_->nbody);
    mjv_applyPerturbPose(model_, data, &perturb_, 0);
    mjv_applyPerturbForce(model_, data, &perturb_);
}

void MujocoViewer::clearPerturbation()
{
    mjv_defaultPerturb(&perturb_);
}

// ================================== keyboard callback ==================================
void MujocoViewer::keyboardCallback(GLFWwindow* window, int key, int scancode, int act, int mods) {
    auto* viewer = static_cast<MujocoViewer*>(
        glfwGetWindowUserPointer(window)
    );
    if (viewer == nullptr) {
        return;
    }

    viewer->handleKeyboard(key, act);
}
void MujocoViewer::handleKeyboard(int key, int action){
    if (action != GLFW_PRESS) {
        return;}
    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window_, GLFW_TRUE);}
    if (key == GLFW_KEY_BACKSPACE) {
        reset_requested_ = true;}
    if (key == GLFW_KEY_ENTER) {
        stop_requested_ = true;}
}

// ================================== mouse button callback ==================================
void MujocoViewer::mouseButtonCallback(GLFWwindow* window, int button, int act, int mods) {
    auto* viewer = static_cast<MujocoViewer*>(
        glfwGetWindowUserPointer(window)
    );
    if (viewer == nullptr) {
        return;
    }
    viewer->handleMouseButton(button, act, mods);
}
void MujocoViewer::handleMouseButton(
    int button,
    int action,
    int mods
){
    // update button state
    button_left_ = (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS);
    button_middle_ = (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_MIDDLE)==GLFW_PRESS);
    button_right_ = (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_RIGHT)==GLFW_PRESS);

    // update mouse position
    glfwGetCursorPos(window_, &lastx_, &lasty_);

    if (action == GLFW_RELEASE) {
        if (
            button == GLFW_MOUSE_BUTTON_LEFT ||
            button == GLFW_MOUSE_BUTTON_RIGHT
        ) {
            perturb_.active = 0;
        }
        return;
    }
    if (action != GLFW_PRESS) {
        return;
    }

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        constexpr double double_click_interval = 0.25;
        constexpr double double_click_distance = 5.0;

        const double click_time = glfwGetTime();
        const double click_dx = lastx_ - last_left_click_x_;
        const double click_dy = lasty_ - last_left_click_y_;
        const bool is_double_click =
            last_left_click_time_ >= 0.0 &&
            click_time - last_left_click_time_ <= double_click_interval &&
            std::hypot(click_dx, click_dy) <= double_click_distance;

        last_left_click_time_ = click_time;
        last_left_click_x_ = lastx_;
        last_left_click_y_ = lasty_;

        if (is_double_click) {
            perturb_.active = 0;
            selectBody(lastx_, lasty_);
            last_left_click_time_ = -1.0;
            return;
        }
    }

    if (
        (mods & GLFW_MOD_CONTROL) == 0 ||
        perturb_.select <= 0 ||
        data_ == nullptr
    ) {
        return;
    }

    int perturbation_mode = 0;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        perturbation_mode = mjPERT_TRANSLATE;
    } else if (button == GLFW_MOUSE_BUTTON_LEFT) {
        perturbation_mode = mjPERT_ROTATE;
    }

    if (perturbation_mode != 0) {
        mjv_initPerturb(model_, data_, &scene_, &perturb_);
        perturb_.active = perturbation_mode;
    }
}

void MujocoViewer::selectBody(
    const double xpos,
    const double ypos
)
{
    if (data_ == nullptr) {
        return;
    }

    int width = 0;
    int height = 0;
    glfwGetWindowSize(window_, &width, &height);
    if (width <= 0 || height <= 0) {
        return;
    }

    mjtNum selected_point[3] = {};
    int selected_geom = -1;
    int selected_flex = -1;
    int selected_skin = -1;
    const int selected_body = mjv_select(
        model_,
        data_,
        &option_,
        static_cast<mjtNum>(width) / static_cast<mjtNum>(height),
        static_cast<mjtNum>(xpos) / static_cast<mjtNum>(width),
        1.0 - static_cast<mjtNum>(ypos) / static_cast<mjtNum>(height),
        &scene_,
        selected_point,
        &selected_geom,
        &selected_flex,
        &selected_skin
    );

    if (selected_body <= 0) {
        clearPerturbation();
        return;
    }

    perturb_.select = selected_body;
    perturb_.flexselect = selected_flex;
    perturb_.skinselect = selected_skin;

    mjtNum point_offset[3];
    mju_sub3(
        point_offset,
        selected_point,
        data_->xpos + 3 * selected_body
    );
    mju_mulMatTVec(
        perturb_.localpos,
        data_->xmat + 9 * selected_body,
        point_offset,
        3,
        3
    );
}

// ================================== mouse move callback ==================================
void MujocoViewer::mouseMoveCallback(GLFWwindow* window, double xpos, double ypos) {
    auto* viewer = static_cast<MujocoViewer*>(
        glfwGetWindowUserPointer(window)
    );
    if (viewer == nullptr) {
        return;
    }
    viewer->handleMouseMove(xpos, ypos);
}
void MujocoViewer::handleMouseMove(double xpos, double ypos){
    // no buttons down: nothing to do
    if (!button_left_ && !button_middle_ && !button_right_) {
        return;
    }

    // compute mouse displacement, save
    double dx = xpos - lastx_;
    double dy = ypos - lasty_;
    lastx_ = xpos;
    lasty_ = ypos;

    // get current window size
    int width, height;
    glfwGetWindowSize(window_, &width, &height);

    // get shift key state
    bool mod_shift = (glfwGetKey(window_, GLFW_KEY_LEFT_SHIFT)==GLFW_PRESS ||
                        glfwGetKey(window_, GLFW_KEY_RIGHT_SHIFT)==GLFW_PRESS);

    // determine action based on mouse button
    mjtMouse action;
    if (button_right_) {
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    } else if (button_left_) {
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    } else {
        action = mjMOUSE_ZOOM;
    }

    if (height == 0){
        return;
    }
    if (perturb_.active != 0 && data_ != nullptr) {
        mjv_movePerturb(
            model_,
            data_,
            action,
            dx / height,
            -dy / height,
            &scene_,
            &perturb_
        );
    } else {
        mjv_moveCamera(model_, action, dx/height, dy/height, &camera_);
    }
}

// ================================== scroll callback ==================================
void MujocoViewer::scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    auto* viewer = static_cast<MujocoViewer*>(
        glfwGetWindowUserPointer(window)
    );
    if (viewer == nullptr) {
        return;
    }
    viewer->handleScroll(xoffset, yoffset);
}
void MujocoViewer::handleScroll(double xoffset, double yoffset){
    // emulate vertical mouse motion = 5% of window height
    mjv_moveCamera(model_, mjMOUSE_ZOOM, 0, -0.05*yoffset, &camera_);
}

}// namespace simulation
