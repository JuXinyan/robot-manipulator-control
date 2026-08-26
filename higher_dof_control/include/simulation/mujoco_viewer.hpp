#pragma once

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

namespace simulation{

class MujocoViewer {
public:
    explicit MujocoViewer(
        const mjModel* model,
        int width = 1200,
        int height = 900,
        const char* title = "MuJoCo Viewer",
        int swap_interval = 1
    );

    ~MujocoViewer();

    MujocoViewer(const MujocoViewer&) = delete;
    MujocoViewer& operator=(const MujocoViewer&) = delete;
    MujocoViewer(MujocoViewer&&) = delete;
    MujocoViewer& operator=(MujocoViewer&&) = delete;

    bool shouldClose() const;

    void beginFrame(mjData* data);
    mjvScene* scene();
    void endFrame();

    void applyPerturbation(mjData* data);
    void clearPerturbation();

    bool consumeResetRequest();
    bool consumeStopRequest();

private:
    // keyboard callback
    static void keyboardCallback(GLFWwindow* window, int key, int scancode, int act, int mods);
    void handleKeyboard(int key, int action);

    // mouse button callback
    static void mouseButtonCallback(GLFWwindow* window, int button, int act, int mods);
    void handleMouseButton(int button, int action, int mods);
    void selectBody(double xpos, double ypos);

    // mouse move callback
    static void mouseMoveCallback(GLFWwindow* window, double xpos, double ypos);
    void handleMouseMove(double xpos, double ypos);

    // scroll callback
    static void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);
    void handleScroll(double xoffset, double yoffset);

    // mouse interaction
    bool button_left_ = false;
    bool button_middle_ = false;
    bool button_right_ =  false;

    double lastx_ = 0.0;
    double lasty_ = 0.0;
    double last_left_click_time_ = -1.0;
    double last_left_click_x_ = 0.0;
    double last_left_click_y_ = 0.0;

    // MuJoCo data structures
    const mjModel* model_;
    mjData* data_ = nullptr;
    mjvCamera camera_{};                      // abstract camera
    mjvOption option_{};                      // visualization options
    mjvPerturb perturb_{};                    // mouse perturbation
    mjvScene scene_{};                       // abstract scene
    mjrContext context_{};                     // custom GPU context

    GLFWwindow* window_ = nullptr;

    // states
    bool reset_requested_ = false;
    bool stop_requested_ = false;
};

}// namespace simulation
