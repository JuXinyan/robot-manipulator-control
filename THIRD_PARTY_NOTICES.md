# Third-party notices

This project is distributed under the MIT License, except for the third-party
materials identified below. Their original license terms remain in effect.

## Franka Research 3 model

The model under `higher_dof_control/models/franka_fr3/` is derived from the
Franka Research 3 package in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3),
which in turn is derived from Franka Robotics' public robot description.
The model's Apache-2.0 and BSD license text is preserved in
`higher_dof_control/models/franka_fr3/LICENSE`.

The local torque-actuated, ideal-dynamics, and obstacle-scene XML variants are
modified derivatives created for this project's control experiments. Each
modified XML file carries a short modification notice.

## MuJoCo sample code

The interactive viewer structure in
`higher_dof_control/src/simulation/mujoco_viewer.cpp` is derived from MuJoCo's
`sample/basic.cc`. The upstream DeepMind copyright and Apache-2.0 notice are
preserved in that source file.
