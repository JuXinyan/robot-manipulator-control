from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


project_root = Path(__file__).resolve().parent.parent
log_path = project_root / "logs" / "redundancy" / "data_redundancy.csv"

data = pd.read_csv(log_path)

transform_columns = [
    f"T_{row}{column}"
    for row in range(4)
    for column in range(4)
]
target_columns = [f"target_q{i}" for i in range(1, 8)]
current_columns = [f"current_q{i}" for i in range(1, 8)]
required_columns = [
    "time",
    *transform_columns,
    *target_columns,
    *current_columns,
]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        "Missing required CSV columns: "
        + ", ".join(missing_columns)
    )

time = data["time"].to_numpy()
transforms = data[transform_columns].to_numpy().reshape(-1, 4, 4)
positions = transforms[:, :3, 3]

# The third rotation-matrix column is the end-effector z-axis direction.
orientation_directions = transforms[:, :3, 2]

def draw_solid_arrow(
    axis,
    origin,
    direction,
    length,
    color,
    label,
):
    direction = direction / np.linalg.norm(direction)
    
    axis.quiver(
        origin[0], origin[1], origin[2],
        direction[0], direction[1], direction[2],
        length=length,
        normalize=True,
        color=color,
        arrow_length_ratio=0.1,
        linewidth=2.5,
        label=label
    )
    
    axis.scatter(
        origin[0], origin[1], origin[2],
        color=color,
        s=35,
    )

    tip = origin + length * direction
    return tip


fig = plt.figure(figsize=(22, 16), constrained_layout=True)
grid = fig.add_gridspec(4, 4)
pose_axis = fig.add_subplot(grid[:, :2], projection="3d")

pose_axis.plot(
    positions[:, 0],
    positions[:, 1],
    positions[:, 2],
    color="0.5",
    label="End-effector position",
)

arrow_length = 0.01
time_min = time.min()
time_max = time.max()
if time_max == time_min:
    time_max = time_min + 1.0

color_normalization = colors.Normalize(vmin=time_min, vmax=time_max)
color_map = plt.get_cmap("Reds")

pose_axis.scatter(
    positions[:, 0],
    positions[:, 1],
    positions[:, 2],
    c=time,
    cmap=color_map,
    norm=color_normalization,
    s=14,
)

initial_arrow_tip = draw_solid_arrow(
    pose_axis,
    positions[0],
    orientation_directions[0],
    arrow_length,
    "red",
    "Initial end-effector z-axis",
)
final_arrow_tip = draw_solid_arrow(
    pose_axis,
    positions[-1],
    orientation_directions[-1],
    arrow_length,
    "darkred",
    "Final end-effector z-axis",
)

plot_points = np.vstack(
    (positions, initial_arrow_tip, final_arrow_tip)
)
plot_center = 0.5 * (
    plot_points.min(axis=0)
    + plot_points.max(axis=0)
)
plot_span = np.ptp(plot_points, axis=0).max()
plot_half_range = 0.55 * plot_span

pose_axis.set_xlim(
    plot_center[0] - plot_half_range,
    plot_center[0] + plot_half_range,
)
pose_axis.set_ylim(
    plot_center[1] - plot_half_range,
    plot_center[1] + plot_half_range,
)
pose_axis.set_zlim(
    plot_center[2] - plot_half_range,
    plot_center[2] + plot_half_range,
)

color_bar = fig.colorbar(
    plt.cm.ScalarMappable(
        norm=color_normalization,
        cmap=color_map,
    ),
    ax=pose_axis,
    shrink=0.6,
)
color_bar.set_label("Time [s]")

pose_axis.set_xlabel("X [m]")
pose_axis.set_ylabel("Y [m]")
pose_axis.set_zlabel("Z [m]")
pose_axis.set_title("End-Effector Position and Z-Axis Orientation")
pose_axis.set_box_aspect((1, 1, 1))
pose_axis.set_proj_type("ortho")
pose_axis.legend()

joint_axes = []
for joint_index in range(7):
    row = joint_index // 2
    column = 2 + joint_index % 2
    joint_axis = fig.add_subplot(grid[row, column])
    joint_axis.plot(
        time,
        data[target_columns[joint_index]],
        label="Target",
    )
    joint_axis.plot(
        time,
        data[current_columns[joint_index]],
        label="Current",
    )
    joint_axis.set_xlabel("Time [s]")
    joint_axis.set_ylabel("Joint position [rad]")
    joint_axis.set_title(f"Joint {joint_index + 1}")
    joint_axis.grid(True)
    joint_axes.append(joint_axis)

joint_axes[0].legend()

fig.suptitle("FR3 Redundancy Test", fontsize=18)

plt.show()
