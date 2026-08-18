from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
log_path = project_root / "logs" / "data_position.csv"

data = pd.read_csv(log_path)

required_columns = [
    "time",
    "desired_x",
    "desired_y",
    "desired_z",
    "actual_x",
    "actual_y",
    "actual_z",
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

time = data["time"]

position_error_norm = (
    (data["desired_x"] - data["actual_x"]) ** 2
    + (data["desired_y"] - data["actual_y"]) ** 2
    + (data["desired_z"] - data["actual_z"]) ** 2
) ** 0.5

# One large figure containing all tracking plots
fig = plt.figure(figsize=(18, 14), constrained_layout=True)
grid = fig.add_gridspec(
    3,
    2,
    height_ratios=(1, 1, 1.5),
)

tracking_axes = {
    "x": fig.add_subplot(grid[0, 0]),
    "y": fig.add_subplot(grid[0, 1]),
    "z": fig.add_subplot(grid[1, 0]),
}

for coordinate, axis in tracking_axes.items():
    axis.plot(
        time,
        data[f"desired_{coordinate}"],
        label=f"Desired {coordinate}",
    )
    axis.plot(
        time,
        data[f"actual_{coordinate}"],
        label=f"Actual {coordinate}",
    )
    axis.set_xlabel("Time [s]")
    axis.set_ylabel(f"{coordinate.upper()} position [m]")
    axis.set_title(f"Cartesian {coordinate.upper()} Tracking")
    axis.legend()
    axis.grid(True)

error_axis = fig.add_subplot(grid[1, 1])
error_axis.plot(time, position_error_norm)
error_axis.set_xlabel("Time [s]")
error_axis.set_ylabel("Position error norm [m]")
error_axis.set_title("Cartesian Position Tracking Error")
error_axis.grid(True)

trajectory_axis = fig.add_subplot(grid[2, :], projection="3d")
trajectory_axis.plot(
    data["desired_x"],
    data["desired_y"],
    data["desired_z"],
    label="Desired",
)
trajectory_axis.plot(
    data["actual_x"],
    data["actual_y"],
    data["actual_z"],
    label="Actual",
)
trajectory_axis.set_xlabel("X [m]")
trajectory_axis.set_ylabel("Y [m]")
trajectory_axis.set_zlabel("Z [m]")
trajectory_axis.set_title("Cartesian Trajectory")
trajectory_axis.legend()

fig.suptitle("Cartesian Tracking Overview", fontsize=18)

plt.show()
