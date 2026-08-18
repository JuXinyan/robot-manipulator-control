from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


project_root = Path(__file__).resolve().parent.parent
log_path = project_root / "logs" / "data_orientation.csv"

data = pd.read_csv(log_path)

time = data["time"]

# One large figure containing all orientation plots
fig = plt.figure(figsize=(18, 16), constrained_layout=True)
grid = fig.add_gridspec(4, 2)

# Orientation error components
orientation_error_axes = {
    "x": fig.add_subplot(grid[0, 0]),
    "y": fig.add_subplot(grid[0, 1]),
    "z": fig.add_subplot(grid[1, 0]),
}

for coordinate, axis in orientation_error_axes.items():
    axis.plot(
        time,
        data[f"orientation_error_{coordinate}"],
    )
    axis.set_xlabel("Time [s]")
    axis.set_ylabel(f"Orientation error {coordinate} [-]")
    axis.set_title(f"Orientation Error {coordinate.upper()}")
    axis.grid(True)


# Orientation error norm
error_norm_axis = fig.add_subplot(grid[1, 1])
error_norm_axis.plot(
    time,
    data["orientation_error_norm"],
)
error_norm_axis.set_xlabel("Time [s]")
error_norm_axis.set_ylabel("Orientation error norm [-]")
error_norm_axis.set_title("Orientation Tracking Error")
error_norm_axis.grid(True)


# Angular velocity tracking
angular_velocity_axes = {
    "x": fig.add_subplot(grid[2, 0]),
    "y": fig.add_subplot(grid[2, 1]),
    "z": fig.add_subplot(grid[3, :]),
}

for coordinate, axis in angular_velocity_axes.items():
    axis.plot(
        time,
        data[f"desired_w{coordinate}"],
        label=f"Desired ω{coordinate}",
    )
    axis.plot(
        time,
        data[f"actual_w{coordinate}"],
        label=f"Actual ω{coordinate}",
    )
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Angular velocity [rad/s]")
    axis.set_title(
        f"Angular Velocity {coordinate.upper()} Tracking"
    )
    axis.legend()
    axis.grid(True)

fig.suptitle("Cartesian Orientation Tracking Overview", fontsize=18)

plt.show()
