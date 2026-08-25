from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LinearSegmentedColormap


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_LOG_PATH = (
    PROJECT_ROOT
    / "logs"
    / "qp"
    / "inverse_dynamics_qp.csv"
)

DEFAULT_REDUNDANCY_LOG_PATH = (
    PROJECT_ROOT
    / "logs"
    / "qp"
    / "redundancy_damped_least_squares.csv"
)

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "franka_fr3"
    / "fr3_torque.xml"
)

JOINT_COUNT = 7

POSITION_COLUMNS = [
    "T_03",
    "T_13",
    "T_23",
]

TARGET_COLUMNS = [
    f"cartesian_target{index}"
    for index in range(1, 4)
]

ORIENTATION_ERROR_COLUMNS = [
    "orientation_error_x",
    "orientation_error_y",
    "orientation_error_z",
    "orientation_error_norm",
]

JOINT_POSITION_COLUMNS = [
    f"current_q{index}"
    for index in range(1, 8)
]

JOINT_VELOCITY_COLUMNS = [
    f"current_dq{index}"
    for index in range(1, 8)
]

JOINT_ACCELERATION_COLUMNS = [
    f"joint_acceleration{index}"
    for index in range(1, 8)
]

ACTUAL_JOINT_ACCELERATION_COLUMNS = [
    f"current_ddq{index}"
    for index in range(1, 8)
]

JOINT_TORQUE_COLUMNS = [
    f"torque{index}"
    for index in range(1, 8)
]

DIAGNOSTIC_COLUMNS = [
    "min_singular_value",
    "max_singular_value",
    "condition_number",
    "manipulability",
]

PRIMARY_COLOR = "#4477AA"
SECONDARY_COLOR = "#EE7733"
TARGET_COLOR = "#333333"
LIMIT_COLOR = "#CC6677"
SUCCESS_COLOR = "#228833"

JOINT_COLORS = (
    plt.get_cmap("tab10")
    .colors[:JOINT_COUNT]
)

NEAR_LIMIT_THRESHOLD = 0.95

VIOLATION_TOLERANCE = 1e-8


@dataclass(frozen=True)
class Bounds:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        if self.lower.shape != (JOINT_COUNT,):
            raise ValueError(
                "Each lower-bound vector must contain seven values."
            )

        if self.upper.shape != (JOINT_COUNT,):
            raise ValueError(
                "Each upper-bound vector must contain seven values."
            )

        if not np.all(np.isfinite(self.lower)):
            raise ValueError(
                "Lower bounds must be finite."
            )

        if not np.all(np.isfinite(self.upper)):
            raise ValueError(
                "Upper bounds must be finite."
            )

        if np.any(self.lower >= self.upper):
            raise ValueError(
                "Every lower bound must be below its upper bound."
            )


@dataclass(frozen=True)
class JointLimits:
    position: Bounds
    velocity: Bounds
    acceleration: Bounds
    torque: Bounds


def mujoco_position_limits() -> Bounds:
    model = ET.parse(DEFAULT_MODEL_PATH).getroot()
    ranges = []

    for index in range(1, JOINT_COUNT + 1):
        joint = model.find(
            f".//joint[@name='fr3_joint{index}']"
        )

        if joint is None or joint.get("range") is None:
            raise ValueError(
                f"Missing range for fr3_joint{index} "
                f"in {DEFAULT_MODEL_PATH}."
            )

        ranges.append(
            [
                float(value)
                for value in joint.get("range").split()
            ]
        )

    position_ranges = np.asarray(
        ranges,
        dtype=float,
    )

    return Bounds(
        position_ranges[:, 0],
        position_ranges[:, 1],
    )


def mujoco_fr3_limits() -> JointLimits:

    velocity_upper = np.array(
        [
            2.62,
            2.62,
            2.62,
            2.62,
            5.26,
            4.18,
            5.26,
        ]
    )

    acceleration_upper = np.full(
        JOINT_COUNT,
        10.0,
    )

    torque_upper = np.array(
        [
            87.0,
            87.0,
            87.0,
            87.0,
            12.0,
            12.0,
            12.0,
        ]
    )

    return JointLimits(
        position=mujoco_position_limits(),
        velocity=Bounds(
            -velocity_upper,
            velocity_upper,
        ),
        acceleration=Bounds(
            -acceleration_upper,
            acceleration_upper,
        ),
        torque=Bounds(
            -torque_upper,
            torque_upper,
        ),
    )


def load_joint_limits(
    path: Path | None,
) -> JointLimits:
    if path is None:
        return mujoco_fr3_limits()

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw_limits = json.load(file)

    def parse_bounds(
        name: str,
    ) -> Bounds:
        return Bounds(
            lower=np.asarray(
                raw_limits[name]["lower"],
                dtype=float,
            ),
            upper=np.asarray(
                raw_limits[name]["upper"],
                dtype=float,
            ),
        )

    return JointLimits(
        position=parse_bounds("position"),
        velocity=parse_bounds("velocity"),
        acceleration=parse_bounds("acceleration"),
        torque=parse_bounds("torque"),
    )


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.23,
            "grid.linewidth": 0.7,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.7,
            "savefig.dpi": 220,
        }
    )


def parse_solver_status(
    values: pd.Series,
) -> pd.Series:
    numeric_values = pd.to_numeric(
        values,
        errors="coerce",
    )

    if numeric_values.notna().all():
        return (
            numeric_values
            .astype(int)
            .astype(bool)
        )

    normalized_values = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    parsed_values = normalized_values.map(
        mapping
    )

    if parsed_values.isna().any():
        raise ValueError(
            "The solver_succeeded column "
            "contains invalid values."
        )

    return parsed_values.astype(bool)


def load_experiment(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Experiment log not found: {path}\n"
            "Pass the CSV location explicitly "
            "if your configuration uses another log path."
        )

    data = pd.read_csv(path)

    required_columns = [
        "time",
        *POSITION_COLUMNS,
        *TARGET_COLUMNS,
        *ORIENTATION_ERROR_COLUMNS,
        *JOINT_POSITION_COLUMNS,
        *JOINT_VELOCITY_COLUMNS,
        *ACTUAL_JOINT_ACCELERATION_COLUMNS,
        *JOINT_ACCELERATION_COLUMNS,
        *JOINT_TORQUE_COLUMNS,
        "solver_succeeded",
        *DIAGNOSTIC_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data
    ]

    if missing_columns:
        raise ValueError(
            f"{path.name} is missing columns: "
            f"{missing_columns}"
        )

    if data.empty:
        raise ValueError(
            f"{path.name} contains no experiment samples."
        )

    data = (
        data.sort_values("time")
        .reset_index(drop=True)
    )

    data["solver_succeeded"] = (
        parse_solver_status(
            data["solver_succeeded"]
        )
    )

    numeric_columns = [
        column
        for column in required_columns
        if column not in {
            "solver_succeeded",
            "condition_number",
        }
    ]

    numeric_values = (
        data[numeric_columns]
        .to_numpy(dtype=float)
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "The experiment log contains "
            "NaN or infinite samples."
        )

    actual_position = (
        data[POSITION_COLUMNS]
        .to_numpy(dtype=float)
    )

    target_position = (
        data[TARGET_COLUMNS]
        .to_numpy(dtype=float)
    )

    position_error = (
        actual_position
        -
        target_position
    )

    data["position_error_x_mm"] = (
        position_error[:, 0] * 1000.0
    )

    data["position_error_y_mm"] = (
        position_error[:, 1] * 1000.0
    )

    data["position_error_z_mm"] = (
        position_error[:, 2] * 1000.0
    )

    data["position_error_mm"] = (
        np.linalg.norm(
            position_error,
            axis=1,
        )
        * 1000.0
    )

    data["orientation_error_deg"] = np.rad2deg(
        data["orientation_error_norm"]
    )

    joint_velocity = (
        data[JOINT_VELOCITY_COLUMNS]
        .to_numpy(dtype=float)
    )

    joint_torque = (
        data[JOINT_TORQUE_COLUMNS]
        .to_numpy(dtype=float)
    )

    data["mechanical_power_w"] = (
        np.sum(
            joint_velocity * joint_torque,
            axis=1,
        )
    )

    return data


def load_redundancy_experiment(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Redundancy log not found: {path}\n"
            "Run both qp_demo experiments first or "
            "pass --redundancy-csv explicitly."
        )

    data = pd.read_csv(
        path,
        comment="#",
    )

    required_columns = [
        "time",
        *POSITION_COLUMNS,
        *TARGET_COLUMNS,
        *ORIENTATION_ERROR_COLUMNS,
        *JOINT_POSITION_COLUMNS,
        *ACTUAL_JOINT_ACCELERATION_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data
    ]

    if missing_columns:
        raise ValueError(
            f"{path.name} is missing columns: "
            f"{missing_columns}"
        )

    if data.empty:
        raise ValueError(
            f"{path.name} contains no experiment samples."
        )

    data = (
        data.sort_values("time")
        .reset_index(drop=True)
    )

    numeric_values = (
        data[required_columns]
        .to_numpy(dtype=float)
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "The redundancy log contains "
            "NaN or infinite samples."
        )

    actual_position = (
        data[POSITION_COLUMNS]
        .to_numpy(dtype=float)
    )

    target_position = (
        data[TARGET_COLUMNS]
        .to_numpy(dtype=float)
    )

    data["position_error_mm"] = (
        np.linalg.norm(
            actual_position - target_position,
            axis=1,
        )
        * 1000.0
    )

    data["orientation_error_deg"] = np.rad2deg(
        data["orientation_error_norm"]
    )

    return data


def analysis_window(
    data: pd.DataFrame,
    start_time: float,
) -> pd.DataFrame:
    selected = data.loc[
        data["time"] >= start_time
    ]

    if len(selected) < 2:
        return data

    return selected


def shade_startup(
    axis: plt.Axes,
    start_time: float,
) -> None:
    left, right = axis.get_xlim()

    if left >= start_time:
        return

    axis.axvspan(
        max(left, 0.0),
        min(right, start_time),
        color="#999999",
        alpha=0.09,
        linewidth=0,
        zorder=0,
    )


def save_figure(
    figure: plt.Figure,
    output_directory: Path,
    filename: str,
) -> None:
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_directory / filename,
        bbox_inches="tight",
    )


def project_trajectory_plane(
    data: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    target = (
        data[TARGET_COLUMNS]
        .to_numpy(dtype=float)
    )

    actual = (
        data[POSITION_COLUMNS]
        .to_numpy(dtype=float)
    )

    if target.shape[0] < 2:
        raise ValueError(
            "At least two trajectory samples are required."
        )

    origin = target.mean(axis=0)

    _, _, right_singular_vectors = (
        np.linalg.svd(
            target - origin,
            full_matrices=False,
        )
    )

    plane_basis = (
        right_singular_vectors[:2]
        .T
    )

    projected_target = (
        target - origin
    ) @ plane_basis

    projected_actual = (
        actual - origin
    ) @ plane_basis

    return (
        projected_target,
        projected_actual,
    )


def normalized_utilization(
    values: np.ndarray,
    bounds: Bounds,
) -> np.ndarray:
    center = (
        0.5
        *
        (
            bounds.lower
            +
            bounds.upper
        )
    )

    half_range = (
        0.5
        *
        (
            bounds.upper
            -
            bounds.lower
        )
    )

    return np.abs(
        (
            values - center
        )
        /
        half_range
    )


def calculate_utilizations(
    data: pd.DataFrame,
    limits: JointLimits,
) -> dict[str, np.ndarray]:
    return {
        "Position": normalized_utilization(
            data[JOINT_POSITION_COLUMNS]
            .to_numpy(dtype=float),
            limits.position,
        ),
        "Velocity": normalized_utilization(
            data[JOINT_VELOCITY_COLUMNS]
            .to_numpy(dtype=float),
            limits.velocity,
        ),
        "Acceleration": normalized_utilization(
            data[JOINT_ACCELERATION_COLUMNS]
            .to_numpy(dtype=float),
            limits.acceleration,
        ),
        "Torque": normalized_utilization(
            data[JOINT_TORQUE_COLUMNS]
            .to_numpy(dtype=float),
            limits.torque,
        ),
    }


def joint_centering_cost(
    data: pd.DataFrame,
    bounds: Bounds,
) -> np.ndarray:
    normalized_offset = normalized_utilization(
        data[JOINT_POSITION_COLUMNS]
        .to_numpy(dtype=float),
        bounds,
    )

    return np.sum(
        normalized_offset**2,
        axis=1,
    )


def plot_task_tracking(
    data: pd.DataFrame,
    output_directory: Path,
    start_time: float,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        layout="constrained",
    )

    trajectory_axis = axes[0, 0]
    tracking_axis = axes[0, 1]

    error_norm_axis = axes[1, 0]
    error_components_axis = axes[1, 1]

    window = analysis_window(
        data,
        start_time,
    )

    (
        target_plane,
        actual_plane,
    ) = project_trajectory_plane(
        window
    )

    trajectory_axis.plot(
        target_plane[:, 0],
        target_plane[:, 1],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=1.9,
        label="Target",
    )

    trajectory_axis.plot(
        actual_plane[:, 0],
        actual_plane[:, 1],
        color=PRIMARY_COLOR,
        label="QP control",
    )

    trajectory_axis.set_xlabel(
        "Trajectory-plane coordinate u [m]"
    )

    trajectory_axis.set_ylabel(
        "Trajectory-plane coordinate v [m]"
    )

    trajectory_axis.set_title(
        "End-effector trajectory"
    )

    trajectory_axis.set_aspect(
        "equal",
        adjustable="datalim",
    )

    trajectory_axis.legend()

    for index, coordinate in enumerate(
        ("x", "y", "z")
    ):
        color = JOINT_COLORS[index]

        tracking_axis.plot(
            data["time"],
            data[POSITION_COLUMNS[index]],
            color=color,
            label=f"Actual {coordinate}",
        )

        tracking_axis.plot(
            data["time"],
            data[TARGET_COLUMNS[index]],
            color=color,
            linestyle="--",
            alpha=0.72,
            label=f"Target {coordinate}",
        )

    tracking_axis.set_xlabel(
        "Time [s]"
    )

    tracking_axis.set_ylabel(
        "Cartesian position [m]"
    )

    tracking_axis.set_title(
        "Cartesian position tracking"
    )

    tracking_axis.legend(
        ncol=2,
        fontsize=8,
    )

    shade_startup(
        tracking_axis,
        start_time,
    )

    error_norm_axis.plot(
        window["time"],
        window["position_error_mm"],
        color=PRIMARY_COLOR,
    )

    error_norm_axis.set_xlabel(
        "Time [s]"
    )

    error_norm_axis.set_ylabel(
        "Position error [mm]"
    )

    error_norm_axis.set_title(
        r"Tracking error $\|p-p_d\|_2$"
    )

    for index, coordinate in enumerate(
        ("x", "y", "z")
    ):
        error_components_axis.plot(
            window["time"],
            window[
                f"position_error_{coordinate}_mm"
            ],
            color=JOINT_COLORS[index],
            label=coordinate,
        )

    error_components_axis.axhline(
        0.0,
        color=TARGET_COLOR,
        linewidth=0.8,
    )

    error_components_axis.set_xlabel(
        "Time [s]"
    )

    error_components_axis.set_ylabel(
        "Signed position error [mm]"
    )

    error_components_axis.set_title(
        "Cartesian error components"
    )

    error_components_axis.legend(
        ncol=3
    )

    figure.suptitle(
        "FR3 inverse-dynamics QP: "
        "Cartesian task tracking",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_task_tracking.png",
    )


def plot_redundancy_comparison(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    figure, axes = plt.subplot_mosaic(
        [
            ["position", "orientation"],
            ["centering", "joint4_acceleration"],
            ["acceleration_utilization", "acceleration_utilization"],
        ],
        figsize=(14, 12),
        layout="constrained",
    )

    error_axis = axes["position"]
    orientation_axis = axes["orientation"]
    centering_axis = axes["centering"]
    acceleration_axis = axes["joint4_acceleration"]
    utilization_axis = axes["acceleration_utilization"]

    qp_window = analysis_window(
        qp_data,
        start_time,
    )

    redundancy_window = analysis_window(
        redundancy_data,
        start_time,
    )

    for data, color, label in (
        (
            redundancy_window,
            SECONDARY_COLOR,
            "DLS redundancy",
        ),
        (
            qp_window,
            PRIMARY_COLOR,
            "Inverse-dynamics QP",
        ),
    ):
        rms_error = np.sqrt(
            np.mean(
                data["position_error_mm"]**2
            )
        )

        error_axis.plot(
            data["time"],
            data["position_error_mm"],
            color=color,
            label=(
                f"{label} "
                f"(RMS {rms_error:.2f} mm)"
            ),
        )

    error_axis.set_xlabel("Time [s]")
    error_axis.set_ylabel("Position error [mm]")
    error_axis.set_title(
        r"Tracking error $\|p-p_d\|_2$"
    )
    error_axis.set_ylim(bottom=0.0)
    error_axis.legend()

    for data, color, label in (
        (
            redundancy_window,
            SECONDARY_COLOR,
            "DLS redundancy",
        ),
        (
            qp_window,
            PRIMARY_COLOR,
            "Inverse-dynamics QP",
        ),
    ):
        rms_error = np.sqrt(
            np.mean(
                data["orientation_error_deg"]**2
            )
        )

        orientation_axis.plot(
            data["time"],
            data["orientation_error_deg"],
            color=color,
            label=(
                f"{label} "
                f"(RMS {rms_error:.2f}°)"
            ),
        )

    orientation_axis.set_xlabel("Time [s]")
    orientation_axis.set_ylabel("Orientation error [deg]")
    orientation_axis.set_title(
        r"Orientation error $\|e_R\|_2$"
    )
    orientation_axis.set_ylim(bottom=0.0)
    orientation_axis.legend()

    centering_axis.plot(
        redundancy_data["time"],
        joint_centering_cost(
            redundancy_data,
            limits.position,
        ),
        color=SECONDARY_COLOR,
        label="DLS redundancy",
    )

    centering_axis.plot(
        qp_data["time"],
        joint_centering_cost(
            qp_data,
            limits.position,
        ),
        color=PRIMARY_COLOR,
        label="Inverse-dynamics QP",
    )

    centering_axis.set_xlabel("Time [s]")
    centering_axis.set_ylabel("Joint-centering cost")
    centering_axis.set_title("Redundancy objective")
    centering_axis.set_ylim(bottom=0.0)
    centering_axis.legend()

    shade_startup(
        centering_axis,
        start_time,
    )

    joint_index = 3

    acceleration_axis.plot(
        redundancy_data["time"],
        redundancy_data[
            ACTUAL_JOINT_ACCELERATION_COLUMNS[joint_index]
        ],
        color=SECONDARY_COLOR,
        label="DLS redundancy",
    )

    acceleration_axis.plot(
        qp_data["time"],
        qp_data[
            ACTUAL_JOINT_ACCELERATION_COLUMNS[joint_index]
        ],
        color=PRIMARY_COLOR,
        label="Inverse-dynamics QP",
    )

    acceleration_axis.axhline(
        limits.acceleration.lower[joint_index],
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.0,
        label="Acceleration limits",
    )

    acceleration_axis.axhline(
        limits.acceleration.upper[joint_index],
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.0,
    )

    acceleration_axis.set_xlabel("Time [s]")
    acceleration_axis.set_ylabel(
        "Actual joint acceleration [rad/s²]"
    )
    acceleration_axis.set_title("Joint 4 acceleration")
    acceleration_axis.legend()

    shade_startup(
        acceleration_axis,
        start_time,
    )

    qp_acceleration_utilization = normalized_utilization(
        qp_data[ACTUAL_JOINT_ACCELERATION_COLUMNS]
        .to_numpy(dtype=float),
        limits.acceleration,
    )

    redundancy_acceleration_utilization = normalized_utilization(
        redundancy_data[ACTUAL_JOINT_ACCELERATION_COLUMNS]
        .to_numpy(dtype=float),
        limits.acceleration,
    )

    joint_indices = np.arange(JOINT_COUNT)
    bar_width = 0.36

    utilization_axis.bar(
        joint_indices - 0.5 * bar_width,
        100.0
        * np.max(
            redundancy_acceleration_utilization,
            axis=0,
        ),
        width=bar_width,
        color=SECONDARY_COLOR,
        label="DLS redundancy",
    )

    utilization_axis.bar(
        joint_indices + 0.5 * bar_width,
        100.0
        * np.max(
            qp_acceleration_utilization,
            axis=0,
        ),
        width=bar_width,
        color=PRIMARY_COLOR,
        label="Inverse-dynamics QP",
    )

    utilization_axis.axhline(
        100.0,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.0,
        label="Acceleration limit",
    )

    utilization_axis.set_xticks(
        joint_indices,
        [
            f"J{index}"
            for index in range(1, JOINT_COUNT + 1)
        ],
    )

    utilization_axis.set_xlabel("Joint")
    utilization_axis.set_ylabel(
        "Peak actual acceleration utilization [%]"
    )
    utilization_axis.set_title(
        "Acceleration-limit comparison (all samples)"
    )
    utilization_axis.set_ylim(bottom=0.0)
    utilization_axis.legend()

    figure.suptitle(
        "FR3 control comparison: "
        "DLS redundancy vs inverse-dynamics QP",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_redundancy_comparison.png",
    )


def plot_joint_constraints(
    data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    figure, axes = plt.subplots(
        JOINT_COUNT,
        4,
        figsize=(19, 15),
        sharex=True,
        layout="constrained",
    )

    groups = [
        (
            "Position [rad]",
            JOINT_POSITION_COLUMNS,
            limits.position,
        ),
        (
            "Velocity [rad/s]",
            JOINT_VELOCITY_COLUMNS,
            limits.velocity,
        ),
        (
            "Acceleration [rad/s²]",
            JOINT_ACCELERATION_COLUMNS,
            limits.acceleration,
        ),
        (
            "Torque [Nm]",
            JOINT_TORQUE_COLUMNS,
            limits.torque,
        ),
    ]

    time = data["time"].to_numpy(
        dtype=float
    )

    for joint_index in range(JOINT_COUNT):
        for group_index, (
            title,
            columns,
            bounds,
        ) in enumerate(groups):
            axis = axes[
                joint_index,
                group_index,
            ]

            values = (
                data[columns[joint_index]]
                .to_numpy(dtype=float)
            )

            lower = bounds.lower[
                joint_index
            ]

            upper = bounds.upper[
                joint_index
            ]

            axis.axhspan(
                lower,
                upper,
                color=SUCCESS_COLOR,
                alpha=0.055,
            )

            axis.axhline(
                lower,
                color=LIMIT_COLOR,
                linestyle="--",
                linewidth=0.9,
            )

            axis.axhline(
                upper,
                color=LIMIT_COLOR,
                linestyle="--",
                linewidth=0.9,
            )

            axis.plot(
                time,
                values,
                color=JOINT_COLORS[
                    joint_index
                ],
                linewidth=1.3,
            )

            violated = (
                (
                    values
                    <
                    lower - VIOLATION_TOLERANCE
                )
                |
                (
                    values
                    >
                    upper + VIOLATION_TOLERANCE
                )
            )

            if np.any(violated):
                axis.scatter(
                    time[violated],
                    values[violated],
                    color=LIMIT_COLOR,
                    s=12,
                    zorder=5,
                )

            if joint_index == 0:
                axis.set_title(title)

            if group_index == 0:
                axis.set_ylabel(
                    rf"Joint $q_{{{joint_index + 1}}}$"
                )

            if joint_index == JOINT_COUNT - 1:
                axis.set_xlabel(
                    "Time [s]"
                )

            shade_startup(
                axis,
                start_time,
            )

    figure.suptitle(
        "FR3 joint trajectories against "
        "position, velocity, acceleration "
        "and torque limits",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_joint_constraints.png",
    )


def plot_constraint_utilization(
    data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    window = analysis_window(
        data,
        start_time,
    )

    utilizations = calculate_utilizations(
        window,
        limits,
    )

    labels = list(utilizations)

    peak_matrix = np.vstack(
        [
            100.0 * values.max(axis=0)
            for values in utilizations.values()
        ]
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
        layout="constrained",
    )

    heatmap_axis = axes[0, 0]
    timeline_axis = axes[0, 1]

    torque_axis = axes[1, 0]
    event_axis = axes[1, 1]

    colormap = (
        LinearSegmentedColormap.from_list(
            "constraint_utilization",
            [
                "#e9f4eb",
                "#80b995",
                "#f1c766",
                "#c95d63",
            ],
        )
    )

    image = heatmap_axis.imshow(
        peak_matrix,
        aspect="auto",
        cmap=colormap,
        vmin=0.0,
        vmax=max(
            100.0,
            min(
                150.0,
                float(peak_matrix.max()),
            ),
        ),
    )

    heatmap_axis.set_xticks(
        range(JOINT_COUNT),
        [
            f"J{index}"
            for index in range(1, 8)
        ],
    )

    heatmap_axis.set_yticks(
        range(len(labels)),
        labels,
    )

    heatmap_axis.set_title(
        "Peak constraint utilization [%]"
    )

    heatmap_axis.grid(False)

    for row in range(
        peak_matrix.shape[0]
    ):
        for column in range(
            peak_matrix.shape[1]
        ):
            value = peak_matrix[
                row,
                column,
            ]

            heatmap_axis.text(
                column,
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value >= 110.0
                    else "#1f2937"
                ),
                fontsize=9,
                fontweight="semibold",
            )

    figure.colorbar(
        image,
        ax=heatmap_axis,
        label="Peak utilization [%]",
    )

    for index, (
        label,
        values,
    ) in enumerate(
        utilizations.items()
    ):
        timeline_axis.plot(
            window["time"],
            100.0 * values.max(axis=1),
            color=JOINT_COLORS[index],
            label=label,
        )

    timeline_axis.axhline(
        100.0,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="Constraint limit",
    )

    timeline_axis.set_xlabel(
        "Time [s]"
    )

    timeline_axis.set_ylabel(
        "Maximum utilization [%]"
    )

    timeline_axis.set_title(
        "Most-loaded joint in each "
        "constraint group"
    )

    timeline_axis.legend(
        ncol=2,
        fontsize=8,
    )

    torque_peaks = (
        100.0
        *
        utilizations["Torque"].max(
            axis=0
        )
    )

    torque_axis.bar(
        np.arange(JOINT_COUNT),
        torque_peaks,
        color=JOINT_COLORS,
        width=0.68,
    )

    torque_axis.axhline(
        100.0,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.2,
    )

    torque_axis.set_xticks(
        range(JOINT_COUNT),
        [
            f"J{index}"
            for index in range(1, 8)
        ],
    )

    torque_axis.set_ylabel(
        "Peak torque utilization [%]"
    )

    torque_axis.set_title(
        "Peak torque demand per joint"
    )

    near_counts = [
        int(
            np.count_nonzero(
                values
                >=
                NEAR_LIMIT_THRESHOLD
            )
        )
        for values in utilizations.values()
    ]

    violation_counts = [
        int(
            np.count_nonzero(
                values
                >
                1.0 + VIOLATION_TOLERANCE
            )
        )
        for values in utilizations.values()
    ]

    locations = np.arange(
        len(labels)
    )

    event_axis.bar(
        locations - 0.19,
        near_counts,
        width=0.38,
        label="At least 95%",
    )

    event_axis.bar(
        locations + 0.19,
        violation_counts,
        width=0.38,
        color=LIMIT_COLOR,
        label="Above 100%",
    )

    event_axis.set_xticks(
        locations,
        labels,
        rotation=15,
    )

    event_axis.set_ylabel(
        "Joint-sample count"
    )

    event_axis.set_title(
        "Near-limit and violating samples"
    )

    event_axis.legend()

    figure.suptitle(
        "FR3 inverse-dynamics QP: "
        "constraint activity and actuator demand",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_constraint_utilization.png",
    )


def plot_jacobian_diagnostics(
    data: pd.DataFrame,
    output_directory: Path,
    start_time: float,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        sharex=True,
        layout="constrained",
    )

    minimum_axis = axes[0, 0]
    maximum_axis = axes[0, 1]

    condition_axis = axes[1, 0]
    manipulability_axis = axes[1, 1]

    minimum_axis.plot(
        data["time"],
        data["min_singular_value"],
        color=PRIMARY_COLOR,
    )

    minimum_axis.axhline(
        0.0,
        color=TARGET_COLOR,
        linestyle=":",
        linewidth=1.0,
    )

    minimum_axis.set_ylabel(
        "Minimum singular value"
    )

    minimum_axis.set_title(
        r"Smallest singular value $\sigma_{\min}$"
    )

    maximum_axis.plot(
        data["time"],
        data["max_singular_value"],
        color=SECONDARY_COLOR,
    )

    maximum_axis.set_ylabel(
        "Maximum singular value"
    )

    maximum_axis.set_title(
        r"Largest singular value $\sigma_{\max}$"
    )

    condition = (
        data["condition_number"]
        .to_numpy(dtype=float)
    )

    finite_condition = (
        np.isfinite(condition)
        &
        (condition > 0.0)
    )

    if np.any(finite_condition):
        condition_axis.plot(
            data.loc[
                finite_condition,
                "time",
            ],
            data.loc[
                finite_condition,
                "condition_number",
            ],
            color=PRIMARY_COLOR,
        )

        condition_axis.set_yscale(
            "log"
        )

    condition_axis.set_xlabel(
        "Time [s]"
    )

    condition_axis.set_ylabel(
        "Condition number"
    )

    condition_axis.set_title(
        r"Jacobian condition number $\kappa(J)$"
    )

    manipulability_axis.plot(
        data["time"],
        data["manipulability"],
        color=SUCCESS_COLOR,
    )

    manipulability_axis.set_xlabel(
        "Time [s]"
    )

    manipulability_axis.set_ylabel(
        "Manipulability"
    )

    manipulability_axis.set_title(
        r"Yoshikawa manipulability $w(J)$"
    )

    for axis in axes.flat:
        shade_startup(
            axis,
            start_time,
        )

    figure.suptitle(
        "FR3 inverse-dynamics QP: "
        "Jacobian singularity diagnostics",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_jacobian_diagnostics.png",
    )


def plot_solver_and_effort(
    data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    window = analysis_window(
        data,
        start_time,
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        layout="constrained",
    )

    status_axis = axes[0, 0]
    distribution_axis = axes[0, 1]

    torque_axis = axes[1, 0]
    power_axis = axes[1, 1]

    status = (
        data["solver_succeeded"]
        .to_numpy(dtype=int)
    )

    status_axis.step(
        data["time"],
        status,
        where="post",
        color=SUCCESS_COLOR,
    )

    failed = status == 0

    if np.any(failed):
        status_axis.scatter(
            data.loc[
                failed,
                "time",
            ],
            status[failed],
            color=LIMIT_COLOR,
            s=20,
            zorder=4,
            label="Failure",
        )

        status_axis.legend()

    status_axis.set_ylim(
        -0.15,
        1.15,
    )

    status_axis.set_yticks(
        [0, 1],
        ["Failed", "Solved"],
    )

    status_axis.set_xlabel(
        "Time [s]"
    )

    status_axis.set_title(
        "QP solver status"
    )

    shade_startup(
        status_axis,
        start_time,
    )

    errors = (
        window["position_error_mm"]
        .to_numpy(dtype=float)
    )

    distribution_axis.hist(
        errors,
        bins=min(
            35,
            max(
                8,
                int(
                    np.sqrt(errors.size)
                ),
            ),
        ),
        color=PRIMARY_COLOR,
        alpha=0.85,
    )

    distribution_axis.axvline(
        float(
            np.percentile(
                errors,
                95,
            )
        ),
        color=LIMIT_COLOR,
        linestyle="--",
        label="95th percentile",
    )

    distribution_axis.set_xlabel(
        "Tracking error [mm]"
    )

    distribution_axis.set_ylabel(
        "Sample count"
    )

    distribution_axis.set_title(
        "Steady-state tracking "
        "error distribution"
    )

    distribution_axis.legend()

    torque = (
        window[JOINT_TORQUE_COLUMNS]
        .to_numpy(dtype=float)
    )

    rms_torque = np.sqrt(
        np.mean(
            torque**2,
            axis=0,
        )
    )

    peak_torque = np.max(
        np.abs(torque),
        axis=0,
    )

    locations = np.arange(
        JOINT_COUNT
    )

    torque_axis.bar(
        locations - 0.19,
        rms_torque,
        width=0.38,
        label="RMS",
    )

    torque_axis.bar(
        locations + 0.19,
        peak_torque,
        width=0.38,
        color=SECONDARY_COLOR,
        label="Peak absolute",
    )

    torque_axis.scatter(
        locations,
        np.maximum(
            np.abs(
                limits.torque.lower
            ),
            np.abs(
                limits.torque.upper
            ),
        ),
        color=LIMIT_COLOR,
        marker="_",
        s=190,
        linewidths=2.0,
        label="Torque limit",
    )

    torque_axis.set_xticks(
        locations,
        [
            f"J{index}"
            for index in range(1, 8)
        ],
    )

    torque_axis.set_ylabel(
        "Torque [Nm]"
    )

    torque_axis.set_title(
        "Joint torque demand"
    )

    torque_axis.legend(
        ncol=2,
        fontsize=8,
    )

    power_axis.plot(
        window["time"],
        window["mechanical_power_w"],
        color=PRIMARY_COLOR,
    )

    power_axis.axhline(
        0.0,
        color=TARGET_COLOR,
        linewidth=0.8,
    )

    power_axis.set_xlabel(
        "Time [s]"
    )

    power_axis.set_ylabel(
        "Signed joint mechanical power [W]"
    )

    power_axis.set_title(
        r"Joint mechanical power "
        r"$\sum_i \tau_i \dot q_i$"
    )

    figure.suptitle(
        "FR3 inverse-dynamics QP: "
        "solver outcome and control effort",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        output_directory,
        "qp_solver_and_effort.png",
    )


def save_summaries(
    data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    window = analysis_window(
        data,
        start_time,
    )

    utilizations = calculate_utilizations(
        window,
        limits,
    )

    tracking_error = (
        window["position_error_mm"]
        .to_numpy(dtype=float)
    )
    orientation_error = (
        window["orientation_error_deg"]
        .to_numpy(dtype=float)
    )

    condition = (
        window["condition_number"]
        .to_numpy(dtype=float)
    )

    finite_condition = condition[
        np.isfinite(condition)
    ]

    combined_utilization = np.stack(
        list(
            utilizations.values()
        ),
        axis=0,
    )

    any_violation = np.any(
        combined_utilization
        >
        1.0 + VIOLATION_TOLERANCE,
        axis=(0, 2),
    )

    summary = pd.DataFrame(
        {
            "metric": [
                "Logged samples",
                "Analysis samples",
                "Solver success rate [%]",
                "RMS tracking error [mm]",
                "95th-percentile tracking error [mm]",
                "Maximum tracking error [mm]",
                "RMS orientation error [deg]",
                "Maximum orientation error [deg]",
                "Peak position utilization [%]",
                "Peak velocity utilization [%]",
                "Peak acceleration utilization [%]",
                "Peak torque utilization [%]",
                "Samples with any constraint violation",
                "Minimum singular value",
                "Median condition number",
                "Mean manipulability",
                "Mean absolute mechanical power [W]",
            ],
            "value": [
                len(data),
                len(window),
                100.0
                *
                data["solver_succeeded"].mean(),
                float(
                    np.sqrt(
                        np.mean(
                            tracking_error**2
                        )
                    )
                ),
                float(
                    np.percentile(
                        tracking_error,
                        95,
                    )
                ),
                float(
                    np.max(
                        tracking_error
                    )
                ),
                float(
                    np.sqrt(
                        np.mean(
                            orientation_error**2
                        )
                    )
                ),
                float(
                    np.max(
                        orientation_error
                    )
                ),
                100.0
                *
                float(
                    np.max(
                        utilizations["Position"]
                    )
                ),
                100.0
                *
                float(
                    np.max(
                        utilizations["Velocity"]
                    )
                ),
                100.0
                *
                float(
                    np.max(
                        utilizations["Acceleration"]
                    )
                ),
                100.0
                *
                float(
                    np.max(
                        utilizations["Torque"]
                    )
                ),
                int(
                    np.count_nonzero(
                        any_violation
                    )
                ),
                float(
                    window["min_singular_value"]
                    .min()
                ),
                (
                    float(
                        np.median(
                            finite_condition
                        )
                    )
                    if finite_condition.size
                    else np.inf
                ),
                float(
                    window["manipulability"]
                    .mean()
                ),
                float(
                    np.mean(
                        np.abs(
                            window["mechanical_power_w"]
                        )
                    )
                ),
            ],
        }
    )

    torque = (
        window[JOINT_TORQUE_COLUMNS]
        .to_numpy(dtype=float)
    )

    joint_summary = pd.DataFrame(
        {
            "joint": [
                f"J{index}"
                for index in range(1, 8)
            ],
            "peak_position_utilization_pct": (
                100.0
                *
                utilizations["Position"].max(
                    axis=0
                )
            ),
            "peak_velocity_utilization_pct": (
                100.0
                *
                utilizations["Velocity"].max(
                    axis=0
                )
            ),
            "peak_acceleration_utilization_pct": (
                100.0
                *
                utilizations["Acceleration"].max(
                    axis=0
                )
            ),
            "peak_torque_utilization_pct": (
                100.0
                *
                utilizations["Torque"].max(
                    axis=0
                )
            ),
            "rms_torque_nm": (
                np.sqrt(
                    np.mean(
                        torque**2,
                        axis=0,
                    )
                )
            ),
            "peak_absolute_torque_nm": (
                np.max(
                    np.abs(torque),
                    axis=0,
                )
            ),
        }
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        output_directory / "qp_summary.csv",
        index=False,
    )

    joint_summary.to_csv(
        output_directory / "qp_joint_summary.csv",
        index=False,
    )

    print(
        "\nQP experiment summary "
        f"(analysis starts at {start_time:.1f} s):\n"
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.5g}"
            ),
        )
    )

    print(
        "\nPer-joint summary:\n"
    )

    print(
        joint_summary.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4g}"
            ),
        )
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze FR3 inverse-dynamics "
            "QP experiment logs."
        )
    )

    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=(
            "Path to the QP experiment CSV log."
        ),
    )

    parser.add_argument(
        "--redundancy-csv",
        type=Path,
        default=DEFAULT_REDUNDANCY_LOG_PATH,
        help=(
            "Path to the damped-least-squares "
            "redundancy experiment CSV log."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for generated figures "
            "and summary tables."
        ),
    )

    parser.add_argument(
        "--limits-json",
        type=Path,
        default=None,
        help=(
            "JSON file containing the exact "
            "limits used by the controller."
        ),
    )

    parser.add_argument(
        "--analysis-start",
        type=float,
        default=5.0,
        help=(
            "Time after which steady-state "
            "statistics are calculated."
        ),
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help=(
            "Save figures without opening "
            "interactive plot windows."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    configure_plot_style()

    data = load_experiment(
        args.csv_path
    )

    redundancy_data = load_redundancy_experiment(
        args.redundancy_csv
    )

    limits = load_joint_limits(
        args.limits_json
    )

    output_directory = (
        args.output_dir
        or
        args.csv_path.parent
    )

    if args.limits_json is None:
        print(
            "Using joint position limits from the MuJoCo XML. "
            "Provide --limits-json when your MuJoCo "
            "model or controller uses different bounds."
        )

    plot_task_tracking(
        data,
        output_directory,
        args.analysis_start,
    )

    plot_redundancy_comparison(
        data,
        redundancy_data,
        limits,
        output_directory,
        args.analysis_start,
    )

    plot_joint_constraints(
        data,
        limits,
        output_directory,
        args.analysis_start,
    )

    plot_constraint_utilization(
        data,
        limits,
        output_directory,
        args.analysis_start,
    )

    plot_jacobian_diagnostics(
        data,
        output_directory,
        args.analysis_start,
    )

    plot_solver_and_effort(
        data,
        limits,
        output_directory,
        args.analysis_start,
    )

    save_summaries(
        data,
        limits,
        output_directory,
        args.analysis_start,
    )

    print(
        "\nSaved figures and summaries to: "
        f"{output_directory.resolve()}"
    )

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
