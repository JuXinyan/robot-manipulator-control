from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIRECTORY = PROJECT_ROOT / "logs" / "redundancy"

DISABLED_PATH = LOG_DIRECTORY / "redundancy_disabled.csv"
ENABLED_PATH = LOG_DIRECTORY / "redundancy_enabled.csv"

POSITION_COLUMNS = [
    "T_03",
    "T_13",
    "T_23",
]

TARGET_COLUMNS = [
    "cartesian_target1",
    "cartesian_target2",
    "cartesian_target3",
]

JOINT_COLUMNS = [
    f"current_q{index}"
    for index in range(1, 8)
]

DIAGNOSTIC_COLUMNS = [
    "min_singular_value",
    "max_singular_value",
    "condition_number",
    "manipulability",
]

JOINT_LIMIT_CENTERS = np.array(
    [0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307, 0.0],
    dtype=float,
)

ANALYSIS_START_TIME = 5.0

DISABLED_COLOR = "#4477AA"
ENABLED_COLOR = "#EE7733"
TARGET_COLOR = "#333333"
CENTER_COLOR = "#CC6677"

DISABLED_LABEL = "Without redundancy"
ENABLED_LABEL = "With redundancy"


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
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


def load_experiment(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing experiment log: {path}\n"
            "Run both redundancy experiments first."
        )

    data = pd.read_csv(path)

    required_columns = [
        "time",
        *POSITION_COLUMNS,
        *TARGET_COLUMNS,
        *JOINT_COLUMNS,
        "centering_cost",
        *DIAGNOSTIC_COLUMNS,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{path.name} is missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError(
            f"{path.name} does not contain any experiment samples."
        )

    data = (
        data.sort_values("time")
        .reset_index(drop=True)
    )

    actual_position = data[POSITION_COLUMNS].to_numpy(dtype=float)
    target_position = data[TARGET_COLUMNS].to_numpy(dtype=float)

    data["position_error_mm"] = (
        np.linalg.norm(
            actual_position - target_position,
            axis=1,
        )
        * 1000.0
    )

    return data


def analysis_window(data: pd.DataFrame) -> pd.DataFrame:
    selected = data.loc[
        data["time"] >= ANALYSIS_START_TIME
    ]

    if selected.empty:
        return data

    return selected


def shade_startup(axis: plt.Axes) -> None:
    left, right = axis.get_xlim()

    if left >= ANALYSIS_START_TIME:
        return

    axis.axvspan(
        max(left, 0.0),
        min(right, ANALYSIS_START_TIME),
        color="#999999",
        alpha=0.10,
        linewidth=0,
        zorder=0,
    )


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    figure.savefig(
        LOG_DIRECTORY / filename,
        bbox_inches="tight",
    )


def project_to_trajectory_plane(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    enabled_window = analysis_window(enabled)
    disabled_window = analysis_window(disabled)

    target_positions = enabled_window[TARGET_COLUMNS].to_numpy(
        dtype=float
    )

    if target_positions.shape[0] < 2:
        raise ValueError(
            "At least two trajectory samples are required "
            "to construct the trajectory plane."
        )

    plane_origin = target_positions.mean(axis=0)

    centered_targets = target_positions - plane_origin

    _, _, right_singular_vectors = np.linalg.svd(
        centered_targets,
        full_matrices=False,
    )

    plane_basis = right_singular_vectors[:2].T

    projected_target = (
        target_positions - plane_origin
    ) @ plane_basis

    projected_disabled = (
        disabled_window[POSITION_COLUMNS].to_numpy(dtype=float)
        - plane_origin
    ) @ plane_basis

    projected_enabled = (
        enabled_window[POSITION_COLUMNS].to_numpy(dtype=float)
        - plane_origin
    ) @ plane_basis

    return (
        projected_target,
        projected_disabled,
        projected_enabled,
    )


def plot_task_and_cost(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        layout="constrained",
    )

    trajectory_axis = axes[0, 0]
    tracking_axis = axes[0, 1]
    error_axis = axes[1, 0]
    cost_axis = axes[1, 1]

    (
        projected_target,
        projected_disabled,
        projected_enabled,
    ) = project_to_trajectory_plane(
        disabled,
        enabled,
    )

    trajectory_axis.plot(
        projected_target[:, 0],
        projected_target[:, 1],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=2.0,
        label="Target trajectory",
    )

    trajectory_axis.plot(
        projected_disabled[:, 0],
        projected_disabled[:, 1],
        color=DISABLED_COLOR,
        alpha=0.85,
        label=DISABLED_LABEL,
    )

    trajectory_axis.plot(
        projected_enabled[:, 0],
        projected_enabled[:, 1],
        color=ENABLED_COLOR,
        alpha=0.85,
        label=ENABLED_LABEL,
    )

    trajectory_axis.set_xlabel("Trajectory-plane coordinate u [m]")
    trajectory_axis.set_ylabel("Trajectory-plane coordinate v [m]")
    trajectory_axis.set_title("End-effector trajectory")
    trajectory_axis.set_aspect("equal", adjustable="datalim")
    trajectory_axis.legend()

    tracking_axis.plot(
        enabled["time"],
        enabled["cartesian_target2"],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=1.8,
        label="Target y",
    )

    tracking_axis.plot(
        disabled["time"],
        disabled["T_13"],
        color=DISABLED_COLOR,
        label=DISABLED_LABEL,
    )

    tracking_axis.plot(
        enabled["time"],
        enabled["T_13"],
        color=ENABLED_COLOR,
        label=ENABLED_LABEL,
    )

    tracking_axis.set_xlabel("Time [s]")
    tracking_axis.set_ylabel("End-effector y [m]")
    tracking_axis.set_title("Cartesian trajectory tracking")
    tracking_axis.legend()
    shade_startup(tracking_axis)

    disabled_window = analysis_window(disabled)
    enabled_window = analysis_window(enabled)

    error_axis.plot(
        disabled_window["time"],
        disabled_window["position_error_mm"],
        color=DISABLED_COLOR,
        label=DISABLED_LABEL,
    )

    error_axis.plot(
        enabled_window["time"],
        enabled_window["position_error_mm"],
        color=ENABLED_COLOR,
        label=ENABLED_LABEL,
    )

    error_axis.set_xlabel("Time [s]")
    error_axis.set_ylabel("Position error [mm]")
    error_axis.set_title("Cartesian tracking error")
    error_axis.legend()

    cost_axis.plot(
        disabled["time"],
        disabled["centering_cost"],
        color=DISABLED_COLOR,
        label=DISABLED_LABEL,
    )

    cost_axis.plot(
        enabled["time"],
        enabled["centering_cost"],
        color=ENABLED_COLOR,
        label=ENABLED_LABEL,
    )

    cost_axis.set_xlabel("Time [s]")
    cost_axis.set_ylabel("Joint-centering cost")
    cost_axis.set_title("Null-space secondary objective")
    cost_axis.legend()
    shade_startup(cost_axis)

    figure.suptitle(
        "FR3 redundancy resolution: task performance and posture",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        "redundancy_task_comparison.png",
    )


def plot_jacobian_diagnostics(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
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

    for data, color, label in [
        (disabled, DISABLED_COLOR, DISABLED_LABEL),
        (enabled, ENABLED_COLOR, ENABLED_LABEL),
    ]:
        minimum_axis.plot(
            data["time"],
            data["min_singular_value"],
            color=color,
            label=label,
        )

        maximum_axis.plot(
            data["time"],
            data["max_singular_value"],
            color=color,
            label=label,
        )

        finite_condition = (
            np.isfinite(data["condition_number"])
            & (data["condition_number"] > 0.0)
        )

        condition_axis.plot(
            data.loc[finite_condition, "time"],
            data.loc[finite_condition, "condition_number"],
            color=color,
            label=label,
        )

        manipulability_axis.plot(
            data["time"],
            data["manipulability"],
            color=color,
            label=label,
        )

    minimum_axis.axhline(
        0.0,
        color=TARGET_COLOR,
        linestyle=":",
        linewidth=1.0,
        alpha=0.7,
    )

    minimum_axis.set_ylabel("Minimum singular value")
    minimum_axis.set_title(
        r"Smallest singular value $\sigma_{\min}$"
    )
    minimum_axis.legend()

    maximum_axis.set_ylabel("Maximum singular value")
    maximum_axis.set_title(
        r"Largest singular value $\sigma_{\max}$"
    )
    maximum_axis.legend()

    condition_axis.set_xlabel("Time [s]")
    condition_axis.set_ylabel("Condition number")
    condition_axis.set_title(
        r"Jacobian condition number $\kappa(J)$"
    )

    has_positive_finite_condition = any(
        np.any(
            np.isfinite(data["condition_number"])
            & (data["condition_number"] > 0.0)
        )
        for data in (disabled, enabled)
    )

    if has_positive_finite_condition:
        condition_axis.set_yscale("log")

    condition_axis.legend()

    manipulability_axis.set_xlabel("Time [s]")
    manipulability_axis.set_ylabel("Manipulability")
    manipulability_axis.set_title(
        r"Yoshikawa manipulability $w(J)$"
    )
    manipulability_axis.legend()

    for axis in axes.flat:
        shade_startup(axis)

    figure.suptitle(
        "FR3 Jacobian singularity diagnostics",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        "redundancy_jacobian_diagnostics.png",
    )


def plot_joint_positions(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(
        7,
        1,
        figsize=(12, 14),
        sharex=True,
        layout="constrained",
    )

    for index, (axis, joint_column) in enumerate(
        zip(axes, JOINT_COLUMNS),
    ):
        axis.plot(
            disabled["time"],
            disabled[joint_column],
            color=DISABLED_COLOR,
            label=DISABLED_LABEL,
        )

        axis.plot(
            enabled["time"],
            enabled[joint_column],
            color=ENABLED_COLOR,
            label=ENABLED_LABEL,
        )

        axis.axhline(
            JOINT_LIMIT_CENTERS[index],
            color=CENTER_COLOR,
            linestyle="--",
            linewidth=1.1,
            label="Joint-limit center" if index == 0 else None,
        )

        axis.set_ylabel(
            rf"$q_{{{index + 1}}}$ [rad]"
        )

        shade_startup(axis)

    axes[0].legend(
        loc="upper right",
        ncol=3,
    )

    axes[-1].set_xlabel("Time [s]")

    figure.suptitle(
        "FR3 joint configurations and joint-limit centers",
        fontsize=14,
        fontweight="semibold",
    )

    save_figure(
        figure,
        "redundancy_joint_positions.png",
    )


def root_mean_square(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)

    return float(
        np.sqrt(
            np.mean(array**2)
        )
    )


def finite_median(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    finite_values = array[np.isfinite(array)]

    if finite_values.size == 0:
        return float("inf")

    return float(
        np.median(finite_values)
    )


def print_experiment_summary(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> None:
    disabled_window = analysis_window(disabled)
    enabled_window = analysis_window(enabled)

    summary = pd.DataFrame(
        {
            DISABLED_LABEL: [
                root_mean_square(
                    disabled_window["position_error_mm"]
                ),
                disabled_window["centering_cost"].mean(),
                disabled_window["min_singular_value"].min(),
                disabled_window["min_singular_value"].mean(),
                finite_median(
                    disabled_window["condition_number"]
                ),
                disabled_window["manipulability"].mean(),
            ],
            ENABLED_LABEL: [
                root_mean_square(
                    enabled_window["position_error_mm"]
                ),
                enabled_window["centering_cost"].mean(),
                enabled_window["min_singular_value"].min(),
                enabled_window["min_singular_value"].mean(),
                finite_median(
                    enabled_window["condition_number"]
                ),
                enabled_window["manipulability"].mean(),
            ],
        },
        index=[
            "RMS tracking error [mm]",
            "Mean centering cost",
            "Worst minimum singular value",
            "Mean minimum singular value",
            "Median condition number",
            "Mean manipulability",
        ],
    )

    print(
        "\n"
        f"Experiment summary "
        f"(samples after {ANALYSIS_START_TIME:.1f} s):\n"
    )

    print(
        summary.to_string(
            float_format=lambda value: f"{value:.6g}",
        )
    )


def main() -> None:
    configure_plot_style()

    disabled = load_experiment(DISABLED_PATH)
    enabled = load_experiment(ENABLED_PATH)

    plot_task_and_cost(
        disabled,
        enabled,
    )

    plot_jacobian_diagnostics(
        disabled,
        enabled,
    )

    plot_joint_positions(
        disabled,
        enabled,
    )

    print_experiment_summary(
        disabled,
        enabled,
    )

    print(
        f"\nSaved figures to: {LOG_DIRECTORY}"
    )

    plt.show()


if __name__ == "__main__":
    main()