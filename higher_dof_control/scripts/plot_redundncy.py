from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIRECTORY = PROJECT_ROOT / "logs" / "redundancy"

DISABLED_PATH = LOG_DIRECTORY / "redundancy_disabled.csv"
MOORE_PENROSE_PATH = LOG_DIRECTORY / "redundancy_enabled.csv"
DAMPED_LEAST_SQUARES_PATH = (
    LOG_DIRECTORY / "redundancy_damped_least_squares.csv"
)

POSITION_COLUMNS = ["T_03", "T_13", "T_23"]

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
MOORE_PENROSE_COLOR = "#EE7733"
DAMPED_LEAST_SQUARES_COLOR = "#228833"

TARGET_COLOR = "#333333"
CENTER_COLOR = "#CC6677"


@dataclass(frozen=True)
class Experiment:
    data: pd.DataFrame
    color: str
    label: str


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


def read_metadata(path: Path) -> dict[str, str]:
    metadata = {}

    sidecar = path.with_name(
        f"{path.stem}.metadata"
    )
    if sidecar.exists():
        with sidecar.open("r", encoding="utf-8") as metadata_file:
            for line in metadata_file:
                key, separator, value = line.strip().partition("=")
                if separator:
                    metadata[key] = value
        return metadata

    with path.open("r", encoding="utf-8") as log_file:
        for line in log_file:
            stripped_line = line.strip()

            if not stripped_line.startswith("#"):
                break

            key, separator, value = (
                stripped_line.removeprefix("#")
                .strip()
                .partition("=")
            )

            if separator:
                metadata[key.strip()] = value.strip()

    return metadata


def load_experiment(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing experiment log: {path}\n"
            "Run all three redundancy experiments first."
        )

    metadata = read_metadata(path)
    data = pd.read_csv(path, comment="#")

    if "q_1" in data.columns:
        from plot_qp import (
            JOINT_POSITION_COLUMNS,
            joint_centering_cost,
            joint_limits_from_metadata,
            load_minimal_experiment,
        )

        data = load_minimal_experiment(path)
        limits = joint_limits_from_metadata(
            data.attrs["metadata"]
        )
        data["centering_cost"] = joint_centering_cost(
            data,
            limits.position,
        )
        for source, destination in zip(
            JOINT_POSITION_COLUMNS,
            JOINT_COLUMNS,
        ):
            data[destination] = data[source]
        metadata = data.attrs["metadata"]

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

    data.attrs["metadata"] = metadata

    return data


def make_experiment(
    path: Path,
    color: str,
    expected_mode: str,
) -> Experiment:
    data = load_experiment(path)

    metadata = data.attrs["metadata"]
    actual_mode = metadata.get("redundancy_mode")

    if actual_mode != expected_mode:
        raise ValueError(
            f"{path.name}: expected redundancy_mode="
            f"{expected_mode}, got {actual_mode!r}."
        )

    if actual_mode == "Disabled":
        label = "Without redundancy"

    elif actual_mode == "MoorePenrose":
        tolerance = metadata.get("relative_tolerance")

        if tolerance is None:
            raise ValueError(
                f"{path.name} is missing relative_tolerance metadata."
            )

        label = f"Moore–Penrose (tol={tolerance})"

    elif actual_mode == "DampedLeastSquares":
        damping_factor = metadata.get("damping_factor")

        if damping_factor is None:
            raise ValueError(
                f"{path.name} is missing damping_factor metadata."
            )

        label = (
            f"Damped least squares "
            f"(damping={damping_factor})"
        )

    else:
        raise ValueError(
            f"{path.name}: unsupported redundancy mode "
            f"{actual_mode!r}."
        )

    return Experiment(
        data=data,
        color=color,
        label=label,
    )


def analysis_window(data: pd.DataFrame) -> pd.DataFrame:
    selected = data.loc[
        data["time"] >= ANALYSIS_START_TIME
    ]

    return data if selected.empty else selected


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
    experiments: list[Experiment],
) -> tuple[np.ndarray, list[np.ndarray]]:
    reference_window = analysis_window(
        experiments[1].data
    )

    target_positions = (
        reference_window[TARGET_COLUMNS]
        .to_numpy(dtype=float)
    )

    if target_positions.shape[0] < 2:
        raise ValueError(
            "At least two trajectory samples are required "
            "to construct the trajectory plane."
        )

    plane_origin = target_positions.mean(axis=0)

    _, _, right_singular_vectors = np.linalg.svd(
        target_positions - plane_origin,
        full_matrices=False,
    )

    plane_basis = right_singular_vectors[:2].T

    projected_target = (
        target_positions - plane_origin
    ) @ plane_basis

    projected_experiments = [
        (
            analysis_window(experiment.data)[POSITION_COLUMNS]
            .to_numpy(dtype=float)
            - plane_origin
        ) @ plane_basis
        for experiment in experiments
    ]

    return projected_target, projected_experiments


def plot_task_and_cost(
    experiments: list[Experiment],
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
        projected_experiments,
    ) = project_to_trajectory_plane(experiments)

    trajectory_axis.plot(
        projected_target[:, 0],
        projected_target[:, 1],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=2.0,
        label="Target trajectory",
    )

    reference = experiments[1].data

    tracking_axis.plot(
        reference["time"],
        reference["cartesian_target2"],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=1.8,
        label="Target y",
    )

    for experiment, projected in zip(
        experiments,
        projected_experiments,
    ):
        data = experiment.data
        window = analysis_window(data)

        trajectory_axis.plot(
            projected[:, 0],
            projected[:, 1],
            color=experiment.color,
            alpha=0.85,
            label=experiment.label,
        )

        tracking_axis.plot(
            data["time"],
            data["T_13"],
            color=experiment.color,
            label=experiment.label,
        )

        error_axis.plot(
            window["time"],
            window["position_error_mm"],
            color=experiment.color,
            label=experiment.label,
        )

        cost_axis.plot(
            data["time"],
            data["centering_cost"],
            color=experiment.color,
            label=experiment.label,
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

    tracking_axis.set_xlabel("Time [s]")
    tracking_axis.set_ylabel("End-effector y [m]")
    tracking_axis.set_title(
        "Cartesian trajectory tracking"
    )

    error_axis.set_xlabel("Time [s]")
    error_axis.set_ylabel("Position error [mm]")
    error_axis.set_title(
        "Cartesian tracking error"
    )

    cost_axis.set_xlabel("Time [s]")
    cost_axis.set_ylabel("Joint-centering cost")
    cost_axis.set_title(
        "Null-space secondary objective"
    )

    for axis in axes.flat:
        axis.legend()

    shade_startup(tracking_axis)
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
    experiments: list[Experiment],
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

    for experiment in experiments:
        data = experiment.data

        minimum_axis.plot(
            data["time"],
            data["min_singular_value"],
            color=experiment.color,
            label=experiment.label,
        )

        maximum_axis.plot(
            data["time"],
            data["max_singular_value"],
            color=experiment.color,
            label=experiment.label,
        )

        finite_condition = (
            np.isfinite(data["condition_number"])
            & (data["condition_number"] > 0.0)
        )

        condition_axis.plot(
            data.loc[finite_condition, "time"],
            data.loc[
                finite_condition,
                "condition_number",
            ],
            color=experiment.color,
            label=experiment.label,
        )

        manipulability_axis.plot(
            data["time"],
            data["manipulability"],
            color=experiment.color,
            label=experiment.label,
        )

    minimum_axis.axhline(
        0.0,
        color=TARGET_COLOR,
        linestyle=":",
        linewidth=1.0,
        alpha=0.7,
    )

    minimum_axis.set_ylabel(
        "Minimum singular value"
    )

    minimum_axis.set_title(
        r"Smallest singular value $\sigma_{\min}$"
    )

    maximum_axis.set_ylabel(
        "Maximum singular value"
    )

    maximum_axis.set_title(
        r"Largest singular value $\sigma_{\max}$"
    )

    condition_axis.set_xlabel("Time [s]")
    condition_axis.set_ylabel("Condition number")

    condition_axis.set_title(
        r"Jacobian condition number $\kappa(J)$"
    )

    has_positive_finite_condition = any(
        np.any(
            np.isfinite(
                experiment.data["condition_number"]
            )
            & (
                experiment.data["condition_number"] > 0.0
            )
        )
        for experiment in experiments
    )

    if has_positive_finite_condition:
        condition_axis.set_yscale("log")

    manipulability_axis.set_xlabel("Time [s]")
    manipulability_axis.set_ylabel("Manipulability")

    manipulability_axis.set_title(
        r"Yoshikawa manipulability $w(J)$"
    )

    for axis in axes.flat:
        axis.legend()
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
    experiments: list[Experiment],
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
        for experiment in experiments:
            data = experiment.data

            axis.plot(
                data["time"],
                data[joint_column],
                color=experiment.color,
                label=experiment.label,
            )

        axis.axhline(
            JOINT_LIMIT_CENTERS[index],
            color=CENTER_COLOR,
            linestyle="--",
            linewidth=1.1,
            label=(
                "Joint-limit center"
                if index == 0
                else None
            ),
        )

        axis.set_ylabel(
            rf"$q_{{{index + 1}}}$ [rad]"
        )

        shade_startup(axis)

    axes[0].legend(
        loc="upper right",
        ncol=2,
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


def root_mean_square(
    values: pd.Series,
) -> float:
    array = values.to_numpy(dtype=float)

    return float(
        np.sqrt(
            np.mean(array**2)
        )
    )


def finite_median(
    values: pd.Series,
) -> float:
    array = values.to_numpy(dtype=float)
    finite_values = array[np.isfinite(array)]

    if finite_values.size == 0:
        return float("inf")

    return float(
        np.median(finite_values)
    )


def print_experiment_summary(
    experiments: list[Experiment],
) -> None:
    summary_columns = {}

    for experiment in experiments:
        window = analysis_window(
            experiment.data
        )

        summary_columns[experiment.label] = [
            root_mean_square(
                window["position_error_mm"]
            ),
            window["centering_cost"].mean(),
            window["min_singular_value"].min(),
            window["min_singular_value"].mean(),
            finite_median(
                window["condition_number"]
            ),
            window["manipulability"].mean(),
        ]

    summary = pd.DataFrame(
        summary_columns,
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
            float_format=lambda value: (
                f"{value:.6g}"
            ),
        )
    )


def main() -> None:
    configure_plot_style()

    experiments = [
        make_experiment(
            DISABLED_PATH,
            DISABLED_COLOR,
            "Disabled",
        ),
        make_experiment(
            MOORE_PENROSE_PATH,
            MOORE_PENROSE_COLOR,
            "MoorePenrose",
        ),
        make_experiment(
            DAMPED_LEAST_SQUARES_PATH,
            DAMPED_LEAST_SQUARES_COLOR,
            "DampedLeastSquares",
        ),
    ]

    plot_task_and_cost(experiments)
    plot_jacobian_diagnostics(experiments)
    plot_joint_positions(experiments)

    print_experiment_summary(experiments)

    print(
        f"\nSaved figures to: {LOG_DIRECTORY}"
    )

    plt.show()


if __name__ == "__main__":
    main()
