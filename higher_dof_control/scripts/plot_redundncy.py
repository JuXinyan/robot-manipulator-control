from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIRECTORY = PROJECT_ROOT / "logs" / "redundancy"

DISABLED_PATH = LOG_DIRECTORY / "redundancy_disabled.csv"
ENABLED_PATH = LOG_DIRECTORY / "redundancy_enabled.csv"

POSITION_COLUMNS = ["T_03", "T_13", "T_23"]
TARGET_COLUMNS = [
    "cartesian_target1",
    "cartesian_target2",
    "cartesian_target3",
]

JOINT_COLUMNS = [f"current_q{i}" for i in range(1, 8)]
JOINT_LIMIT_CENTERS = np.array(
    [0.0, 0.0, 0.0, -1.59695, 0.0, 2.5307, 0.0]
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

    actual_position = data[POSITION_COLUMNS].to_numpy()
    target_position = data[TARGET_COLUMNS].to_numpy()

    data["position_error_mm"] = (
        np.linalg.norm(
            actual_position - target_position,
            axis=1,
        )
        * 1000.0
    )

    return data


def plot_task_and_cost(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
    )

    axes[0].plot(
        enabled["time"],
        enabled["cartesian_target2"],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Target y",
    )

    axes[0].plot(
        disabled["time"],
        disabled["T_13"],
        label="Without redundancy",
    )

    axes[0].plot(
        enabled["time"],
        enabled["T_13"],
        label="With redundancy",
    )

    axes[0].set_ylabel("End-effector y [m]")
    axes[0].set_title("Cartesian trajectory tracking")
    axes[0].legend()

    # axes[1].plot(
    #     disabled["time"],
    #     disabled["position_error_mm"],
    #     label="Without redundancy",
    # )

    # axes[1].plot(
    #     enabled["time"],
    #     enabled["position_error_mm"],
    #     label="With redundancy",
    # )

    axes[1].plot(
        disabled.loc[disabled["time"] >= 5.0, "time"],
        disabled.loc[disabled["time"] >= 5.0, "position_error_mm"],
        label="Without redundancy",
    )

    axes[1].plot(
        enabled.loc[enabled["time"] >= 5.0, "time"],
        enabled.loc[enabled["time"] >= 5.0, "position_error_mm"],
        label="With redundancy",
    )

    axes[1].set_ylabel("Position error [mm]")
    axes[1].set_title("Cartesian tracking error")
    axes[1].legend()

    axes[2].plot(
        disabled["time"],
        disabled["centering_cost"],
        label="Without redundancy",
    )

    axes[2].plot(
        enabled["time"],
        enabled["centering_cost"],
        label="With redundancy",
    )

    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Joint-centering cost")
    axes[2].set_title("Secondary objective")
    axes[2].legend()

    for axis in axes:
        axis.grid(True, alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        LOG_DIRECTORY / "redundancy_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )


def plot_joint_positions(
    disabled: pd.DataFrame,
    enabled: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(
        7,
        1,
        figsize=(11, 14),
        sharex=True,
    )

    for index, (axis, joint_column) in enumerate(
        zip(axes, JOINT_COLUMNS),
        start=1,
    ):
        axis.plot(
            disabled["time"],
            disabled[joint_column],
            label="Without redundancy",
        )

        axis.plot(
            enabled["time"],
            enabled[joint_column],
            label="With redundancy",
        )

        axis.axhline(
            JOINT_LIMIT_CENTERS[index - 1],
            color="tab:red",
            linestyle="--",
            linewidth=1.2,
            label="Joint-limit center" if index == 1 else None,
        )

        axis.set_ylabel(f"q{index} [rad]")
        axis.grid(True, alpha=0.3)

    axes[0].set_title("Joint configuration comparison")
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")

    figure.tight_layout()

    figure.savefig(
        LOG_DIRECTORY / "redundancy_joint_positions.png",
        dpi=200,
        bbox_inches="tight",
    )


def main() -> None:
    disabled = load_experiment(DISABLED_PATH)
    enabled = load_experiment(ENABLED_PATH)

    plot_task_and_cost(disabled, enabled)
    plot_joint_positions(disabled, enabled)

    print(f"Saved figures to: {LOG_DIRECTORY}")

    plt.show()


if __name__ == "__main__":
    main()
