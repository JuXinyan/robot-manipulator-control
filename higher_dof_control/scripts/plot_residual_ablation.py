from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_qp import (
    RAW_ACTUAL_ACCELERATION_COLUMNS,
    RAW_COMMANDED_ACCELERATION_COLUMNS,
    analysis_window,
    configure_plot_style,
    load_experiment,
    save_figure,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OFF = PROJECT_ROOT / "logs" / "hocbf" / "hocbf_qp_residual_off.csv"
DEFAULT_ON = PROJECT_ROOT / "logs" / "hocbf" / "hocbf_qp_residual_on.csv"
RESIDUAL_COLUMNS = [f"applied_residual_tau_{index}" for index in range(1, 8)]
MEASURED_RESIDUAL_COLUMNS = [
    f"measured_residual_tau_{index}" for index in range(1, 8)
]
FILTERED_RESIDUAL_COLUMNS = [
    f"filtered_residual_tau_{index}" for index in range(1, 8)
]
# Same colors as plot_hocbf_residual_state.py.
RESIDUAL_OFF_COLOR = "#1f77b4"
RESIDUAL_ON_COLOR = "#d62728"


def _metadata(data: pd.DataFrame) -> dict[str, str]:
    return data.attrs.get("metadata", {})


def _validate_hocbf_residual_pair(
    residual_off: pd.DataFrame, residual_on: pd.DataFrame
) -> None:
    off_metadata = _metadata(residual_off)
    on_metadata = _metadata(residual_on)
    if off_metadata.get("hocbf_constraints_enabled") != "true":
        raise ValueError("The residual-off log must have HOCBF constraints enabled.")
    if on_metadata.get("hocbf_constraints_enabled") != "true":
        raise ValueError("The residual-on log must have HOCBF constraints enabled.")
    if off_metadata.get("enable_residual_compensation") != "false":
        raise ValueError("The residual-off log has residual compensation enabled.")
    if on_metadata.get("enable_residual_compensation") != "true":
        raise ValueError("The residual-on log does not have residual compensation enabled.")

    allowed_differences = {"enable_residual_compensation"}
    if "log_path" in off_metadata or "log_path" in on_metadata:
        if "log_path" not in off_metadata or "log_path" not in on_metadata:
            raise ValueError(
                "HOCBF residual ablation metadata must contain log_path in both logs."
            )
        allowed_differences.add("log_path")
    differences = {
        key
        for key in off_metadata.keys() | on_metadata.keys()
        if off_metadata.get(key) != on_metadata.get(key)
    }
    unexpected = differences - allowed_differences
    if unexpected:
        raise ValueError(
            "HOCBF residual ablation metadata differs outside the residual switch: "
            f"{sorted(unexpected)}"
        )
    for key in ("controller_name", "controller_type", "ablation_group"):
        if off_metadata.get(key) != on_metadata.get(key):
            raise ValueError(f"HOCBF residual ablation metadata differs for {key}.")

    off_time = residual_off["time"].to_numpy(float)
    on_time = residual_on["time"].to_numpy(float)
    if off_time.shape != on_time.shape or not np.allclose(
        off_time, on_time, rtol=0.0, atol=1e-12
    ):
        raise ValueError("HOCBF residual ablation logs use different time grids.")
    initial_columns = [f"q_{index}" for index in range(1, 8)] + [
        f"dq_{index}" for index in range(1, 8)
    ]
    if not np.allclose(
        residual_off.loc[0, initial_columns].to_numpy(float),
        residual_on.loc[0, initial_columns].to_numpy(float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("HOCBF residual ablation logs start from different joint states.")


def _label_acceleration_axis(axis: plt.Axes) -> None:
    axis.set_ylabel(r"$\|qdd_{cmd}-qdd_{actual}\|$ [rad/s²]")
    axis.set_title("Acceleration realization error")


def _label_position_axis(axis: plt.Axes) -> None:
    axis.set_ylabel("Position error norm [mm]")
    axis.set_title("Cartesian position tracking error")


def _label_clearance_axis(axis: plt.Axes, safety_distance: float) -> None:
    axis.set_ylabel("Clearance [m]")
    axis.set_title("Minimum obstacle clearance")
    if np.isfinite(safety_distance):
        axis.axhline(
            safety_distance,
            color="0.35",
            linestyle=":",
            linewidth=1.2,
        )


def _add_run_legend(
    figure: plt.Figure, series: list[dict], safety_distance: float
) -> None:
    handles = [
        plt.Line2D([], [], color=run["color"], label=run["label"])
        for run in series
    ]
    if np.isfinite(safety_distance):
        handles.append(plt.Line2D(
            [], [], color="0.35", linestyle=":", linewidth=1.2,
            label=f"Safety distance ({1000.0 * safety_distance:.0f} mm)",
        ))
    figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare HOCBF QP residual compensation off/on."
    )
    parser.add_argument("--off-csv", type=Path, default=DEFAULT_OFF)
    parser.add_argument("--on-csv", type=Path, default=DEFAULT_ON)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--analysis-start", type=float, default=5.0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    configure_plot_style()
    residual_off = load_experiment(args.off_csv)
    residual_on = load_experiment(args.on_csv)
    _validate_hocbf_residual_pair(residual_off, residual_on)
    safety_distance = float(
        _metadata(residual_off).get("hocbf_safety_distance_m", np.nan)
    )
    datasets = [
        ("Residual OFF", RESIDUAL_OFF_COLOR, residual_off),
        ("Residual ON", RESIDUAL_ON_COLOR, residual_on),
    ]
    output = args.output_dir or args.off_csv.parent

    series = []
    for label, color, data in datasets:
        window = analysis_window(data, args.analysis_start)
        commanded = window[RAW_COMMANDED_ACCELERATION_COLUMNS].to_numpy(float)
        actual = window[RAW_ACTUAL_ACCELERATION_COLUMNS].to_numpy(float)
        acceleration_error = np.linalg.norm(commanded - actual, axis=1)
        position_error = window["position_error_mm"].to_numpy(float)
        measured_residual = window[MEASURED_RESIDUAL_COLUMNS].to_numpy(float)
        filtered_residual = window[FILTERED_RESIDUAL_COLUMNS].to_numpy(float)
        applied_residual = window[RESIDUAL_COLUMNS].to_numpy(float)
        measured_norm = np.linalg.norm(measured_residual, axis=1)
        filtered_norm = np.linalg.norm(filtered_residual, axis=1)
        applied_norm = np.linalg.norm(applied_residual, axis=1)
        clearance = window["minimum_evaluated_clearance_m"].to_numpy(float)
        finite_clearance = clearance[np.isfinite(clearance)]
        print(
            f"HOCBF QP {label}: acceleration realization RMSE={np.sqrt(np.mean(acceleration_error ** 2)):.6g} rad/s², "
            f"position RMSE={np.sqrt(np.mean(position_error ** 2)):.6g} mm, "
            f"maximum applied residual norm={np.max(applied_norm):.6g} Nm, "
            f"measured residual RMSE={np.sqrt(np.mean(measured_norm ** 2)):.6g} Nm, "
            f"filtered residual RMSE={np.sqrt(np.mean(filtered_norm ** 2)):.6g} Nm, "
            f"minimum obstacle clearance={np.min(finite_clearance) if finite_clearance.size else np.nan:.6g} m"
        )
        series.append({
            "label": label,
            "color": color,
            "time": window["time"].to_numpy(float),
            "acceleration_error": acceleration_error,
            "position_error": position_error,
            "applied_norm": applied_norm,
            "measured_norm": measured_norm,
            "filtered_norm": filtered_norm,
            "clearance": clearance,
        })

    # Full diagnostic figure: five panels.
    figure, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=True, layout="constrained")
    for run in series:
        axes[0].plot(run["time"], run["acceleration_error"], color=run["color"])
        axes[1].plot(run["time"], run["position_error"], color=run["color"])
        axes[2].plot(run["time"], run["applied_norm"], color=run["color"])
        axes[3].plot(run["time"], run["measured_norm"], color=run["color"])
        axes[3].plot(run["time"], run["filtered_norm"], color=run["color"], linestyle="--")
        axes[4].plot(run["time"], run["clearance"], color=run["color"])
    _label_acceleration_axis(axes[0])
    _label_position_axis(axes[1])
    axes[2].set_ylabel("Applied residual norm [Nm]")
    axes[2].set_title("Applied residual compensation")
    axes[3].set_ylabel("Residual norm [Nm]")
    axes[3].set_title("Residual estimate (solid: measured, dashed: filtered)")
    _label_clearance_axis(axes[4], safety_distance)
    axes[4].set_xlabel("Time [s]")
    _add_run_legend(figure, series, safety_distance)
    save_figure(figure, output, "residual_ablation.png")

    # README figure: acceleration error, position error and clearance only.
    compact, compact_axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True, layout="constrained")
    for run in series:
        compact_axes[0].plot(run["time"], run["acceleration_error"], color=run["color"])
        compact_axes[1].plot(run["time"], run["position_error"], color=run["color"])
        compact_axes[2].plot(run["time"], run["clearance"], color=run["color"])
    _label_acceleration_axis(compact_axes[0])
    _label_position_axis(compact_axes[1])
    _label_clearance_axis(compact_axes[2], safety_distance)
    compact_axes[2].set_xlabel("Time [s]")
    _add_run_legend(compact, series, safety_distance)
    save_figure(compact, output, "residual_ablation_compact.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
