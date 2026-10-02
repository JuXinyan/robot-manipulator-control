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
        ("HOCBF QP residual OFF", residual_off),
        ("HOCBF QP residual ON", residual_on),
    ]
    output = args.output_dir or args.off_csv.parent
    figure, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=True, layout="constrained")
    for label, data in datasets:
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
        axes[0].plot(window["time"], acceleration_error, label=label)
        axes[1].plot(window["time"], position_error, label=label)
        axes[2].plot(window["time"], applied_norm, label=label)
        axes[3].plot(
            window["time"], measured_norm, label=f"{label}: measured"
        )
        axes[3].plot(
            window["time"], filtered_norm, linestyle="--", label=f"{label}: filtered"
        )
        axes[4].plot(
            window["time"],
            window["minimum_evaluated_clearance_m"],
            label=label,
        )
        clearance = window["minimum_evaluated_clearance_m"].to_numpy(float)
        finite_clearance = clearance[np.isfinite(clearance)]
        print(
            f"{label}: acceleration realization RMSE={np.sqrt(np.mean(acceleration_error ** 2)):.6g} rad/s², "
            f"position RMSE={np.sqrt(np.mean(position_error ** 2)):.6g} mm, "
            f"maximum applied residual norm={np.max(applied_norm):.6g} Nm, "
            f"measured residual RMSE={np.sqrt(np.mean(measured_norm ** 2)):.6g} Nm, "
            f"filtered residual RMSE={np.sqrt(np.mean(filtered_norm ** 2)):.6g} Nm, "
            f"minimum obstacle clearance={np.min(finite_clearance) if finite_clearance.size else np.nan:.6g} m"
        )
    axes[0].set_ylabel(r"$\|qdd_{cmd}-qdd_{actual}\|$ [rad/s²]")
    axes[1].set_ylabel("Position error norm [mm]")
    axes[2].set_ylabel("Applied residual norm [Nm]")
    axes[3].set_ylabel("Measured / filtered [Nm]")
    axes[4].set_ylabel("Clearance [m]")
    axes[4].set_xlabel("Time [s]")
    axes[0].set_title("Acceleration realization error")
    axes[1].set_title("Cartesian position tracking error")
    axes[2].set_title("Applied residual compensation")
    axes[3].set_title("Residual estimate diagnostics")
    axes[4].set_title("Minimum obstacle clearance (safety boundary has priority)")
    if np.isfinite(safety_distance):
        axes[4].axhline(
            safety_distance,
            color="tab:red",
            linestyle="--",
            linewidth=1.0,
            label=f"Configured safety distance ({1000.0 * safety_distance:.0f} mm)",
        )
    for axis in axes:
        axis.legend()
    save_figure(figure, output, "residual_ablation.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
