from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_qp import (
    RAW_ACTUAL_ACCELERATION_COLUMNS,
    RAW_COMMANDED_ACCELERATION_COLUMNS,
    analysis_window,
    configure_plot_style,
    load_experiment,
    save_figure,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OFF = PROJECT_ROOT / "logs" / "hocbf" / "baseline_qp_residual_off.csv"
DEFAULT_ON = PROJECT_ROOT / "logs" / "hocbf" / "baseline_qp_residual_on.csv"
RESIDUAL_COLUMNS = [f"applied_residual_tau_{index}" for index in range(1, 8)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline QP residual compensation off/on.")
    parser.add_argument("--off-csv", type=Path, default=DEFAULT_OFF)
    parser.add_argument("--on-csv", type=Path, default=DEFAULT_ON)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--analysis-start", type=float, default=5.0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    configure_plot_style()
    datasets = [("Residual OFF", load_experiment(args.off_csv)), ("Residual ON", load_experiment(args.on_csv))]
    output = args.output_dir or args.off_csv.parent
    figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, layout="constrained")
    for label, data in datasets:
        window = analysis_window(data, args.analysis_start)
        commanded = window[RAW_COMMANDED_ACCELERATION_COLUMNS].to_numpy(float)
        actual = window[RAW_ACTUAL_ACCELERATION_COLUMNS].to_numpy(float)
        acceleration_error = np.linalg.norm(commanded - actual, axis=1)
        position_error = window["position_error_mm"].to_numpy(float)
        residual = window[RESIDUAL_COLUMNS].to_numpy(float)
        residual_norm = np.linalg.norm(residual, axis=1)
        axes[0].plot(window["time"], acceleration_error, label=label)
        axes[1].plot(window["time"], position_error, label=label)
        axes[2].plot(window["time"], residual_norm, label=label)
        clearance = data["minimum_evaluated_clearance_m"].to_numpy(float)
        finite_clearance = clearance[np.isfinite(clearance)]
        print(
            f"{label}: acceleration realization RMSE={np.sqrt(np.mean(acceleration_error ** 2)):.6g} rad/s², "
            f"position RMSE={np.sqrt(np.mean(position_error ** 2)):.6g} mm, "
            f"maximum applied residual norm={np.max(residual_norm):.6g} Nm, "
            f"minimum obstacle clearance={np.min(finite_clearance) if finite_clearance.size else np.nan:.6g} m"
        )
    axes[0].set_ylabel(r"$\|qdd_{cmd}-qdd_{actual}\|$ [rad/s²]")
    axes[1].set_ylabel("Position error norm [mm]")
    axes[2].set_ylabel("Applied residual norm [Nm]")
    axes[2].set_xlabel("Time [s]")
    axes[0].set_title("Acceleration realization error")
    axes[1].set_title("Cartesian position tracking error")
    axes[2].set_title("Applied residual compensation")
    for axis in axes:
        axis.legend()
    save_figure(figure, output, "residual_ablation.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
