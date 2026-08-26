from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_qp import (
    HOCBF_QP_LABEL,
    HOCBF_RAW_COLUMNS,
    LIMIT_COLOR,
    POSITION_COLUMNS,
    PRIMARY_COLOR,
    TARGET_COLUMNS,
    TARGET_COLOR,
    SECONDARY_COLOR,
    analysis_window,
    configure_plot_style,
    load_experiment,
    save_figure,
    validate_hocbf_ablation_pair,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = PROJECT_ROOT / "logs" / "hocbf" / "baseline_inverse_dynamics_qp.csv"
DEFAULT_HOCBF = PROJECT_ROOT / "logs" / "hocbf" / "inverse_dynamics_qp_hocbf.csv"


def _finite_min(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    return float(np.nanmin(array)) if np.isfinite(array).any() else np.nan


def _finite_max(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    return float(np.nanmax(array)) if np.isfinite(array).any() else np.nan


def _summary(label: str, data: pd.DataFrame, start_time: float) -> dict[str, float | str]:
    window = analysis_window(data, start_time)
    metadata = data.attrs.get("metadata", {})
    timestep = float(metadata.get("control_period_s", np.nan))
    position_error = window[["position_error_x_mm", "position_error_y_mm", "position_error_z_mm"]].to_numpy(float)
    h = window["minimum_hocbf_h_m"].to_numpy(float)
    active = window["active_link_count"].to_numpy(float)
    fallback = pd.to_numeric(window.get("fallback_activated", 0.0), errors="coerce").to_numpy(float)
    status = pd.to_numeric(window.get("solver_status", 1.0), errors="coerce").to_numpy(float)
    nominal = pd.to_numeric(window.get("nominal_qp_solve_time_us", np.nan), errors="coerce").to_numpy(float)
    finite_nominal = nominal[np.isfinite(nominal)]
    return {
        "controller": label,
        "position_rmse_norm_mm": float(np.sqrt(np.mean(window["position_error_mm"] ** 2))),
        "position_rmse_x_mm": float(np.sqrt(np.mean(position_error[:, 0] ** 2))),
        "position_rmse_y_mm": float(np.sqrt(np.mean(position_error[:, 1] ** 2))),
        "position_rmse_z_mm": float(np.sqrt(np.mean(position_error[:, 2] ** 2))),
        "orientation_rmse_norm_rad": float(np.sqrt(np.mean(window["orientation_error_norm"] ** 2))),
        "minimum_finite_clearance_m": _finite_min(window["minimum_evaluated_clearance_m"]),
        "minimum_h_m": _finite_min(window["minimum_hocbf_h_m"]),
        "minimum_psi1_m_s": _finite_min(window["minimum_hocbf_psi1_m_s"]),
        "safety_distance_violation_count": int(np.count_nonzero(np.isfinite(h) & (h < 0.0))),
        "safety_distance_violation_duration_s": float(np.count_nonzero(np.isfinite(h) & (h < 0.0)) * timestep),
        "maximum_hocbf_violation_m_s2": _finite_max(window["maximum_hocbf_constraint_violation_m_s2"]),
        "activation_fraction": float(np.mean(np.isfinite(active) & (active > 0.0))),
        "nominal_qp_solve_mean_us": float(np.mean(finite_nominal)) if finite_nominal.size else np.nan,
        "nominal_qp_solve_p95_us": float(np.percentile(finite_nominal, 95)) if finite_nominal.size else np.nan,
        "nominal_qp_solve_max_us": float(np.max(finite_nominal)) if finite_nominal.size else np.nan,
        "fallback_count": int(np.count_nonzero(np.isfinite(fallback) & (fallback > 0.5))),
        "complete_failure_count": int(np.count_nonzero(np.isfinite(status) & (status < 0.5))),
    }


def plot_task(baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float) -> None:
    figure = plt.figure(figsize=(14, 7), layout="constrained")
    axis = figure.add_subplot(1, 2, 1, projection="3d")
    for data, color, label in ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL)):
        values = data[POSITION_COLUMNS].to_numpy(float)
        axis.plot(values[:, 0], values[:, 1], values[:, 2], color=color, label=label)
    target = baseline[TARGET_COLUMNS].to_numpy(float)
    axis.plot(target[:, 0], target[:, 1], target[:, 2], "--", color=TARGET_COLOR, label="Desired EllipseArc")
    axis.set_title("Cartesian trajectory")
    axis.set_xlabel("x [m]"); axis.set_ylabel("y [m]"); axis.set_zlabel("z [m]"); axis.legend()
    error_axis = figure.add_subplot(1, 2, 2)
    for data, color, label in ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL)):
        window = analysis_window(data, start)
        error_axis.plot(window["time"], window["position_error_mm"], color=color, label=label)
    error_axis.set_title("Position error norm"); error_axis.set_xlabel("Time [s]"); error_axis.set_ylabel("Error [mm]"); error_axis.legend()
    save_figure(figure, output, "hocbf_ablation_task_performance.png")


def plot_safety(baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True, layout="constrained")
    metadata = hocbf.attrs["metadata"]
    labels = ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL))
    for data, color, label in labels:
        window = analysis_window(data, start)
        axes[0].plot(window["time"], window["minimum_evaluated_clearance_m"], color=color, label=label)
        axes[1].plot(window["time"], window["minimum_hocbf_h_m"], color=color, label=f"{label}: h")
        axes[1].plot(window["time"], window["minimum_hocbf_psi1_m_s"], color=color, linestyle="--", label=f"{label}: psi1")
        axes[2].plot(window["time"], window["maximum_hocbf_constraint_violation_m_s2"], color=color, label=f"{label}: violation")
    axes[0].axhline(float(metadata["hocbf_safety_distance_m"]), color=LIMIT_COLOR, linestyle="--", label="Safety distance")
    axes[0].axhline(float(metadata["activation_threshold_m"]), color=TARGET_COLOR, linestyle=":", label="Activation threshold")
    active_axis = axes[2].twinx()
    for data, color, label in labels:
        window = analysis_window(data, start)
        active_axis.step(window["time"], window["active_link_count"], color=color, alpha=0.35, where="post", label=f"{label}: active links")
    axes[0].set_ylabel("Clearance [m]"); axes[1].set_ylabel("h [m] / psi1 [m/s]"); axes[2].set_ylabel("Violation [m/s²]"); active_axis.set_ylabel("Active links (proxy)")
    axes[2].set_xlabel("Time [s]")
    for axis in axes: axis.legend(fontsize=8, ncol=2)
    save_figure(figure, output, "hocbf_ablation_safety.png")


def plot_realtime(baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, layout="constrained")
    for data, color, label in ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL)):
        window = analysis_window(data, start)
        axes[0].plot(window["time"], window["nominal_qp_solve_time_us"], color=color, label=label)
        axes[1].plot(window["time"], window["control_step_time_us"], color=color, label=label)
        fallback = window["fallback_activated"].to_numpy(float) > 0.5
        failure = pd.to_numeric(window["solver_status"], errors="coerce").to_numpy(float) < 0.5
        axes[2].scatter(window.loc[fallback, "time"], np.ones(fallback.sum()), color=color, s=10, label=f"{label}: fallback")
        axes[2].scatter(window.loc[failure, "time"], np.zeros(failure.sum()), color=LIMIT_COLOR, marker="x", s=18, label=f"{label}: complete failure")
    axes[0].set_ylabel("Nominal solve [µs]"); axes[1].set_ylabel("Control step [µs]"); axes[2].set_ylabel("Event"); axes[2].set_xlabel("Time [s]"); axes[2].set_yticks([0, 1], ["failure", "fallback"])
    for axis in axes: axis.legend(fontsize=8, ncol=2)
    save_figure(figure, output, "hocbf_ablation_realtime_feasibility.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the FR3 baseline-QP versus QP+HOCBF ablation.")
    parser.add_argument("--baseline-csv", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--hocbf-csv", type=Path, default=DEFAULT_HOCBF)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--analysis-start", type=float, default=5.0)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    configure_plot_style()
    baseline = load_experiment(args.baseline_csv)
    hocbf = load_experiment(args.hocbf_csv)
    validate_hocbf_ablation_pair(baseline, hocbf, args.analysis_start)
    for data in (baseline, hocbf):
        if "active_link_count" not in data:
            raise ValueError("HOCBF ablation logs must contain active_link_count")
    output = args.output_dir or args.baseline_csv.parent
    plot_task(baseline, hocbf, output, args.analysis_start)
    plot_safety(baseline, hocbf, output, args.analysis_start)
    plot_realtime(baseline, hocbf, output, args.analysis_start)
    summary = pd.DataFrame([_summary("Baseline QP", baseline, args.analysis_start), _summary(HOCBF_QP_LABEL, hocbf, args.analysis_start)])
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "hocbf_ablation_summary.csv", index=False)
    print(f"Saved HOCBF ablation figures and summary to: {output.resolve()}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
