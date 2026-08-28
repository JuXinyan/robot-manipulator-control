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
    RAW_ACTUAL_ACCELERATION_COLUMNS,
    RAW_COMMANDED_ACCELERATION_COLUMNS,
    TARGET_COLUMNS,
    TARGET_COLOR,
    SECONDARY_COLOR,
    SUCCESS_COLOR,
    analysis_window,
    configure_plot_style,
    load_experiment,
    save_figure,
    validate_hocbf_ablation_pair,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = PROJECT_ROOT / "logs" / "hocbf" / "baseline_inverse_dynamics_qp.csv"
DEFAULT_HOCBF = PROJECT_ROOT / "logs" / "hocbf" / "inverse_dynamics_qp_hocbf.csv"
RESIDUAL_MEASURED_COLUMNS = [f"measured_residual_tau_{index}" for index in range(1, 8)]
RESIDUAL_FILTERED_COLUMNS = [f"filtered_residual_tau_{index}" for index in range(1, 8)]
RESIDUAL_APPLIED_COLUMNS = [f"applied_residual_tau_{index}" for index in range(1, 8)]


def _finite_min(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    return float(np.nanmin(array)) if np.isfinite(array).any() else np.nan


def _finite_max(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    return float(np.nanmax(array)) if np.isfinite(array).any() else np.nan


def _critical_series(data: pd.DataFrame, prefix: str) -> np.ndarray:
    indices = pd.to_numeric(
        data["critical_hocbf_link_index"], errors="coerce"
    ).to_numpy(float)
    result = np.full(len(data), np.nan)
    for link in range(7):
        prefix_with_index = f"{prefix}{link + 1}"
        columns = [column for column in data.columns if column.startswith(prefix_with_index + "_")]
        if columns:
            column = columns[0]
            mask = np.isfinite(indices) & (indices == link)
            result[mask] = data.loc[mask, column].to_numpy(float)
    return result


def _first_critical_activation(data: pd.DataFrame) -> float:
    metadata = data.attrs.get("metadata", {})
    safety = float(metadata.get("hocbf_safety_distance_m", np.nan))
    threshold = float(metadata.get("activation_threshold_m", np.nan))
    h = _critical_series(data, "hocbf_h_link")
    time = data["time"].to_numpy(float)
    indices = np.flatnonzero(np.isfinite(h) & (h + safety < threshold))
    return float(time[indices[0]]) if indices.size else np.nan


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
    measured_residual = window[RESIDUAL_MEASURED_COLUMNS].to_numpy(float)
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
        "minimum_phi2_m_s2": _finite_min(window["minimum_hocbf_phi2_m_s2"]),
        "safety_distance_violation_count": int(np.count_nonzero(np.isfinite(h) & (h < 0.0))),
        "safety_distance_violation_duration_s": float(np.count_nonzero(np.isfinite(h) & (h < 0.0)) * timestep),
        "maximum_hocbf_violation_m_s2": _finite_max(window["maximum_hocbf_constraint_violation_m_s2"]),
        "activation_fraction": float(np.mean(np.isfinite(active) & (active > 0.0))),
        "nominal_qp_solve_mean_us": float(np.mean(finite_nominal)) if finite_nominal.size else np.nan,
        "nominal_qp_solve_p95_us": float(np.percentile(finite_nominal, 95)) if finite_nominal.size else np.nan,
        "nominal_qp_solve_max_us": float(np.max(finite_nominal)) if finite_nominal.size else np.nan,
        "fallback_count": int(np.count_nonzero(np.isfinite(fallback) & (fallback > 0.5))),
        "complete_failure_count": int(np.count_nonzero(np.isfinite(status) & (status < 0.5))),
        "measured_residual_rmse_nm": float(np.sqrt(np.mean(np.sum(measured_residual ** 2, axis=1)))),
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
        window = data
        axes[0].plot(window["time"], window["minimum_evaluated_clearance_m"], color=color, label=label)
        axes[1].plot(window["time"], _critical_series(window, "hocbf_h_link"), color=color, label=f"{label}: critical-link h")
        axes[1].plot(window["time"], _critical_series(window, "hocbf_psi1_link"), color=color, linestyle="--", label=f"{label}: critical-link psi1")
        axes[2].plot(window["time"], window["maximum_hocbf_constraint_violation_m_s2"], color=color, label=f"{label}: violation")
    axes[0].axhline(float(metadata["hocbf_safety_distance_m"]), color=LIMIT_COLOR, linestyle="--", label="Safety distance")
    axes[0].axhline(float(metadata["activation_threshold_m"]), color=TARGET_COLOR, linestyle=":", label="Activation threshold")
    active_axis = axes[2].twinx()
    for data, color, label in labels:
        window = data
        active_axis.step(window["time"], window["active_link_count"], color=color, alpha=0.35, where="post", label=f"{label}: active links")
    axes[0].set_ylabel("Clearance [m]"); axes[1].set_ylabel("h [m] / psi1 [m/s]"); axes[2].set_ylabel("Violation [m/s²]"); active_axis.set_ylabel("Active links (proxy)")
    axes[2].set_xlabel("Time [s]")
    for axis in axes: axis.legend(fontsize=8, ncol=2)
    save_figure(figure, output, "hocbf_ablation_safety.png")


def plot_realtime(baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, layout="constrained")
    for data, color, label in ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL)):
        window = data
        axes[0].plot(window["time"], window["nominal_qp_solve_time_us"], color=color, label=label)
        axes[1].plot(window["time"], window["control_step_time_us"], color=color, label=label)
        fallback = window["fallback_activated"].to_numpy(float) > 0.5
        failure = pd.to_numeric(window["solver_status"], errors="coerce").to_numpy(float) < 0.5
        axes[2].scatter(window.loc[fallback, "time"], np.ones(fallback.sum()), color=color, s=10, label=f"{label}: fallback")
        axes[2].scatter(window.loc[failure, "time"], np.zeros(failure.sum()), color=LIMIT_COLOR, marker="x", s=18, label=f"{label}: complete failure")
    axes[0].set_ylabel("Nominal solve [µs]"); axes[1].set_ylabel("Control step [µs]"); axes[2].set_ylabel("Event"); axes[2].set_xlabel("Time [s]"); axes[2].set_yticks([0, 1], ["failure", "fallback"])
    for axis in axes: axis.legend(fontsize=8, ncol=2)
    save_figure(figure, output, "hocbf_ablation_realtime_feasibility.png")


def _first_event(data: pd.DataFrame, column: str, predicate) -> float:
    window = analysis_window(data, 0.0)
    values = window[column].to_numpy(float)
    indices = np.flatnonzero(np.isfinite(values) & predicate(values))
    return float(window.iloc[indices[0]]["time"]) if indices.size else np.nan


def plot_state_diagnostic(
    baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    figure, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True, layout="constrained")
    labels = ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL))
    for data, color, label in labels:
        window = data
        axes[0].plot(window["time"], _critical_series(window, "hocbf_h_link"), color=color, label=label)
        axes[1].plot(window["time"], _critical_series(window, "hocbf_psi1_link"), color=color, label=label)
        axes[2].plot(window["time"], _critical_series(window, "hocbf_phi2_commanded_link"), color=color, label=f"{label}: commanded")
        axes[2].plot(window["time"], _critical_series(window, "hocbf_phi2_actual_link"), color=color, linestyle="--", label=f"{label}: actual")
        axes[3].step(window["time"], window["active_link_count"], where="post", color=color, label=label)
    for axis in axes[:3]:
        axis.axhline(0.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("h [m]")
    axes[1].set_ylabel("psi1 [m/s]")
    axes[2].set_ylabel("phi2 [m/s²]")
    axes[3].set_ylabel("Active links")
    axes[3].set_xlabel("Time [s]")
    activation_times = []
    violation_times = []
    for data, color, label in labels:
        activation = _first_critical_activation(data)
        violation_values = _critical_series(data, "hocbf_h_link")
        violation_indices = np.flatnonzero(
            np.isfinite(violation_values) & (violation_values < 0.0)
        )
        violation = (
            float(data.iloc[violation_indices[0]]["time"])
            if violation_indices.size
            else np.nan
        )
        if np.isfinite(activation):
            for axis in axes:
                axis.axvline(activation, color=color, linestyle=":", alpha=0.8, label=f"{label}: activation")
            activation_times.append((label, activation))
        if np.isfinite(violation):
            for axis in axes:
                axis.axvline(violation, color=color, linestyle="-.", alpha=0.8, label=f"{label}: h<0")
            violation_times.append((label, violation))
    for axis in axes:
        axis.legend(fontsize=8, ncol=3)
        axis.set_title({axes[0]: "Minimum HOCBF h", axes[1]: "First-layer state psi1", axes[2]: "Second-layer state phi2", axes[3]: "HOCBF activation proxy"}[axis])
    save_figure(figure, output, "hocbf_ablation_state_diagnostic.png")
    return activation_times, violation_times


def plot_feasibility_diagnostic(
    baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float
) -> None:
    figure, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=False, layout="constrained")
    labels = ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL))
    for data, color, label in labels:
        window = data
        status = pd.to_numeric(window["solver_status"], errors="coerce").to_numpy(float)
        fallback = pd.to_numeric(window["fallback_activated"], errors="coerce").to_numpy(float) > 0.5
        # 2 = nominal success, 1 = safety fallback success, 0 = complete failure.
        outcome = np.where(status < 0.5, 0.0, np.where(fallback, 1.0, 2.0))
        axes[0].step(window["time"], outcome, where="post", color=color, label=label)
        commanded = window[RAW_COMMANDED_ACCELERATION_COLUMNS].to_numpy(float)
        actual = window[RAW_ACTUAL_ACCELERATION_COLUMNS].to_numpy(float)
        error = commanded - actual
        norm = np.linalg.norm(error, axis=1)
        worst = np.max(np.abs(error), axis=1)
        axes[1].plot(window["time"], norm, color=color, label=label)
        axes[2].plot(window["time"], worst, color=color, label=label)
    axes[0].set_yticks([0, 1, 2], ["Complete failure", "Fallback success", "Nominal success"])
    axes[0].set_ylabel("QP outcome")
    axes[0].set_title("QP feasibility outcome (solver_status / fallback_activated)")
    axes[1].set_ylabel(r"$\|qdd_{cmd}-qdd_{actual}\|_2$ [rad/s²]")
    axes[1].set_title("Acceleration consistency: command versus MuJoCo actual")
    axes[2].set_ylabel("Worst-joint error [rad/s²]")
    axes[2].set_title("Maximum absolute acceleration error across joints")
    for axis in axes[:3]:
        axis.legend(fontsize=8)

    # Zoom around the first barrier crossing. Use the HOCBF run as the event
    # reference, while plotting both controllers in the same local window.
    h_values = hocbf["minimum_hocbf_h_m"].to_numpy(float)
    crossing_indices = np.flatnonzero(np.isfinite(h_values) & (h_values < 0.0))
    if crossing_indices.size:
        crossing_time = float(hocbf.iloc[crossing_indices[0]]["time"])
        half_window = 0.5
        left, right = crossing_time - half_window, crossing_time + half_window
        h_axis = axes[3].twinx()
        for data, color, label in labels:
            window = data.loc[(data["time"] >= left) & (data["time"] <= right)]
            commanded = window[RAW_COMMANDED_ACCELERATION_COLUMNS].to_numpy(float)
            actual = window[RAW_ACTUAL_ACCELERATION_COLUMNS].to_numpy(float)
            error_norm = np.linalg.norm(commanded - actual, axis=1)
            axes[3].plot(window["time"], error_norm, color=color, label=f"{label}: acceleration error")
            h_axis.plot(window["time"], window["minimum_hocbf_h_m"], color=color, linestyle="--", label=f"{label}: h")
        axes[3].axvline(crossing_time, color=LIMIT_COLOR, linestyle=":", label="First HOCBF h<0")
        axes[3].axhline(0.0, color=TARGET_COLOR, linewidth=0.8)
        h_axis.axhline(0.0, color=TARGET_COLOR, linewidth=0.8)
        axes[3].set_xlim(left, right)
        axes[3].set_title(f"Local window around first HOCBF h<0 ({crossing_time:.3f} s)")
        axes[3].set_ylabel("Acceleration error [rad/s²]")
        h_axis.set_ylabel("h [m]")
        handles, labels_text = axes[3].get_legend_handles_labels()
        h_handles, h_labels = h_axis.get_legend_handles_labels()
        axes[3].legend(handles + h_handles, labels_text + h_labels, fontsize=8, ncol=2)
    else:
        axes[3].text(0.5, 0.5, "No finite HOCBF h<0 crossing", transform=axes[3].transAxes, ha="center", va="center")
        axes[3].set_title("Local barrier-crossing window")
    axes[3].set_xlabel("Time [s]")
    if not crossing_indices.size:
        axes[3].set_ylabel("Acceleration error [rad/s²]")
    save_figure(figure, output, "hocbf_ablation_feasibility_diagnostic.png")


def plot_residual_compensation_diagnostic(
    baseline: pd.DataFrame, hocbf: pd.DataFrame, output: Path, start: float
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True, layout="constrained")
    labels = ((baseline, PRIMARY_COLOR, "Baseline QP"), (hocbf, SECONDARY_COLOR, HOCBF_QP_LABEL))
    for column, (data, color, label) in enumerate(labels):
        window = analysis_window(data, start)
        measured = window[RESIDUAL_MEASURED_COLUMNS].to_numpy(float)
        filtered = window[RESIDUAL_FILTERED_COLUMNS].to_numpy(float)
        time = window["time"]
        column_axes = axes[:, column]
        column_axes[0].plot(time, np.linalg.norm(measured, axis=1), color=color, label="Measured residual")
        column_axes[0].plot(time, np.linalg.norm(filtered, axis=1), color=SUCCESS_COLOR, linestyle=":", label="Filtered estimate")
        applied = window[RESIDUAL_APPLIED_COLUMNS].to_numpy(float)
        column_axes[0].plot(time, np.linalg.norm(applied, axis=1), color=TARGET_COLOR, linestyle="--", label="Applied residual")
        commanded = window[RAW_COMMANDED_ACCELERATION_COLUMNS].to_numpy(float)
        actual = window[RAW_ACTUAL_ACCELERATION_COLUMNS].to_numpy(float)
        column_axes[1].plot(time, np.linalg.norm(commanded - actual, axis=1), color=color, label=label)
        measured_rmse = float(np.sqrt(np.mean(np.sum(measured * measured, axis=1))))
        print(f"{label} measured residual RMSE (analysis window): {measured_rmse:.6g} Nm")
    for column, (_, _, label) in enumerate(labels):
        axes[0, column].set_ylabel("Torque norm [Nm]")
        axes[0, column].set_title(f"{label}: residual compensation")
        axes[1, column].set_ylabel(r"$\|qdd_{cmd}-qdd_{actual}\|$ [rad/s²]")
        axes[1, column].set_xlabel("Time [s]")
        axes[1, column].set_title("Acceleration realization error")
        for axis in axes[:, column]:
            axis.legend(fontsize=8)
    save_figure(figure, output, "hocbf_ablation_residual_compensation_diagnostic.png")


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
        required = [
            "active_link_count", "critical_hocbf_link_index",
            *[f"nominal_tau_{index}" for index in range(1, 8)],
            *[f"applied_tau_{index}" for index in range(1, 8)],
            *RESIDUAL_MEASURED_COLUMNS, *RESIDUAL_FILTERED_COLUMNS,
            *RESIDUAL_APPLIED_COLUMNS,
        ]
        for link in range(1, 8):
            required.extend(
                [
                    f"hocbf_h_link{link}_m",
                    f"hocbf_psi1_link{link}_m_s",
                    f"hocbf_phi2_commanded_link{link}_m_s2",
                    f"hocbf_phi2_actual_link{link}_m_s2",
                ]
            )
        missing = [column for column in required if column not in data]
        if missing:
            raise ValueError(f"HOCBF ablation log is missing per-link diagnostics: {missing}")
    output = args.output_dir or args.baseline_csv.parent
    plot_task(baseline, hocbf, output, args.analysis_start)
    plot_safety(baseline, hocbf, output, args.analysis_start)
    plot_realtime(baseline, hocbf, output, args.analysis_start)
    plot_state_diagnostic(baseline, hocbf, output, args.analysis_start)
    plot_feasibility_diagnostic(baseline, hocbf, output, args.analysis_start)
    plot_residual_compensation_diagnostic(baseline, hocbf, output, args.analysis_start)
    rows = [_summary("Baseline QP", baseline, args.analysis_start), _summary(HOCBF_QP_LABEL, hocbf, args.analysis_start)]
    summary = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "hocbf_ablation_summary.csv", index=False)
    for label, data in (("Baseline QP", baseline), (HOCBF_QP_LABEL, hocbf)):
        activation = _first_critical_activation(data)
        if np.isfinite(activation):
            row_index = np.flatnonzero(data["time"].to_numpy(float) == activation)[0]
            print(
                f"{label} first critical-link activation t={activation:.6g}s: "
                f"h={_critical_series(data, 'hocbf_h_link')[row_index]:.6g}, "
                f"psi1={_critical_series(data, 'hocbf_psi1_link')[row_index]:.6g}, "
                f"phi2_commanded={_critical_series(data, 'hocbf_phi2_commanded_link')[row_index]:.6g}, "
                f"phi2_actual={_critical_series(data, 'hocbf_phi2_actual_link')[row_index]:.6g}"
            )
        else:
            print(f"{label} has no active-link activation event.")
    print(f"Saved HOCBF ablation figures and summary to: {output.resolve()}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
