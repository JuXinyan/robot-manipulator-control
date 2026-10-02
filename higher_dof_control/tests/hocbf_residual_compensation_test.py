"""Focused checks for the logged residual-compensation contract.

Run this against the HOCBF residual-off/on logs and the baseline residual-off
log produced by ``fr3_hocbf_demo --analysis-headless``.  The test intentionally
checks the log boundary rather than reaching into HocbfExperiment's private
state.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


JOINT_COUNT = 7
MEASURED_COLUMNS = [f"measured_residual_tau_{index}" for index in range(1, JOINT_COUNT + 1)]
FILTERED_COLUMNS = [f"filtered_residual_tau_{index}" for index in range(1, JOINT_COUNT + 1)]
APPLIED_RESIDUAL_COLUMNS = [f"applied_residual_tau_{index}" for index in range(1, JOINT_COUNT + 1)]
NOMINAL_TORQUE_COLUMNS = [f"nominal_tau_{index}" for index in range(1, JOINT_COUNT + 1)]
APPLIED_TORQUE_COLUMNS = [f"applied_tau_{index}" for index in range(1, JOINT_COUNT + 1)]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_metadata(path: Path) -> dict[str, str]:
    metadata_path = path.with_name(f"{path.stem}.metadata")
    require(metadata_path.exists(), f"{path} is missing metadata: {metadata_path}")
    metadata = {}
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key] = value
    return metadata


def check_log(path: Path, residual_enabled: bool, hocbf_enabled: bool) -> pd.DataFrame:
    data = pd.read_csv(path)
    metadata = read_metadata(path)
    require(
        metadata.get("hocbf_constraints_enabled")
        == ("true" if hocbf_enabled else "false"),
        f"{path} has an unexpected HOCBF enable state.",
    )
    require(
        metadata.get("enable_residual_compensation")
        == ("true" if residual_enabled else "false"),
        f"{path} has an unexpected residual enable state.",
    )
    require(
        "residual_compensation_alpha" in metadata,
        f"{path} is missing residual_compensation_alpha metadata.",
    )
    alpha = float(metadata["residual_compensation_alpha"])
    require(
        np.isfinite(alpha) and 0.0 <= alpha <= 1.0,
        f"{path} has an invalid residual_compensation_alpha.",
    )
    required = [
        *MEASURED_COLUMNS,
        *FILTERED_COLUMNS,
        *APPLIED_RESIDUAL_COLUMNS,
        *NOMINAL_TORQUE_COLUMNS,
        *APPLIED_TORQUE_COLUMNS,
        "solver_status",
        "minimum_evaluated_clearance_m",
    ]
    missing = [column for column in required if column not in data]
    require(not missing, f"{path} is missing columns: {missing}")
    gate_columns = [column for column in data if "gate" in column.lower()]
    require(not gate_columns, f"{path} still contains removed gate fields: {gate_columns}")

    measured = data[MEASURED_COLUMNS].to_numpy(float)
    filtered = data[FILTERED_COLUMNS].to_numpy(float)
    applied_residual = data[APPLIED_RESIDUAL_COLUMNS].to_numpy(float)
    nominal_torque = data[NOMINAL_TORQUE_COLUMNS].to_numpy(float)
    applied_torque = data[APPLIED_TORQUE_COLUMNS].to_numpy(float)
    solver_success = data["solver_status"].to_numpy(float) > 0.5

    require(np.isfinite(measured).all(), f"{path} has non-finite measured residuals.")
    require(np.isfinite(filtered).all(), f"{path} has non-finite filtered residuals.")
    require(np.isfinite(applied_residual).all(), f"{path} has non-finite applied residuals.")
    require(np.isfinite(nominal_torque).all(), f"{path} has non-finite nominal torques.")
    require(np.isfinite(applied_torque).all(), f"{path} has non-finite applied torques.")

    expected_filtered = np.empty_like(filtered)
    expected_filtered[0] = alpha * measured[0]
    expected_filtered[1:] = (
        (1.0 - alpha) * filtered[:-1] + alpha * measured[1:]
    )
    require(
        np.max(np.abs(filtered - expected_filtered)) <= 2e-7,
        f"{path} filtered residual does not follow the metadata LPF recurrence.",
    )

    measured_norm = np.linalg.norm(measured, axis=1)
    filtered_norm = np.linalg.norm(filtered, axis=1)
    applied_norm = np.linalg.norm(applied_residual, axis=1)
    require(
        np.max(measured_norm) > 1e-8 and np.max(filtered_norm) > 1e-8,
        f"{path} did not exercise residual estimation.",
    )

    # CSV output is written with ten significant decimal digits; allow the
    # corresponding round-off while keeping the one-application check tight.
    tolerance = 1e-7
    if not residual_enabled:
        require(
            np.max(applied_norm) <= tolerance,
            f"{path} applied residual compensation while disabled.",
        )
        require(
            np.max(np.abs(applied_torque - nominal_torque)) <= tolerance,
            f"{path} applied torque differs from nominal torque while disabled.",
        )
        return data

    successful_rows = np.flatnonzero(solver_success)
    require(successful_rows.size > 1, f"{path} has too few successful QP samples.")
    current_rows = successful_rows[successful_rows > 0]
    previous_rows = current_rows - 1
    require(
        np.max(
            np.abs(applied_residual[current_rows] - filtered[previous_rows])
        )
        <= tolerance,
        f"{path} does not apply exactly the previous completed-step estimate.",
    )
    require(
        np.max(np.abs(applied_torque - nominal_torque - applied_residual)) <= tolerance,
        f"{path} does not apply the residual exactly once.",
    )

    clearance = data["minimum_evaluated_clearance_m"].to_numpy(float)
    contact_risk_rows = np.flatnonzero(
        solver_success & np.isfinite(clearance) & (clearance < 0.05)
    )
    require(
        contact_risk_rows.size > 0,
        f"{path} did not include a clearance<0.05 m sample for the gate-independence check.",
    )
    require(
        np.max(applied_norm[contact_risk_rows]) > 1e-8,
        f"{path} suppressed residual application in the low-clearance region.",
    )
    return data


def validate_ablation_pair(
    residual_off: pd.DataFrame, residual_on: pd.DataFrame, off_path: Path, on_path: Path
) -> None:
    off_metadata = read_metadata(off_path)
    on_metadata = read_metadata(on_path)
    allowed_differences = {"enable_residual_compensation"}
    if "log_path" in off_metadata or "log_path" in on_metadata:
        require(
            "log_path" in off_metadata and "log_path" in on_metadata,
            "A/B metadata must contain log_path in both logs.",
        )
        allowed_differences.add("log_path")
    differences = {
        key
        for key in off_metadata.keys() | on_metadata.keys()
        if off_metadata.get(key) != on_metadata.get(key)
    }
    require(
        not (differences - allowed_differences),
        "A/B metadata differs outside the residual/controller switch: "
        f"{sorted(differences - allowed_differences)}",
    )
    for key in ("controller_name", "controller_type", "ablation_group"):
        require(
            off_metadata.get(key) == on_metadata.get(key),
            f"A/B metadata differs for {key}.",
        )
    off_time = residual_off["time"].to_numpy(float)
    on_time = residual_on["time"].to_numpy(float)
    require(
        off_time.shape == on_time.shape
        and np.allclose(off_time, on_time, rtol=0.0, atol=1e-12),
        "A/B logs use different time grids.",
    )
    initial_columns = [f"q_{index}" for index in range(1, 8)] + [
        f"dq_{index}" for index in range(1, 8)
    ]
    require(
        np.allclose(
            residual_off.loc[0, initial_columns].to_numpy(float),
            residual_on.loc[0, initial_columns].to_numpy(float),
            rtol=0.0,
            atol=1e-12,
        ),
        "A/B logs start from different joint states.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the HOCBF residual OFF/ON logging and application contract."
    )
    parser.add_argument("--hocbf-off-csv", type=Path, required=True)
    parser.add_argument("--hocbf-on-csv", type=Path, required=True)
    parser.add_argument("--baseline-off-csv", type=Path, required=True)
    args = parser.parse_args()
    hocbf_off = check_log(args.hocbf_off_csv, residual_enabled=False, hocbf_enabled=True)
    hocbf_on = check_log(args.hocbf_on_csv, residual_enabled=True, hocbf_enabled=True)
    check_log(args.baseline_off_csv, residual_enabled=False, hocbf_enabled=False)
    validate_ablation_pair(
        hocbf_off, hocbf_on, args.hocbf_off_csv, args.hocbf_on_csv
    )
    print("hocbf_residual_compensation_test passed")


if __name__ == "__main__":
    main()
