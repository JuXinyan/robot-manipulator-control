from __future__ import annotations
import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "qp" / "inverse_dynamics_qp.csv"
DEFAULT_REDUNDANCY_LOG_PATH = PROJECT_ROOT / "logs" / "qp" / "redundancy_damped_least_squares.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "franka_fr3" / "fr3_torque.xml"
JOINT_COUNT = 7
RAW_JOINT_POSITION_COLUMNS = [f"q_{index}" for index in range(1, 8)]
RAW_JOINT_VELOCITY_COLUMNS = [f"dq_{index}" for index in range(1, 8)]
RAW_ACTUAL_ACCELERATION_COLUMNS = [f"actual_qdd_{index}" for index in range(1, 8)]
RAW_COMMANDED_TORQUE_COLUMNS = [f"commanded_tau_{index}" for index in range(1, 8)]
RAW_ACTUAL_TORQUE_COLUMNS = [f"actual_actuator_tau_{index}" for index in range(1, 8)]
RAW_COMMANDED_ACCELERATION_COLUMNS = [f"commanded_qdd_{index}" for index in range(1, 8)]
POSITION_COLUMNS = ["T_03", "T_13", "T_23"]
TARGET_COLUMNS = [f"cartesian_target{index}" for index in range(1, 4)]
ORIENTATION_ERROR_COLUMNS = [
    "orientation_error_x",
    "orientation_error_y",
    "orientation_error_z",
    "orientation_error_norm",
]
JOINT_POSITION_COLUMNS = [f"current_q{index}" for index in range(1, 8)]
JOINT_VELOCITY_COLUMNS = [f"current_dq{index}" for index in range(1, 8)]
JOINT_ACCELERATION_COLUMNS = [f"joint_acceleration{index}" for index in range(1, 8)]
ACTUAL_JOINT_ACCELERATION_COLUMNS = [f"current_ddq{index}" for index in range(1, 8)]
JOINT_TORQUE_COLUMNS = [f"torque{index}" for index in range(1, 8)]
DIAGNOSTIC_COLUMNS = [
    "min_singular_value",
    "max_singular_value",
    "condition_number",
    "manipulability",
]
SOLVE_TIME_COLUMN = "solve_time_us"
RAW_SOLVE_TIME_COLUMN = "solver_time_us"
ACTUAL_ACTUATOR_TORQUE_COLUMNS = [f"actual_actuator_torque{index}" for index in range(1, 8)]
PRIMARY_COLOR = "#4477AA"
SECONDARY_COLOR = "#EE7733"
TARGET_COLOR = "#333333"
LIMIT_COLOR = "#CC6677"
SUCCESS_COLOR = "#228833"
CARTESIAN_IMPEDANCE_LABEL = "Cartesian impedance + damped nullspace"
CONSTRAINED_QP_LABEL = "Constrained inverse-dynamics QP"
HOCBF_QP_LABEL = "Inverse-dynamics QP + HOCBF"
HOCBF_RAW_COLUMNS = [
    "minimum_evaluated_clearance_m",
    "minimum_hocbf_h_m",
    "minimum_hocbf_psi1_m_s",
    "minimum_hocbf_phi2_m_s2",
    "maximum_hocbf_constraint_violation_m_s2",
]
JOINT_COLORS = plt.get_cmap("tab10").colors[:JOINT_COUNT]
NEAR_LIMIT_THRESHOLD = 0.95
VIOLATION_TOLERANCE = 1e-05


@dataclass(frozen=True)
class Bounds:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        if self.lower.shape != (JOINT_COUNT,):
            raise ValueError("Each lower-bound vector must contain seven values.")
        if self.upper.shape != (JOINT_COUNT,):
            raise ValueError("Each upper-bound vector must contain seven values.")
        if not np.all(np.isfinite(self.lower)):
            raise ValueError("Lower bounds must be finite.")
        if not np.all(np.isfinite(self.upper)):
            raise ValueError("Upper bounds must be finite.")
        if np.any(self.lower >= self.upper):
            raise ValueError("Every lower bound must be below its upper bound.")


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
        joint = model.find(f".//joint[@name='fr3_joint{index}']")
        if joint is None or joint.get("range") is None:
            raise ValueError(f"Missing range for fr3_joint{index} in {DEFAULT_MODEL_PATH}.")
        ranges.append([float(value) for value in joint.get("range").split()])
    position_ranges = np.asarray(ranges, dtype=float)
    return Bounds(position_ranges[:, 0], position_ranges[:, 1])


def mujoco_fr3_limits() -> JointLimits:
    velocity_upper = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
    acceleration_upper = np.full(JOINT_COUNT, 10.0)
    torque_upper = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
    return JointLimits(
        position=mujoco_position_limits(),
        velocity=Bounds(-velocity_upper, velocity_upper),
        acceleration=Bounds(-acceleration_upper, acceleration_upper),
        torque=Bounds(-torque_upper, torque_upper),
    )


def load_joint_limits(path: Path | None) -> JointLimits:
    if path is None:
        return mujoco_fr3_limits()
    with path.open("r", encoding="utf-8") as file:
        raw_limits = json.load(file)

    def parse_bounds(name: str) -> Bounds:
        return Bounds(
            lower=np.asarray(raw_limits[name]["lower"], dtype=float),
            upper=np.asarray(raw_limits[name]["upper"], dtype=float),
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


def parse_solver_status(values: pd.Series) -> pd.Series:
    numeric_values = pd.to_numeric(values, errors="coerce")
    if numeric_values.notna().all():
        return numeric_values.astype(int).astype(bool)
    normalized_values = values.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    parsed_values = normalized_values.map(mapping)
    if parsed_values.isna().any():
        raise ValueError("The solver_succeeded column contains invalid values.")
    return parsed_values.astype(bool)


def metadata_path(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}.metadata")


def read_metadata(csv_path: Path) -> dict[str, str]:
    path = metadata_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Experiment metadata not found: {path}")
    metadata = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped or "=" not in stripped:
                continue
            (key, value) = stripped.split("=", 1)
            metadata[key] = value
    return metadata


def metadata_array(metadata: dict[str, str], key: str) -> np.ndarray:
    if key not in metadata:
        raise ValueError(f"Metadata is missing {key}.")
    return np.asarray(json.loads(metadata[key]), dtype=float)


def joint_limits_from_metadata(metadata: dict[str, str]) -> JointLimits:
    return JointLimits(
        position=Bounds(
            metadata_array(metadata, "joint_position_lower_rad"),
            metadata_array(metadata, "joint_position_upper_rad"),
        ),
        velocity=Bounds(
            metadata_array(metadata, "joint_velocity_lower_rad_s"),
            metadata_array(metadata, "joint_velocity_upper_rad_s"),
        ),
        acceleration=Bounds(
            metadata_array(metadata, "joint_acceleration_lower_rad_s2"),
            metadata_array(metadata, "joint_acceleration_upper_rad_s2"),
        ),
        torque=Bounds(
            metadata_array(metadata, "joint_torque_lower_nm"),
            metadata_array(metadata, "joint_torque_upper_nm"),
        ),
    )


def rotation_x(angle: float) -> np.ndarray:
    (cosine, sine) = (np.cos(angle), np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def rotation_y(angle: float) -> np.ndarray:
    (cosine, sine) = (np.cos(angle), np.sin(angle))
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def rotation_z(angle: float) -> np.ndarray:
    (cosine, sine) = (np.cos(angle), np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def reconstruct_target_position(
    time: np.ndarray,
    home_position: np.ndarray,
    home_orientation: np.ndarray,
    metadata: dict[str, str],
) -> np.ndarray:
    trajectory_type = metadata.get("trajectory_type", "home_centered_ellipse")
    if trajectory_type == "home_centered_ellipse":
        axes = metadata_array(metadata, "ellipse_axes_length_m")
        shift = metadata_array(metadata, "ellipse_shift_distances_m")
        angles = np.deg2rad(metadata_array(metadata, "ellipse_rotation_degrees"))
        ellipse_orientation = home_orientation @ (
            rotation_x(angles[0]) @ rotation_y(angles[1]) @ rotation_z(angles[2])
        )
        ellipse_center = home_position + shift
        omega = float(metadata["trajectory_angular_frequency_rad_s"])
        phase = np.column_stack(
            (
                axes[0] * np.cos(omega * time),
                axes[1] * np.sin(omega * time),
                np.zeros_like(time),
            )
        )
        return ellipse_center + phase @ ellipse_orientation.T
    if trajectory_type == "home_started_ellipse_arc":
        axes = metadata_array(metadata, "ellipse_arc_axes_length_m")
        center_shift = metadata_array(metadata, "ellipse_arc_center_shift_m")
        angles = np.deg2rad(
            metadata_array(metadata, "ellipse_arc_rotation_degrees")
        )
        ellipse_orientation = home_orientation @ (
            rotation_x(angles[0]) @ rotation_y(angles[1]) @ rotation_z(angles[2])
        )
        angular_speed = float(metadata["ellipse_arc_angular_speed_rad_s"])
        start_angle = float(metadata["ellipse_arc_start_angle_rad"])
        end_angle = float(metadata["ellipse_arc_end_angle_rad"])
        angular_span = end_angle - start_angle
        traversal_duration = abs(angular_span) / angular_speed
        acceleration_duration = min(1.0, 0.5 * traversal_duration)
        half_period = traversal_duration + acceleration_duration
        cycle_time = np.mod(time, 2.0 * half_period)
        is_forward = cycle_time < half_period
        tau = np.where(is_forward, cycle_time, cycle_time - half_period)
        deceleration_start = half_period - acceleration_duration
        after_acceleration = np.maximum(0.0, tau - acceleration_duration)
        after_deceleration = np.maximum(0.0, tau - deceleration_start)
        integrated_velocity_scale = (
            tau**2 - after_acceleration**2 - after_deceleration**2
        ) / (2.0 * acceleration_duration)
        forward_phase = integrated_velocity_scale / traversal_duration
        ping_pong_phase = np.where(
            is_forward, forward_phase, 1.0 - forward_phase
        )
        arc_angle = start_angle + angular_span * ping_pong_phase
        local_start = np.array(
            [axes[0] * np.cos(start_angle), axes[1] * np.sin(start_angle), 0.0]
        )
        ellipse_center = (
            home_position + center_shift - ellipse_orientation @ local_start
        )
        local_position = np.column_stack(
            (
                axes[0] * np.cos(arc_angle),
                axes[1] * np.sin(arc_angle),
                np.zeros_like(time),
            )
        )
        return ellipse_center + local_position @ ellipse_orientation.T
    if trajectory_type == "home_started_linear_oscillation":
        cycle_period = float(metadata["linear_cycle_period_s"])
        displacement = metadata_array(metadata, "linear_displacement_m")
        half_period = 0.5 * cycle_period
        acceleration_time = 1.0
        phase = np.mod(time, cycle_period)
        is_forward = phase < half_period
        tau = np.where(is_forward, phase, phase - half_period)
        deceleration_start = half_period - acceleration_time
        integrated_velocity_scale = (
            tau**2
            - np.maximum(0.0, tau - acceleration_time) ** 2
            - np.maximum(0.0, tau - deceleration_start) ** 2
        ) / (2.0 * acceleration_time)
        maximum_velocity = displacement / (half_period - acceleration_time)
        traveled = integrated_velocity_scale[:, None] * maximum_velocity
        return np.where(
            is_forward[:, None],
            home_position + traveled,
            home_position + displacement - traveled,
        )
    if trajectory_type == "hold_current_pose":
        return np.repeat(home_position[None, :], len(time), axis=0)
    raise ValueError(f"Unsupported trajectory_type: {trajectory_type}")


def reconstruct_offline_metrics(data: pd.DataFrame, metadata: dict[str, str]) -> pd.DataFrame:
    model_path = Path(metadata.get("model_path", ""))
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"MuJoCo model from metadata not found: {model_path}")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model_data = mujoco.MjData(model)
    joint_ids = np.array(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{index}")
            for index in range(1, JOINT_COUNT + 1)
        ]
    )
    if np.any(joint_ids < 0):
        raise ValueError("The metadata model is missing an FR3 joint.")
    qpos_addresses = model.jnt_qposadr[joint_ids]
    dof_addresses = model.jnt_dofadr[joint_ids]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        raise ValueError("The metadata model is missing attachment_site.")

    def evaluate_pose(joint_position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_resetData(model, model_data)
        model_data.qpos[qpos_addresses] = joint_position
        mujoco.mj_forward(model, model_data)
        return (
            model_data.site_xpos[site_id].copy(),
            model_data.site_xmat[site_id].reshape(3, 3).copy(),
        )

    (home_position, home_orientation) = evaluate_pose(
        metadata_array(metadata, "initial_joint_configuration_rad")
    )
    desired_orientation = metadata_array(metadata, "fixed_orientation_reference")
    time = data["time"].to_numpy(dtype=float)
    target_position = reconstruct_target_position(
        time, home_position, home_orientation, metadata
    )
    joint_position = data[RAW_JOINT_POSITION_COLUMNS].to_numpy(dtype=float)
    joint_velocity = data[RAW_JOINT_VELOCITY_COLUMNS].to_numpy(dtype=float)
    actual_position = np.empty((len(data), 3))
    orientation_error = np.empty((len(data), 3))
    minimum_singular_value = np.empty(len(data))
    maximum_singular_value = np.empty(len(data))
    condition_number = np.empty(len(data))
    manipulability = np.empty(len(data))
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    for row in range(len(data)):
        mujoco.mj_resetData(model, model_data)
        model_data.qpos[qpos_addresses] = joint_position[row]
        model_data.qvel[dof_addresses] = joint_velocity[row]
        mujoco.mj_forward(model, model_data)
        actual_position[row] = model_data.site_xpos[site_id]
        actual_orientation = model_data.site_xmat[site_id].reshape(3, 3)
        orientation_matrix = 0.5 * (
            desired_orientation @ actual_orientation.T - actual_orientation @ desired_orientation.T
        )
        orientation_error[row] = np.array(
            [orientation_matrix[2, 1], orientation_matrix[0, 2], orientation_matrix[1, 0]]
        )
        mujoco.mj_jacSite(model, model_data, jacobian_position, jacobian_rotation, site_id)
        jacobian = np.vstack(
            (jacobian_rotation[:, dof_addresses], jacobian_position[:, dof_addresses])
        )
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        minimum_singular_value[row] = singular_values[-1]
        maximum_singular_value[row] = singular_values[0]
        condition_number[row] = (
            singular_values[0] / singular_values[-1] if singular_values[-1] > 0.0 else np.inf
        )
        manipulability[row] = np.prod(singular_values)
    for index, column in enumerate(JOINT_POSITION_COLUMNS):
        data[column] = joint_position[:, index]
    for index, column in enumerate(JOINT_VELOCITY_COLUMNS):
        data[column] = joint_velocity[:, index]
    for index, column in enumerate(ACTUAL_JOINT_ACCELERATION_COLUMNS):
        data[column] = data[RAW_ACTUAL_ACCELERATION_COLUMNS[index]]
    for index, column in enumerate(JOINT_ACCELERATION_COLUMNS):
        data[column] = data[RAW_COMMANDED_ACCELERATION_COLUMNS[index]]
    for index, column in enumerate(JOINT_TORQUE_COLUMNS):
        data[column] = data[RAW_COMMANDED_TORQUE_COLUMNS[index]]
    for index, column in enumerate(ACTUAL_ACTUATOR_TORQUE_COLUMNS):
        data[column] = data[RAW_ACTUAL_TORQUE_COLUMNS[index]]
    for index, column in enumerate(POSITION_COLUMNS):
        data[column] = actual_position[:, index]
    for index, column in enumerate(TARGET_COLUMNS):
        data[column] = target_position[:, index]
    for index, column in enumerate(ORIENTATION_ERROR_COLUMNS[:3]):
        data[column] = orientation_error[:, index]
    position_error = actual_position - target_position
    data["position_error_x_mm"] = position_error[:, 0] * 1000.0
    data["position_error_y_mm"] = position_error[:, 1] * 1000.0
    data["position_error_z_mm"] = position_error[:, 2] * 1000.0
    data["position_error_mm"] = np.linalg.norm(position_error, axis=1) * 1000.0
    data["orientation_error_norm"] = np.linalg.norm(orientation_error, axis=1)
    data["orientation_error_deg"] = np.rad2deg(data["orientation_error_norm"])
    data["min_singular_value"] = minimum_singular_value
    data["max_singular_value"] = maximum_singular_value
    data["condition_number"] = condition_number
    data["manipulability"] = manipulability
    if pd.to_numeric(data["solver_status"], errors="coerce").notna().any():
        data["solver_succeeded"] = parse_solver_status(data["solver_status"])
    else:
        data["solver_succeeded"] = np.nan
    data["mechanical_power_w"] = np.sum(
        joint_velocity * data[JOINT_TORQUE_COLUMNS].to_numpy(dtype=float), axis=1
    )
    data.attrs["metadata"] = metadata
    return data


def load_minimal_experiment(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required_columns = [
        "time",
        *RAW_JOINT_POSITION_COLUMNS,
        *RAW_JOINT_VELOCITY_COLUMNS,
        *RAW_ACTUAL_ACCELERATION_COLUMNS,
        *RAW_COMMANDED_TORQUE_COLUMNS,
        *RAW_ACTUAL_TORQUE_COLUMNS,
        *RAW_COMMANDED_ACCELERATION_COLUMNS,
        RAW_SOLVE_TIME_COLUMN,
        "solver_status",
    ]
    missing = [column for column in required_columns if column not in data]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    if data.empty:
        raise ValueError(f"{path.name} contains no experiment samples.")
    data = data.sort_values("time").reset_index(drop=True)
    state_and_actual = [
        "time",
        *RAW_JOINT_POSITION_COLUMNS,
        *RAW_JOINT_VELOCITY_COLUMNS,
        *RAW_ACTUAL_ACCELERATION_COLUMNS,
        *RAW_COMMANDED_TORQUE_COLUMNS,
        *RAW_ACTUAL_TORQUE_COLUMNS,
    ]
    if not np.isfinite(data[state_and_actual].to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} contains invalid state or torque samples.")
    data[SOLVE_TIME_COLUMN] = data[RAW_SOLVE_TIME_COLUMN]
    return reconstruct_offline_metrics(data, read_metadata(path))


def load_experiment(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Experiment log not found: {path}\nPass the CSV location explicitly if your configuration uses another log path."
        )
    data = pd.read_csv(path)
    if RAW_JOINT_POSITION_COLUMNS[0] in data:
        return load_minimal_experiment(path)
    if SOLVE_TIME_COLUMN not in data:
        data[SOLVE_TIME_COLUMN] = np.nan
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
        SOLVE_TIME_COLUMN,
        *DIAGNOSTIC_COLUMNS,
    ]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {missing_columns}")
    if data.empty:
        raise ValueError(f"{path.name} contains no experiment samples.")
    data = data.sort_values("time").reset_index(drop=True)
    data["solver_succeeded"] = parse_solver_status(data["solver_succeeded"])
    numeric_columns = [
        column
        for column in required_columns
        if column not in {"solver_succeeded", SOLVE_TIME_COLUMN, "condition_number"}
    ]
    numeric_values = data[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("The experiment log contains NaN or infinite samples.")
    actual_position = data[POSITION_COLUMNS].to_numpy(dtype=float)
    target_position = data[TARGET_COLUMNS].to_numpy(dtype=float)
    position_error = actual_position - target_position
    data["position_error_x_mm"] = position_error[:, 0] * 1000.0
    data["position_error_y_mm"] = position_error[:, 1] * 1000.0
    data["position_error_z_mm"] = position_error[:, 2] * 1000.0
    data["position_error_mm"] = np.linalg.norm(position_error, axis=1) * 1000.0
    data["orientation_error_deg"] = np.rad2deg(data["orientation_error_norm"])
    joint_velocity = data[JOINT_VELOCITY_COLUMNS].to_numpy(dtype=float)
    joint_torque = data[JOINT_TORQUE_COLUMNS].to_numpy(dtype=float)
    data["mechanical_power_w"] = np.sum(joint_velocity * joint_torque, axis=1)
    return data


def load_redundancy_experiment(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Redundancy log not found: {path}\nRun both qp_demo experiments first or pass --redundancy-csv explicitly."
        )
    data = pd.read_csv(path, comment="#")
    if RAW_JOINT_POSITION_COLUMNS[0] in data:
        return load_minimal_experiment(path)
    required_columns = [
        "time",
        *POSITION_COLUMNS,
        *TARGET_COLUMNS,
        *ORIENTATION_ERROR_COLUMNS,
        *JOINT_POSITION_COLUMNS,
        *ACTUAL_JOINT_ACCELERATION_COLUMNS,
    ]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {missing_columns}")
    if data.empty:
        raise ValueError(f"{path.name} contains no experiment samples.")
    data = data.sort_values("time").reset_index(drop=True)
    numeric_values = data[required_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("The redundancy log contains NaN or infinite samples.")
    actual_position = data[POSITION_COLUMNS].to_numpy(dtype=float)
    target_position = data[TARGET_COLUMNS].to_numpy(dtype=float)
    data["position_error_mm"] = np.linalg.norm(actual_position - target_position, axis=1) * 1000.0
    data["orientation_error_deg"] = np.rad2deg(data["orientation_error_norm"])
    return data


def analysis_window(data: pd.DataFrame, start_time: float) -> pd.DataFrame:
    selected = data.loc[data["time"] >= start_time]
    if len(selected) < 2:
        return data
    return selected


def shade_startup(axis: plt.Axes, start_time: float) -> None:
    (left, right) = axis.get_xlim()
    if left >= start_time:
        return
    axis.axvspan(
        max(left, 0.0), min(right, start_time), color="#999999", alpha=0.09, linewidth=0, zorder=0
    )


def save_figure(figure: plt.Figure, output_directory: Path, filename: str) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_directory / filename, bbox_inches="tight")


def project_trajectory_plane(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    target = data[TARGET_COLUMNS].to_numpy(dtype=float)
    actual = data[POSITION_COLUMNS].to_numpy(dtype=float)
    if target.shape[0] < 2:
        raise ValueError("At least two trajectory samples are required.")
    origin = target.mean(axis=0)
    (_, _, right_singular_vectors) = np.linalg.svd(target - origin, full_matrices=False)
    plane_basis = right_singular_vectors[:2].T
    projected_target = (target - origin) @ plane_basis
    projected_actual = (actual - origin) @ plane_basis
    return (projected_target, projected_actual)


def normalized_utilization(values: np.ndarray, bounds: Bounds) -> np.ndarray:
    center = 0.5 * (bounds.lower + bounds.upper)
    half_range = 0.5 * (bounds.upper - bounds.lower)
    return np.abs((values - center) / half_range)


def calculate_utilizations(data: pd.DataFrame, limits: JointLimits) -> dict[str, np.ndarray]:
    return {
        "Position": normalized_utilization(
            data[JOINT_POSITION_COLUMNS].to_numpy(dtype=float), limits.position
        ),
        "Velocity": normalized_utilization(
            data[JOINT_VELOCITY_COLUMNS].to_numpy(dtype=float), limits.velocity
        ),
        "Acceleration": normalized_utilization(
            data[JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float), limits.acceleration
        ),
        "Torque": normalized_utilization(
            data[JOINT_TORQUE_COLUMNS].to_numpy(dtype=float), limits.torque
        ),
    }


def joint_centering_cost(data: pd.DataFrame, bounds: Bounds) -> np.ndarray:
    normalized_offset = normalized_utilization(
        data[JOINT_POSITION_COLUMNS].to_numpy(dtype=float), bounds
    )
    return np.sum(normalized_offset**2, axis=1)


def add_offline_constraint_metrics(data: pd.DataFrame, limits: JointLimits) -> None:
    joint_position = data[JOINT_POSITION_COLUMNS].to_numpy(dtype=float)
    joint_velocity = data[JOINT_VELOCITY_COLUMNS].to_numpy(dtype=float)
    lower_margin = joint_position - limits.position.lower
    upper_margin = limits.position.upper - joint_position
    position_margin = np.minimum(lower_margin, upper_margin)
    data["minimum_joint_limit_margin_rad"] = np.min(position_margin, axis=1)
    data["joint4_upper_margin_rad"] = upper_margin[:, 3]
    distance_in_motion_direction = np.where(joint_velocity >= 0.0, upper_margin, lower_margin)
    braking_acceleration = np.where(
        joint_velocity >= 0.0, np.abs(limits.acceleration.lower), np.abs(limits.acceleration.upper)
    )
    braking_distance = joint_velocity**2 / (2.0 * braking_acceleration)
    braking_margin = distance_in_motion_direction - braking_distance
    data["minimum_braking_margin_rad"] = np.min(braking_margin, axis=1)
    data["joint4_braking_margin_rad"] = braking_margin[:, 3]
    commanded_acceleration = data[JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
    if np.isfinite(commanded_acceleration).any():
        data["commanded_acceleration_peak_utilization"] = np.nanmax(
            normalized_utilization(commanded_acceleration, limits.acceleration), axis=1
        )
    else:
        data["commanded_acceleration_peak_utilization"] = np.nan
    actual_acceleration = data[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
    data["actual_acceleration_peak_utilization"] = np.max(
        normalized_utilization(actual_acceleration, limits.acceleration), axis=1
    )


def error_peak_times(
    data: pd.DataFrame, count: int = 5, minimum_separation_s: float = 0.5
) -> np.ndarray:
    time = data["time"].to_numpy(dtype=float)
    error = data["position_error_mm"].to_numpy(dtype=float)
    selected = []
    for index in np.argsort(error)[::-1]:
        if all((abs(time[index] - time[other]) >= minimum_separation_s for other in selected)):
            selected.append(index)
        if len(selected) == count:
            break
    return np.sort(time[selected])


def plot_task_tracking(data: pd.DataFrame, output_directory: Path, start_time: float) -> None:
    (figure, axes) = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    trajectory_axis = axes[0, 0]
    tracking_axis = axes[0, 1]
    error_norm_axis = axes[1, 0]
    error_components_axis = axes[1, 1]
    window = analysis_window(data, start_time)
    (target_plane, actual_plane) = project_trajectory_plane(window)
    trajectory_axis.plot(
        target_plane[:, 0],
        target_plane[:, 1],
        color=TARGET_COLOR,
        linestyle="--",
        linewidth=1.9,
        label="Target",
    )
    trajectory_axis.plot(
        actual_plane[:, 0], actual_plane[:, 1], color=PRIMARY_COLOR, label=CONSTRAINED_QP_LABEL
    )
    trajectory_axis.set_xlabel("Trajectory-plane coordinate u [m]")
    trajectory_axis.set_ylabel("Trajectory-plane coordinate v [m]")
    trajectory_axis.set_title("End-effector trajectory")
    trajectory_axis.set_aspect("equal", adjustable="datalim")
    trajectory_axis.legend()
    for index, coordinate in enumerate(("x", "y", "z")):
        color = JOINT_COLORS[index]
        tracking_axis.plot(
            data["time"], data[POSITION_COLUMNS[index]], color=color, label=f"Actual {coordinate}"
        )
        tracking_axis.plot(
            data["time"],
            data[TARGET_COLUMNS[index]],
            color=color,
            linestyle="--",
            alpha=0.72,
            label=f"Target {coordinate}",
        )
    tracking_axis.set_xlabel("Time [s]")
    tracking_axis.set_ylabel("Cartesian position [m]")
    tracking_axis.set_title("Cartesian position tracking")
    tracking_axis.legend(ncol=2, fontsize=8)
    shade_startup(tracking_axis, start_time)
    error_norm_axis.plot(window["time"], window["position_error_mm"], color=PRIMARY_COLOR)
    error_norm_axis.set_xlabel("Time [s]")
    error_norm_axis.set_ylabel("Position error [mm]")
    error_norm_axis.set_title("Tracking error $\\|p-p_d\\|_2$")
    for index, coordinate in enumerate(("x", "y", "z")):
        error_components_axis.plot(
            window["time"],
            window[f"position_error_{coordinate}_mm"],
            color=JOINT_COLORS[index],
            label=coordinate,
        )
    error_components_axis.axhline(0.0, color=TARGET_COLOR, linewidth=0.8)
    error_components_axis.set_xlabel("Time [s]")
    error_components_axis.set_ylabel("Signed position error [mm]")
    error_components_axis.set_title("Cartesian error components")
    error_components_axis.legend(ncol=3)
    figure.suptitle(
        f"FR3 {CONSTRAINED_QP_LABEL}: Cartesian task tracking", fontsize=14, fontweight="semibold"
    )
    save_figure(figure, output_directory, "qp_task_tracking.png")


def plot_redundancy_comparison(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    (figure, axes) = plt.subplot_mosaic(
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
    qp_window = analysis_window(qp_data, start_time)
    redundancy_window = analysis_window(redundancy_data, start_time)
    for data, color, label in (
        (redundancy_window, SECONDARY_COLOR, CARTESIAN_IMPEDANCE_LABEL),
        (qp_window, PRIMARY_COLOR, CONSTRAINED_QP_LABEL),
    ):
        rms_error = np.sqrt(np.mean(data["position_error_mm"] ** 2))
        error_axis.plot(
            data["time"],
            data["position_error_mm"],
            color=color,
            label=f"{label} (RMS {rms_error:.2f} mm)",
        )
    error_axis.set_xlabel("Time [s]")
    error_axis.set_ylabel("Position error [mm]")
    error_axis.set_title("Tracking error $\\|p-p_d\\|_2$")
    error_axis.set_ylim(bottom=0.0)
    error_axis.legend()
    for data, color, label in (
        (redundancy_window, SECONDARY_COLOR, CARTESIAN_IMPEDANCE_LABEL),
        (qp_window, PRIMARY_COLOR, CONSTRAINED_QP_LABEL),
    ):
        rms_error = np.sqrt(np.mean(data["orientation_error_deg"] ** 2))
        orientation_axis.plot(
            data["time"],
            data["orientation_error_deg"],
            color=color,
            label=f"{label} (RMS {rms_error:.2f}°)",
        )
    orientation_axis.set_xlabel("Time [s]")
    orientation_axis.set_ylabel("Orientation error [deg]")
    orientation_axis.set_title("Orientation error $\\|e_R\\|_2$")
    orientation_axis.set_ylim(bottom=0.0)
    orientation_axis.legend()
    centering_axis.plot(
        redundancy_data["time"],
        joint_centering_cost(redundancy_data, limits.position),
        color=SECONDARY_COLOR,
        label=CARTESIAN_IMPEDANCE_LABEL,
    )
    centering_axis.plot(
        qp_data["time"],
        joint_centering_cost(qp_data, limits.position),
        color=PRIMARY_COLOR,
        label=CONSTRAINED_QP_LABEL,
    )
    centering_axis.set_xlabel("Time [s]")
    centering_axis.set_ylabel("Joint-centering cost")
    centering_axis.set_title("Redundancy objective")
    centering_axis.set_ylim(bottom=0.0)
    centering_axis.legend()
    shade_startup(centering_axis, start_time)
    joint_index = 3
    acceleration_axis.plot(
        redundancy_data["time"],
        redundancy_data[ACTUAL_JOINT_ACCELERATION_COLUMNS[joint_index]],
        color=SECONDARY_COLOR,
        label=CARTESIAN_IMPEDANCE_LABEL,
    )
    acceleration_axis.plot(
        qp_data["time"],
        qp_data[ACTUAL_JOINT_ACCELERATION_COLUMNS[joint_index]],
        color=PRIMARY_COLOR,
        label=CONSTRAINED_QP_LABEL,
    )
    acceleration_axis.axhline(
        limits.acceleration.lower[joint_index],
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.0,
        label="Acceleration limits",
    )
    acceleration_axis.axhline(
        limits.acceleration.upper[joint_index], color=LIMIT_COLOR, linestyle="--", linewidth=1.0
    )
    acceleration_axis.set_xlabel("Time [s]")
    acceleration_axis.set_ylabel("Actual joint acceleration [rad/s²]")
    acceleration_axis.set_title("Joint 4 acceleration")
    acceleration_axis.legend()
    shade_startup(acceleration_axis, start_time)
    qp_acceleration_utilization = normalized_utilization(
        qp_data[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float), limits.acceleration
    )
    redundancy_acceleration_utilization = normalized_utilization(
        redundancy_data[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float),
        limits.acceleration,
    )
    joint_indices = np.arange(JOINT_COUNT)
    bar_width = 0.36
    utilization_axis.bar(
        joint_indices - 0.5 * bar_width,
        100.0 * np.max(redundancy_acceleration_utilization, axis=0),
        width=bar_width,
        color=SECONDARY_COLOR,
        label=CARTESIAN_IMPEDANCE_LABEL,
    )
    utilization_axis.bar(
        joint_indices + 0.5 * bar_width,
        100.0 * np.max(qp_acceleration_utilization, axis=0),
        width=bar_width,
        color=PRIMARY_COLOR,
        label=CONSTRAINED_QP_LABEL,
    )
    utilization_axis.axhline(
        100.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.0, label="Acceleration limit"
    )
    utilization_axis.set_xticks(joint_indices, [f"J{index}" for index in range(1, JOINT_COUNT + 1)])
    utilization_axis.set_xlabel("Joint")
    utilization_axis.set_ylabel("Peak actual acceleration utilization [%]")
    utilization_axis.set_title("Acceleration-limit comparison (all samples)")
    utilization_axis.set_ylim(bottom=0.0)
    utilization_axis.legend()
    figure.suptitle(
        f"FR3 control comparison: {CARTESIAN_IMPEDANCE_LABEL} vs {CONSTRAINED_QP_LABEL}",
        fontsize=14,
        fontweight="semibold",
    )
    save_figure(figure, output_directory, "qp_redundancy_comparison.png")


def plot_joint_constraints(
    data: pd.DataFrame, limits: JointLimits, output_directory: Path, start_time: float
) -> None:
    (figure, axes) = plt.subplots(
        JOINT_COUNT, 4, figsize=(19, 15), sharex=True, layout="constrained"
    )
    groups = [
        ("Position [rad]", JOINT_POSITION_COLUMNS, limits.position),
        ("Velocity [rad/s]", JOINT_VELOCITY_COLUMNS, limits.velocity),
        ("Acceleration [rad/s²]", JOINT_ACCELERATION_COLUMNS, limits.acceleration),
        ("Torque [Nm]", JOINT_TORQUE_COLUMNS, limits.torque),
    ]
    time = data["time"].to_numpy(dtype=float)
    for joint_index in range(JOINT_COUNT):
        for group_index, (title, columns, bounds) in enumerate(groups):
            axis = axes[joint_index, group_index]
            values = data[columns[joint_index]].to_numpy(dtype=float)
            lower = bounds.lower[joint_index]
            upper = bounds.upper[joint_index]
            axis.axhspan(lower, upper, color=SUCCESS_COLOR, alpha=0.055)
            axis.axhline(lower, color=LIMIT_COLOR, linestyle="--", linewidth=0.9)
            axis.axhline(upper, color=LIMIT_COLOR, linestyle="--", linewidth=0.9)
            axis.plot(time, values, color=JOINT_COLORS[joint_index], linewidth=1.3)
            violated = (values < lower - VIOLATION_TOLERANCE) | (
                values > upper + VIOLATION_TOLERANCE
            )
            if np.any(violated):
                axis.scatter(time[violated], values[violated], color=LIMIT_COLOR, s=12, zorder=5)
            if joint_index == 0:
                axis.set_title(title)
            if group_index == 0:
                axis.set_ylabel(f"Joint $q_{{{joint_index + 1}}}$")
            if joint_index == JOINT_COUNT - 1:
                axis.set_xlabel("Time [s]")
            shade_startup(axis, start_time)
    figure.suptitle(
        "FR3 joint trajectories against position, velocity, acceleration and torque limits",
        fontsize=14,
        fontweight="semibold",
    )
    save_figure(figure, output_directory, "qp_joint_constraints.png")


def plot_constraint_utilization(
    data: pd.DataFrame, limits: JointLimits, output_directory: Path, start_time: float
) -> None:
    window = analysis_window(data, start_time)
    utilizations = calculate_utilizations(window, limits)
    labels = list(utilizations)
    peak_matrix = np.vstack([100.0 * values.max(axis=0) for values in utilizations.values()])
    (figure, axes) = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    heatmap_axis = axes[0, 0]
    timeline_axis = axes[0, 1]
    torque_axis = axes[1, 0]
    event_axis = axes[1, 1]
    colormap = LinearSegmentedColormap.from_list(
        "constraint_utilization", ["#e9f4eb", "#80b995", "#f1c766", "#c95d63"]
    )
    image = heatmap_axis.imshow(
        peak_matrix,
        aspect="auto",
        cmap=colormap,
        vmin=0.0,
        vmax=max(100.0, min(150.0, float(peak_matrix.max()))),
    )
    heatmap_axis.set_xticks(range(JOINT_COUNT), [f"J{index}" for index in range(1, 8)])
    heatmap_axis.set_yticks(range(len(labels)), labels)
    heatmap_axis.set_title("Peak constraint utilization [%]")
    heatmap_axis.grid(False)
    for row in range(peak_matrix.shape[0]):
        for column in range(peak_matrix.shape[1]):
            value = peak_matrix[row, column]
            heatmap_axis.text(
                column,
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                color="white" if value >= 110.0 else "#1f2937",
                fontsize=9,
                fontweight="semibold",
            )
    figure.colorbar(image, ax=heatmap_axis, label="Peak utilization [%]")
    for index, (label, values) in enumerate(utilizations.items()):
        timeline_axis.plot(
            window["time"], 100.0 * values.max(axis=1), color=JOINT_COLORS[index], label=label
        )
    timeline_axis.axhline(
        100.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.2, label="Constraint limit"
    )
    timeline_axis.set_xlabel("Time [s]")
    timeline_axis.set_ylabel("Maximum utilization [%]")
    timeline_axis.set_title("Most-loaded joint in each constraint group")
    timeline_axis.legend(ncol=2, fontsize=8)
    torque_peaks = 100.0 * utilizations["Torque"].max(axis=0)
    torque_axis.bar(np.arange(JOINT_COUNT), torque_peaks, color=JOINT_COLORS, width=0.68)
    torque_axis.axhline(100.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.2)
    torque_axis.set_xticks(range(JOINT_COUNT), [f"J{index}" for index in range(1, 8)])
    torque_axis.set_ylabel("Peak torque utilization [%]")
    torque_axis.set_title("Peak torque demand per joint")
    near_counts = [
        int(np.count_nonzero(values >= NEAR_LIMIT_THRESHOLD)) for values in utilizations.values()
    ]
    violation_counts = [
        int(np.count_nonzero(values > 1.0 + VIOLATION_TOLERANCE))
        for values in utilizations.values()
    ]
    locations = np.arange(len(labels))
    event_axis.bar(locations - 0.19, near_counts, width=0.38, label="At least 95%")
    event_axis.bar(
        locations + 0.19, violation_counts, width=0.38, color=LIMIT_COLOR, label="Above 100%"
    )
    event_axis.set_xticks(locations, labels, rotation=15)
    event_axis.set_ylabel("Joint-sample count")
    event_axis.set_title("Near-limit and violating samples")
    event_axis.legend()
    figure.suptitle(
        f"FR3 {CONSTRAINED_QP_LABEL}: constraint activity and actuator demand",
        fontsize=14,
        fontweight="semibold",
    )
    save_figure(figure, output_directory, "qp_constraint_utilization.png")


def plot_jacobian_diagnostics(
    data: pd.DataFrame, output_directory: Path, start_time: float
) -> None:
    (figure, axes) = plt.subplots(2, 2, figsize=(13, 9), sharex=True, layout="constrained")
    minimum_axis = axes[0, 0]
    maximum_axis = axes[0, 1]
    condition_axis = axes[1, 0]
    manipulability_axis = axes[1, 1]
    minimum_axis.plot(data["time"], data["min_singular_value"], color=PRIMARY_COLOR)
    minimum_axis.axhline(0.0, color=TARGET_COLOR, linestyle=":", linewidth=1.0)
    minimum_axis.set_ylabel("Minimum singular value")
    minimum_axis.set_title("Smallest singular value $\\sigma_{\\min}$")
    maximum_axis.plot(data["time"], data["max_singular_value"], color=SECONDARY_COLOR)
    maximum_axis.set_ylabel("Maximum singular value")
    maximum_axis.set_title("Largest singular value $\\sigma_{\\max}$")
    condition = data["condition_number"].to_numpy(dtype=float)
    finite_condition = np.isfinite(condition) & (condition > 0.0)
    if np.any(finite_condition):
        condition_axis.plot(
            data.loc[finite_condition, "time"],
            data.loc[finite_condition, "condition_number"],
            color=PRIMARY_COLOR,
        )
        condition_axis.set_yscale("log")
    condition_axis.set_xlabel("Time [s]")
    condition_axis.set_ylabel("Condition number")
    condition_axis.set_title("Jacobian condition number $\\kappa(J)$")
    manipulability_axis.plot(data["time"], data["manipulability"], color=SUCCESS_COLOR)
    manipulability_axis.set_xlabel("Time [s]")
    manipulability_axis.set_ylabel("Manipulability")
    manipulability_axis.set_title("Yoshikawa manipulability $w(J)$")
    for axis in axes.flat:
        shade_startup(axis, start_time)
    figure.suptitle(
        f"FR3 {CONSTRAINED_QP_LABEL}: Jacobian singularity diagnostics",
        fontsize=14,
        fontweight="semibold",
    )
    save_figure(figure, output_directory, "qp_jacobian_diagnostics.png")


def plot_solver_and_effort(
    data: pd.DataFrame, limits: JointLimits, output_directory: Path, start_time: float
) -> None:
    window = analysis_window(data, start_time)
    (figure, axes) = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    status_axis = axes[0, 0]
    distribution_axis = axes[0, 1]
    torque_axis = axes[1, 0]
    power_axis = axes[1, 1]
    status = data["solver_succeeded"].to_numpy(dtype=int)
    status_axis.step(data["time"], status, where="post", color=SUCCESS_COLOR)
    failed = status == 0
    if np.any(failed):
        status_axis.scatter(
            data.loc[failed, "time"],
            status[failed],
            color=LIMIT_COLOR,
            s=20,
            zorder=4,
            label="Failure",
        )
        status_axis.legend()
    status_axis.set_ylim(-0.15, 1.15)
    status_axis.set_yticks([0, 1], ["Failed", "Solved"])
    status_axis.set_xlabel("Time [s]")
    status_axis.set_title("QP solver status")
    shade_startup(status_axis, start_time)
    errors = window["position_error_mm"].to_numpy(dtype=float)
    distribution_axis.hist(
        errors, bins=min(35, max(8, int(np.sqrt(errors.size)))), color=PRIMARY_COLOR, alpha=0.85
    )
    distribution_axis.axvline(
        float(np.percentile(errors, 95)), color=LIMIT_COLOR, linestyle="--", label="95th percentile"
    )
    distribution_axis.set_xlabel("Tracking error [mm]")
    distribution_axis.set_ylabel("Sample count")
    distribution_axis.set_title("Steady-state tracking error distribution")
    distribution_axis.legend()
    torque = window[JOINT_TORQUE_COLUMNS].to_numpy(dtype=float)
    rms_torque = np.sqrt(np.mean(torque**2, axis=0))
    peak_torque = np.max(np.abs(torque), axis=0)
    locations = np.arange(JOINT_COUNT)
    torque_axis.bar(locations - 0.19, rms_torque, width=0.38, label="RMS")
    torque_axis.bar(
        locations + 0.19, peak_torque, width=0.38, color=SECONDARY_COLOR, label="Peak absolute"
    )
    torque_axis.scatter(
        locations,
        np.maximum(np.abs(limits.torque.lower), np.abs(limits.torque.upper)),
        color=LIMIT_COLOR,
        marker="_",
        s=190,
        linewidths=2.0,
        label="Torque limit",
    )
    torque_axis.set_xticks(locations, [f"J{index}" for index in range(1, 8)])
    torque_axis.set_ylabel("Torque [Nm]")
    torque_axis.set_title("Joint torque demand")
    torque_axis.legend(ncol=2, fontsize=8)
    power_axis.plot(window["time"], window["mechanical_power_w"], color=PRIMARY_COLOR)
    power_axis.axhline(0.0, color=TARGET_COLOR, linewidth=0.8)
    power_axis.set_xlabel("Time [s]")
    power_axis.set_ylabel("Signed joint mechanical power [W]")
    power_axis.set_title("Joint mechanical power $\\sum_i \\tau_i \\dot q_i$")
    figure.suptitle(
        f"FR3 {CONSTRAINED_QP_LABEL}: solver outcome and control effort",
        fontsize=14,
        fontweight="semibold",
    )
    save_figure(figure, output_directory, "qp_solver_and_effort.png")


def plot_task_and_redundancy_performance(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    (figure, axes) = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    trajectory_axis = axes[0, 0]
    position_axis = axes[0, 1]
    orientation_axis = axes[1, 0]
    centering_axis = axes[1, 1]
    target = qp_data[TARGET_COLUMNS].to_numpy(dtype=float)
    origin = target.mean(axis=0)
    (_, _, right_singular_vectors) = np.linalg.svd(target - origin, full_matrices=False)
    plane_basis = right_singular_vectors[:2].T
    for values, color, linestyle, label in (
        (target, TARGET_COLOR, "--", "Target"),
        (
            redundancy_data[POSITION_COLUMNS].to_numpy(dtype=float),
            SECONDARY_COLOR,
            "-",
            CARTESIAN_IMPEDANCE_LABEL,
        ),
        (qp_data[POSITION_COLUMNS].to_numpy(dtype=float), PRIMARY_COLOR, "-", CONSTRAINED_QP_LABEL),
    ):
        projected = (values - origin) @ plane_basis
        trajectory_axis.plot(
            projected[:, 0],
            projected[:, 1],
            color=color,
            linestyle=linestyle,
            linewidth=1.7,
            label=label,
        )
    trajectory_axis.set_xlabel("Trajectory-plane coordinate u [m]")
    trajectory_axis.set_ylabel("Trajectory-plane coordinate v [m]")
    trajectory_axis.set_title("End-effector trajectory")
    trajectory_axis.set_aspect("equal", adjustable="datalim")
    trajectory_axis.legend(fontsize=8)
    qp_window = analysis_window(qp_data, start_time)
    redundancy_window = analysis_window(redundancy_data, start_time)
    for data, color, label in (
        (redundancy_window, SECONDARY_COLOR, CARTESIAN_IMPEDANCE_LABEL),
        (qp_window, PRIMARY_COLOR, CONSTRAINED_QP_LABEL),
    ):
        position_rms = np.sqrt(np.mean(data["position_error_mm"] ** 2))
        orientation_rms = np.sqrt(np.mean(data["orientation_error_deg"] ** 2))
        position_axis.plot(
            data["time"],
            data["position_error_mm"],
            color=color,
            label=f"{label} (RMS {position_rms:.2f} mm)",
        )
        orientation_axis.plot(
            data["time"],
            data["orientation_error_deg"],
            color=color,
            label=f"{label} (RMS {orientation_rms:.2f}°)",
        )
        centering_axis.plot(
            data["time"], joint_centering_cost(data, limits.position), color=color, label=label
        )
    position_axis.set_ylabel("Position error [mm]")
    position_axis.set_title("Position error $\\|p-p_d\\|_2$")
    orientation_axis.set_ylabel("Orientation error [deg]")
    orientation_axis.set_title("Orientation error $\\|e_R\\|_2$")
    centering_axis.set_ylabel("Joint-centering cost")
    centering_axis.set_title("Nullspace behavior")
    for axis in (position_axis, orientation_axis, centering_axis):
        axis.set_xlabel("Time [s]")
        axis.set_ylim(bottom=0.0)
        axis.legend(fontsize=8)
    for peak_time in error_peak_times(qp_window):
        for axis in (position_axis, orientation_axis, centering_axis):
            axis.axvline(peak_time, color=LIMIT_COLOR, linestyle=":", linewidth=0.8, alpha=0.55)
    figure.suptitle("Task and redundancy performance", fontsize=14, fontweight="semibold")
    save_figure(figure, output_directory, "qp_task_and_redundancy_performance.png")


def plot_constraint_fulfillment(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    qp_window = analysis_window(qp_data, start_time)
    redundancy_window = analysis_window(redundancy_data, start_time)
    qp_commanded = qp_window[JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
    qp_actual = qp_window[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
    redundancy_actual = redundancy_window[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
    utilization_rows = (
        normalized_utilization(qp_commanded, limits.acceleration),
        normalized_utilization(qp_actual, limits.acceleration),
        normalized_utilization(redundancy_actual, limits.acceleration),
    )
    peak_utilization = 100.0 * np.vstack([values.max(axis=0) for values in utilization_rows])
    (figure, axes) = plt.subplots(
        2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": (1.0, 2.0)}, layout="constrained"
    )
    (heatmap_axis, timeline_axis) = axes
    image = heatmap_axis.imshow(
        peak_utilization,
        aspect="auto",
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=max(100.0, min(200.0, float(peak_utilization.max()))),
    )
    heatmap_axis.set_xticks(
        range(JOINT_COUNT), [f"J{index}" for index in range(1, JOINT_COUNT + 1)]
    )
    heatmap_axis.set_yticks(range(3), ["QP commanded", "QP actual", "Impedance actual"])
    heatmap_axis.set_title("Peak acceleration utilization [%]")
    heatmap_axis.grid(False)
    for row in range(peak_utilization.shape[0]):
        for column in range(peak_utilization.shape[1]):
            value = peak_utilization[row, column]
            heatmap_axis.text(
                column,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white" if value >= 110.0 else "#1f2937",
                fontweight="semibold",
            )
    figure.colorbar(image, ax=heatmap_axis, label="Peak utilization [%]")
    critical_joint = 3
    lower = limits.acceleration.lower[critical_joint]
    upper = limits.acceleration.upper[critical_joint]
    timeline_axis.axhspan(
        lower, upper, color=SUCCESS_COLOR, alpha=0.1, label="Allowed acceleration region"
    )
    timeline_axis.axhline(lower, color=LIMIT_COLOR, linestyle="--")
    timeline_axis.axhline(upper, color=LIMIT_COLOR, linestyle="--")
    timeline_axis.plot(
        redundancy_window["time"],
        redundancy_actual[:, critical_joint],
        color=SECONDARY_COLOR,
        label=f"{CARTESIAN_IMPEDANCE_LABEL} actual",
    )
    timeline_axis.plot(
        qp_window["time"],
        qp_commanded[:, critical_joint],
        color=PRIMARY_COLOR,
        linewidth=1.7,
        label="QP commanded",
    )
    timeline_axis.plot(
        qp_window["time"],
        qp_actual[:, critical_joint],
        color=TARGET_COLOR,
        linewidth=1.1,
        alpha=0.78,
        label="QP MuJoCo actual (same physics step)",
    )
    timeline_axis.set_xlabel("Time [s]")
    timeline_axis.set_ylabel("Joint acceleration [rad/s²]")
    timeline_axis.set_title(f"Most-loaded joint: J{critical_joint + 1}")
    timeline_axis.legend(fontsize=8, ncol=2)
    figure.suptitle(
        "Constraint fulfillment: command versus reality", fontsize=14, fontweight="semibold"
    )
    save_figure(figure, output_directory, "qp_constraint_fulfillment.png")


def plot_singularity_and_control_effort(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    qp_window = analysis_window(qp_data, start_time)
    redundancy_window = analysis_window(redundancy_data, start_time)
    (figure, axes) = plt.subplots(4, 1, figsize=(14, 12), sharex=True, layout="constrained")
    (condition_axis, margin_axis, feasibility_axis, solver_axis) = axes
    for data, color, label in (
        (redundancy_window, SECONDARY_COLOR, CARTESIAN_IMPEDANCE_LABEL),
        (qp_window, PRIMARY_COLOR, CONSTRAINED_QP_LABEL),
    ):
        finite = np.isfinite(data["condition_number"]) & (data["condition_number"] > 0.0)
        condition_axis.plot(
            data.loc[finite, "time"], data.loc[finite, "condition_number"], color=color, label=label
        )
        margin_axis.plot(
            data["time"],
            data["joint4_upper_margin_rad"],
            color=color,
            label=f"{label}: position margin",
        )
        margin_axis.plot(
            data["time"],
            data["joint4_braking_margin_rad"],
            color=color,
            linestyle="--",
            alpha=0.8,
            label=f"{label}: braking margin",
        )
    condition_axis.set_yscale("log")
    condition_axis.set_ylabel("Condition number")
    condition_axis.set_title(
        "Full 6D Jacobian conditioning $\\kappa(J)$ ([angular; linear], mixed units)"
    )
    condition_axis.legend(fontsize=8)
    margin_axis.axhline(0.0, color=LIMIT_COLOR, linestyle="--", linewidth=1.0)
    margin_axis.set_ylabel("J4 margin [rad]")
    margin_axis.set_title("J4 upper-limit distance and velocity-dependent braking margin")
    margin_axis.legend(fontsize=8, ncol=2)
    feasibility_utilization_axis = feasibility_axis.twinx()
    for data, color, label in (
        (redundancy_window, SECONDARY_COLOR, CARTESIAN_IMPEDANCE_LABEL),
        (qp_window, PRIMARY_COLOR, CONSTRAINED_QP_LABEL),
    ):
        feasibility_axis.plot(
            data["time"], data["position_error_mm"], color=color, label=f"{label}: position error"
        )
    feasibility_utilization_axis.plot(
        qp_window["time"],
        100.0 * qp_window["commanded_acceleration_peak_utilization"],
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.1,
        label="QP commanded acceleration utilization",
    )
    feasibility_axis.set_ylabel("Position error [mm]")
    feasibility_utilization_axis.set_ylabel("Acceleration utilization [%]")
    feasibility_axis.set_title(
        "Task-feasibility proxy: tracking error versus acceleration saturation"
    )
    feasibility_axis.legend(loc="upper left", fontsize=8)
    feasibility_utilization_axis.legend(loc="upper right", fontsize=8)
    solve_time = qp_window[SOLVE_TIME_COLUMN].to_numpy(dtype=float)
    finite_solve_time = np.isfinite(solve_time)
    if np.any(finite_solve_time):
        solver_axis.plot(
            qp_window.loc[finite_solve_time, "time"],
            solve_time[finite_solve_time],
            color=PRIMARY_COLOR,
            label="OSQP solve time",
        )
    else:
        solver_axis.text(
            0.5,
            0.5,
            "solve_time_us is unavailable; rerun fr3_qp_demo",
            transform=solver_axis.transAxes,
            ha="center",
            va="center",
        )
    failed = ~qp_window["solver_succeeded"].to_numpy(dtype=bool)
    if np.any(failed):
        marker_height = (
            float(np.nanmax(solve_time[finite_solve_time])) if np.any(finite_solve_time) else 0.0
        )
        solver_axis.scatter(
            qp_window.loc[failed, "time"],
            np.full(np.count_nonzero(failed), marker_height),
            color=LIMIT_COLOR,
            marker="x",
            s=35,
            label="Solver failure",
            zorder=5,
        )
    solver_axis.set_xlabel("Time [s]")
    solver_axis.set_ylabel("Solve time [µs]")
    solver_axis.set_title("OSQP solve time and status")
    if np.any(finite_solve_time) or np.any(failed):
        solver_axis.legend(fontsize=8)
    for peak_time in error_peak_times(qp_window):
        for axis in axes:
            axis.axvline(peak_time, color=LIMIT_COLOR, linestyle=":", linewidth=0.8, alpha=0.55)
    figure.suptitle("Scenario difficulty and control effort", fontsize=14, fontweight="semibold")
    save_figure(figure, output_directory, "qp_scenario_difficulty_and_control_effort.png")


def constraint_statistics(
    values: np.ndarray, bounds: Bounds, timestep: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    utilization_values = normalized_utilization(values, bounds)
    peak = np.full(JOINT_COUNT, np.nan)
    for joint in range(JOINT_COUNT):
        joint_values = utilization_values[:, joint]
        if np.isfinite(joint_values).any():
            peak[joint] = np.nanmax(joint_values)
    violation = finite & (
        (values < bounds.lower - VIOLATION_TOLERANCE)
        | (values > bounds.upper + VIOLATION_TOLERANCE)
    )
    count = np.sum(violation, axis=0)
    return (peak, count, count * timestep)


def finite_correlation(first: np.ndarray, second: np.ndarray) -> float:
    finite = np.isfinite(first) & np.isfinite(second)
    if np.count_nonzero(finite) < 2:
        return np.nan
    return float(np.corrcoef(first[finite], second[finite])[0, 1])


def save_summaries(
    qp_data: pd.DataFrame,
    redundancy_data: pd.DataFrame,
    limits: JointLimits,
    output_directory: Path,
    start_time: float,
) -> None:
    summary_rows = []
    joint_rows = []
    peak_rows = []
    for data, label in (
        (redundancy_data, CARTESIAN_IMPEDANCE_LABEL),
        (qp_data, CONSTRAINED_QP_LABEL),
    ):
        startup = data.loc[data["time"] < start_time]
        steady = analysis_window(data, start_time)
        metadata = data.attrs.get("metadata", {})
        timestep = float(metadata.get("control_period_s", np.nan))
        for window_name, window in (("startup", startup), ("steady_state", steady)):
            if window.empty:
                continue
            summary_rows.extend(
                [
                    {
                        "controller": label,
                        "window": window_name,
                        "metric": "position_rmse_mm",
                        "value": float(np.sqrt(np.mean(window["position_error_mm"] ** 2))),
                    },
                    {
                        "controller": label,
                        "window": window_name,
                        "metric": "orientation_rmse_deg",
                        "value": float(np.sqrt(np.mean(window["orientation_error_deg"] ** 2))),
                    },
                ]
            )
        commanded_acceleration = steady[JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
        actual_acceleration = steady[ACTUAL_JOINT_ACCELERATION_COLUMNS].to_numpy(dtype=float)
        commanded_torque = steady[JOINT_TORQUE_COLUMNS].to_numpy(dtype=float)
        actual_torque = steady[ACTUAL_ACTUATOR_TORQUE_COLUMNS].to_numpy(dtype=float)
        commanded_acceleration_stats = constraint_statistics(
            commanded_acceleration, limits.acceleration, timestep
        )
        actual_acceleration_stats = constraint_statistics(
            actual_acceleration, limits.acceleration, timestep
        )
        commanded_torque_stats = constraint_statistics(commanded_torque, limits.torque, timestep)
        actual_torque_stats = constraint_statistics(actual_torque, limits.torque, timestep)
        for joint in range(JOINT_COUNT):
            difference = commanded_acceleration[:, joint] - actual_acceleration[:, joint]
            finite_difference = difference[np.isfinite(difference)]
            joint_rows.append(
                {
                    "controller": label,
                    "joint": f"J{joint + 1}",
                    "commanded_acceleration_peak_utilization_pct": 100.0
                    * commanded_acceleration_stats[0][joint],
                    "actual_acceleration_peak_utilization_pct": 100.0
                    * actual_acceleration_stats[0][joint],
                    "commanded_acceleration_violation_count": commanded_acceleration_stats[1][
                        joint
                    ],
                    "actual_acceleration_violation_count": actual_acceleration_stats[1][joint],
                    "actual_acceleration_violation_duration_s": actual_acceleration_stats[2][joint],
                    "commanded_torque_peak_utilization_pct": 100.0
                    * commanded_torque_stats[0][joint],
                    "actual_actuator_torque_peak_utilization_pct": 100.0
                    * actual_torque_stats[0][joint],
                    "commanded_torque_violation_count": commanded_torque_stats[1][joint],
                    "actual_actuator_torque_violation_count": actual_torque_stats[1][joint],
                    "actual_actuator_torque_violation_duration_s": actual_torque_stats[2][joint],
                    "command_actual_acceleration_rms_error_rad_s2": (
                        float(np.sqrt(np.mean(finite_difference**2)))
                        if finite_difference.size
                        else np.nan
                    ),
                    "command_actual_acceleration_peak_error_rad_s2": (
                        float(np.max(np.abs(finite_difference)))
                        if finite_difference.size
                        else np.nan
                    ),
                }
            )
        position_error = steady["position_error_mm"].to_numpy(dtype=float)
        condition = steady["condition_number"].to_numpy(dtype=float)
        joint_margin = steady["minimum_joint_limit_margin_rad"].to_numpy(dtype=float)
        acceleration_saturation = steady["commanded_acceleration_peak_utilization"].to_numpy(
            dtype=float
        )
        if not np.isfinite(acceleration_saturation).any():
            acceleration_saturation = steady["actual_acceleration_peak_utilization"].to_numpy(
                dtype=float
            )
        summary_rows.extend(
            [
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "minimum_singular_value",
                    "value": float(steady["min_singular_value"].min()),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "maximum_condition_number_mixed_units",
                    "value": float(steady["condition_number"].max()),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "minimum_joint_limit_margin_rad",
                    "value": float(steady["minimum_joint_limit_margin_rad"].min()),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "minimum_braking_margin_rad",
                    "value": float(steady["minimum_braking_margin_rad"].min()),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "braking_unsafe_sample_count",
                    "value": int(np.count_nonzero(steady["minimum_braking_margin_rad"] < 0.0)),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "position_error_condition_correlation",
                    "value": finite_correlation(position_error, condition),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "position_error_joint_margin_correlation",
                    "value": finite_correlation(position_error, joint_margin),
                },
                {
                    "controller": label,
                    "window": "steady_state",
                    "metric": "position_error_acceleration_saturation_correlation",
                    "value": finite_correlation(position_error, acceleration_saturation),
                },
            ]
        )
        for peak_time in error_peak_times(steady):
            row = steady.iloc[np.argmin(np.abs(steady["time"].to_numpy() - peak_time))]
            peak_rows.append(
                {
                    "controller": label,
                    "time_s": row["time"],
                    "position_error_mm": row["position_error_mm"],
                    "condition_number_mixed_units": row["condition_number"],
                    "minimum_joint_limit_margin_rad": row["minimum_joint_limit_margin_rad"],
                    "minimum_braking_margin_rad": row["minimum_braking_margin_rad"],
                    "acceleration_peak_utilization_pct": 100.0
                    * acceleration_saturation[
                        np.argmin(np.abs(steady["time"].to_numpy() - peak_time))
                    ],
                }
            )
    qp_window = analysis_window(qp_data, start_time)
    solve_time = qp_window[SOLVE_TIME_COLUMN].to_numpy(dtype=float)
    finite_solve_time = solve_time[np.isfinite(solve_time)]
    control_period_us = 1000000.0 * float(
        qp_data.attrs.get("metadata", {}).get("control_period_s", np.nan)
    )
    if finite_solve_time.size:
        for metric, value in (
            ("solver_time_mean_us", np.mean(finite_solve_time)),
            ("solver_time_p95_us", np.percentile(finite_solve_time, 95)),
            ("solver_time_max_us", np.max(finite_solve_time)),
            ("solver_time_max_control_period_ratio", np.max(finite_solve_time) / control_period_us),
        ):
            summary_rows.append(
                {
                    "controller": CONSTRAINED_QP_LABEL,
                    "window": "steady_state",
                    "metric": metric,
                    "value": float(value),
                }
            )
    output_directory.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    joint_summary = pd.DataFrame(joint_rows)
    error_peaks = pd.DataFrame(peak_rows)
    summary.to_csv(output_directory / "qp_summary.csv", index=False)
    joint_summary.to_csv(output_directory / "qp_joint_summary.csv", index=False)
    error_peaks.to_csv(output_directory / "qp_error_peaks.csv", index=False)
    print("\nExperiment summary:\n")
    print(summary.to_string(index=False))


def validate_hocbf_ablation_pair(
    baseline_data: pd.DataFrame, hocbf_data: pd.DataFrame, start_time: float = 0.0
) -> None:
    baseline_metadata = baseline_data.attrs.get("metadata", {})
    hocbf_metadata = hocbf_data.attrs.get("metadata", {})
    expected_differences = {
        "ablation_group", "controller_name", "controller_type", "hocbf_constraints_enabled"
    }
    actual_differences = {
        key for key in baseline_metadata.keys() | hocbf_metadata.keys()
        if baseline_metadata.get(key) != hocbf_metadata.get(key)
    }
    unexpected_differences = actual_differences - expected_differences
    if unexpected_differences:
        raise ValueError(f"HOCBF ablation metadata differs outside the controller switch: {sorted(unexpected_differences)}")
    if baseline_metadata.get("hocbf_constraints_enabled") != "false":
        raise ValueError("The baseline log has HOCBF constraints enabled.")
    if hocbf_metadata.get("hocbf_constraints_enabled") != "true":
        raise ValueError("The HOCBF log does not have HOCBF constraints enabled.")
    baseline_time = baseline_data["time"].to_numpy(dtype=float)
    hocbf_time = hocbf_data["time"].to_numpy(dtype=float)
    if baseline_time.shape != hocbf_time.shape or not np.allclose(baseline_time, hocbf_time, rtol=0.0, atol=1e-12):
        raise ValueError("HOCBF ablation logs do not use the same sample time grid.")
    initial_columns = [*RAW_JOINT_POSITION_COLUMNS, *RAW_JOINT_VELOCITY_COLUMNS]
    if not np.allclose(baseline_data.loc[0, initial_columns].to_numpy(dtype=float), hocbf_data.loc[0, initial_columns].to_numpy(dtype=float), rtol=0.0, atol=1e-12):
        raise ValueError("HOCBF ablation logs do not start from the same joint state.")
    for path_label, data in (("baseline", baseline_data), ("HOCBF", hocbf_data)):
        missing = [column for column in HOCBF_RAW_COLUMNS if column not in data]
        if missing:
            raise ValueError(f"The {path_label} log is missing HOCBF columns: {missing}")
        window = analysis_window(data, start_time)
        unavailable = [column for column in HOCBF_RAW_COLUMNS if not data[column].loc[window.index].notna().any()]
        if unavailable:
            raise ValueError(f"The {path_label} analysis window has no observations for: {unavailable}")


def analyze_hocbf_ablation(
    baseline_data: pd.DataFrame,
    hocbf_data: pd.DataFrame,
    output_directory: Path,
    start_time: float,
) -> None:
    validate_hocbf_ablation_pair(baseline_data, hocbf_data, start_time)
    baseline_metadata = baseline_data.attrs.get("metadata", {})
    hocbf_metadata = hocbf_data.attrs.get("metadata", {})
    baseline_window = analysis_window(baseline_data, start_time)
    hocbf_window = analysis_window(hocbf_data, start_time)
    for path_label, data in (("baseline", baseline_window), ("HOCBF", hocbf_window)):
        unavailable = [column for column in HOCBF_RAW_COLUMNS if not data[column].notna().any()]
        if unavailable:
            raise ValueError(
                f"The {path_label} analysis window has no observations for: {unavailable}"
            )
    (figure, axes) = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    labels_and_data = (
        (CONSTRAINED_QP_LABEL, baseline_window, PRIMARY_COLOR),
        (HOCBF_QP_LABEL, hocbf_window, SECONDARY_COLOR),
    )
    for label, data, color in labels_and_data:
        axes[0, 0].plot(data["time"], data["position_error_mm"], color=color, label=label)
        axes[0, 1].plot(data["time"], data["condition_number"], color=color, label=label)
        axes[1, 0].plot(
            data["time"],
            1000.0 * data["minimum_evaluated_clearance_m"],
            color=color,
            label=label,
        )
        axes[1, 1].plot(
            data["time"],
            data["maximum_hocbf_constraint_violation_m_s2"],
            color=color,
            label=label,
        )
    safety_distance_mm = 1000.0 * float(hocbf_metadata["hocbf_safety_distance_m"])
    axes[1, 0].axhline(
        safety_distance_mm,
        color=LIMIT_COLOR,
        linestyle="--",
        label="Safety distance",
    )
    axis_settings = (
        (axes[0, 0], "Position error", "Error [mm]"),
        (axes[0, 1], "Jacobian condition number", "Condition number"),
        (axes[1, 0], "Minimum evaluated clearance", "Clearance [mm]"),
        (axes[1, 1], "HOCBF constraint violation", "Violation [m/s²]"),
    )
    for axis, title, ylabel in axis_settings:
        axis.set_title(title)
        axis.set_xlabel("Time [s]")
        axis.set_ylabel(ylabel)
        axis.legend()
    axes[1, 1].set_yscale("symlog", linthresh=1e-7)
    figure.suptitle("FR3 inverse-dynamics QP HOCBF ablation", fontsize=14, fontweight="semibold")
    save_figure(figure, output_directory, "hocbf_ablation.png")

    summary_rows = []
    for label, data, _ in labels_and_data:
        summary_rows.extend(
            [
                {
                    "controller": label,
                    "metric": "position_rmse_mm",
                    "value": float(np.sqrt(np.mean(data["position_error_mm"] ** 2))),
                },
                {
                    "controller": label,
                    "metric": "minimum_clearance_m",
                    "value": float(data["minimum_evaluated_clearance_m"].min()),
                },
                {
                    "controller": label,
                    "metric": "minimum_hocbf_h_m",
                    "value": float(data["minimum_hocbf_h_m"].min()),
                },
                {
                    "controller": label,
                    "metric": "minimum_hocbf_psi1_m_s",
                    "value": float(data["minimum_hocbf_psi1_m_s"].min()),
                },
                {
                    "controller": label,
                    "metric": "maximum_hocbf_constraint_violation_m_s2",
                    "value": float(data["maximum_hocbf_constraint_violation_m_s2"].max()),
                },
            ]
        )
        for column in HOCBF_RAW_COLUMNS:
            summary_rows.append(
                {
                    "controller": label,
                    "metric": f"{column}_available_sample_count",
                    "value": int(data[column].notna().sum()),
                }
            )
    output_directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(
        output_directory / "hocbf_ablation_summary.csv", index=False
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze FR3 inverse-dynamics QP experiment logs.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Path to the QP experiment CSV log.",
    )
    parser.add_argument(
        "--redundancy-csv",
        type=Path,
        default=DEFAULT_REDUNDANCY_LOG_PATH,
        help="Path to the damped-least-squares redundancy experiment CSV log.",
    )
    parser.add_argument(
        "--hocbf-csv",
        type=Path,
        default=None,
        help="QP + HOCBF CSV; enables strict HOCBF ablation analysis against csv_path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated figures and summary tables.",
    )
    parser.add_argument(
        "--limits-json",
        type=Path,
        default=None,
        help="JSON file containing the exact limits used by the controller.",
    )
    parser.add_argument(
        "--analysis-start",
        type=float,
        default=5.0,
        help="Time after which steady-state statistics are calculated.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening interactive plot windows.",
    )
    parser.add_argument(
        "--debug-plots",
        action="store_true",
        help="Also generate the detailed legacy plots used for local debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    configure_plot_style()
    data = load_experiment(args.csv_path)
    output_directory = args.output_dir or args.csv_path.parent
    if args.hocbf_csv is not None:
        hocbf_data = load_experiment(args.hocbf_csv)
        analyze_hocbf_ablation(
            data,
            hocbf_data,
            output_directory,
            args.analysis_start,
        )
        print(f"Saved HOCBF ablation analysis to: {output_directory.resolve()}")
        if not args.no_show:
            plt.show()
        return
    redundancy_data = load_redundancy_experiment(args.redundancy_csv)
    if args.limits_json is not None:
        limits = load_joint_limits(args.limits_json)
    elif "metadata" in data.attrs:
        limits = joint_limits_from_metadata(data.attrs["metadata"])
        redundancy_limits = joint_limits_from_metadata(redundancy_data.attrs["metadata"])
        for qp_bounds, redundancy_bounds in (
            (limits.position, redundancy_limits.position),
            (limits.velocity, redundancy_limits.velocity),
            (limits.acceleration, redundancy_limits.acceleration),
            (limits.torque, redundancy_limits.torque),
        ):
            if not (
                np.allclose(qp_bounds.lower, redundancy_bounds.lower)
                and np.allclose(qp_bounds.upper, redundancy_bounds.upper)
            ):
                raise ValueError("QP and impedance metadata use different joint limits.")
    else:
        limits = load_joint_limits(None)
    add_offline_constraint_metrics(data, limits)
    add_offline_constraint_metrics(redundancy_data, limits)
    if args.limits_json is None and "metadata" in data.attrs:
        print("Using the exact joint limits saved in experiment metadata.")
    elif args.limits_json is None:
        print(
            "Using joint position limits from the MuJoCo XML. Provide --limits-json when your MuJoCo model or controller uses different bounds."
        )
    plot_task_and_redundancy_performance(
        data, redundancy_data, limits, output_directory, args.analysis_start
    )
    plot_constraint_fulfillment(
        data, redundancy_data, limits, output_directory, args.analysis_start
    )
    plot_singularity_and_control_effort(
        data, redundancy_data, limits, output_directory, args.analysis_start
    )
    if args.debug_plots:
        plot_task_tracking(data, output_directory, args.analysis_start)
        plot_redundancy_comparison(
            data, redundancy_data, limits, output_directory, args.analysis_start
        )
        plot_joint_constraints(data, limits, output_directory, args.analysis_start)
        plot_constraint_utilization(data, limits, output_directory, args.analysis_start)
        plot_jacobian_diagnostics(data, output_directory, args.analysis_start)
        plot_solver_and_effort(data, limits, output_directory, args.analysis_start)
    save_summaries(data, redundancy_data, limits, output_directory, args.analysis_start)
    print(f"\nSaved figures and summaries to: {output_directory.resolve()}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
