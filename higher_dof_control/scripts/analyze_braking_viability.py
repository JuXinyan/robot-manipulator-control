"""Offline maximum-braking viability check for an HOCBF experiment log.

This is a conservative approximation: ``braking_viable=False`` means that the
simulated maximum-braking rollout reached the safety-distance boundary before
stopping.  Solver failures and timeouts are reported as unknown instead of
being treated as non-viable.  This does not claim membership in, or departure
from, the true viability kernel.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time as time_module
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import linprog


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CSV = PROJECT_ROOT / "logs" / "hocbf" / "inverse_dynamics_qp_hocbf.csv"
JOINT_COUNT = 7
LINK_COUNT = 7
STOP_VELOCITY = 1e-3
MAX_ROLLOUT_SECONDS = 8.0
SPARSE_SCAN_STEP = 0.5
VALIDATION_SCAN_STEP = 0.05
INITIAL_H_TOLERANCE = 1e-7
TERMINAL_HOLD_SECONDS = 0.25
JOINT_LIMIT_TOLERANCE = 1e-8


@dataclass(frozen=True)
class CollisionSphereTemplate:
    offsets: tuple[float, ...]
    radii: tuple[float, ...]


def _load_plot_qp():
    path = SCRIPT_DIR / "plot_qp.py"
    spec = importlib.util.spec_from_file_location("plot_qp", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


plot_qp = _load_plot_qp()


def _finite_min(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.min(finite)) if finite.size else np.nan


def _link_endpoints(model: mujoco.MjModel, data: mujoco.MjData) -> list[tuple[np.ndarray, np.ndarray]]:
    endpoints = []
    for link in range(LINK_COUNT):
        first_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"fr3_link{link + 1}")
        if first_id < 0:
            raise ValueError(f"Missing fr3_link{link + 1} in model")
        first = data.xpos[first_id].copy()
        if link + 1 < LINK_COUNT:
            second_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"fr3_link{link + 2}"
            )
            second = data.xpos[second_id].copy()
        else:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
            second = data.site_xpos[site_id].copy()
        endpoints.append((first, second))
    return endpoints


def _capsule_spheres(
    endpoints: tuple[np.ndarray, np.ndarray], capsule_radius: float, spacing: float
) -> list[tuple[np.ndarray, float]]:
    if spacing <= 0.0 or not np.isfinite(spacing):
        raise ValueError("Collision sphere spacing must be positive and finite.")
    first, second = endpoints
    length = float(np.linalg.norm(second - first))
    intervals = max(1, int(np.ceil(length / spacing))) if length > 1e-12 else 0
    if intervals == 0:
        return [(first.copy(), capsule_radius)]
    spacing = length / intervals
    radius = float(np.sqrt(capsule_radius**2 + 0.25 * spacing**2))
    return [
        (first + (index / intervals) * (second - first), radius)
        for index in range(intervals + 1)
    ]


def _source_runtime_sphere_spacing() -> float:
    """Read the public C++ runtime constant for legacy metadata."""
    header = PROJECT_ROOT / "include" / "fr3" / "fr3_mujoco.hpp"
    text = header.read_text(encoding="utf-8")
    match = re.search(
        r"kCollisionSphereMaximumSpacing\s*=\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)",
        text,
    )
    if match is None:
        raise ValueError(
            "Metadata is missing collision sphere spacing and the C++ runtime constant "
            f"could not be read from {header}."
        )
    spacing = float(match.group(1))
    if spacing <= 0.0 or not np.isfinite(spacing):
        raise ValueError("The C++ collision sphere spacing must be positive and finite.")
    return spacing


def _metadata_nested_float_array(metadata: dict[str, str], key: str) -> list[list[float]] | None:
    value = metadata.get(key)
    if value is None:
        return None
    raw = json.loads(value)
    if not isinstance(raw, list) or any(not isinstance(row, list) for row in raw):
        raise ValueError(f"Metadata field {key} must be a JSON array of arrays.")
    return [[float(entry) for entry in row] for row in raw]


def _collision_sphere_templates(
    model: mujoco.MjModel,
    metadata: dict[str, str],
    capsule_radii: np.ndarray,
) -> list[CollisionSphereTemplate]:
    """Load the runtime sphere set, with an explicit legacy-metadata bridge."""
    offsets = _metadata_nested_float_array(metadata, "collision_sphere_offsets")
    radii = _metadata_nested_float_array(metadata, "collision_sphere_radii_m")
    if (offsets is None) != (radii is None):
        raise ValueError(
            "Metadata must provide both collision_sphere_offsets and collision_sphere_radii_m."
        )
    if offsets is not None and radii is not None:
        if len(offsets) != LINK_COUNT or len(radii) != LINK_COUNT:
            raise ValueError("Metadata collision sphere arrays must contain seven links.")
        templates = []
        for link_offsets, link_radii in zip(offsets, radii):
            if len(link_offsets) != len(link_radii) or not link_offsets:
                raise ValueError("Each link must provide matching non-empty sphere arrays.")
            if any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in link_offsets):
                raise ValueError("Collision sphere offsets must lie in [0, 1].")
            if any(not np.isfinite(value) or value < 0.0 for value in link_radii):
                raise ValueError("Collision sphere radii must be non-negative and finite.")
            templates.append(CollisionSphereTemplate(tuple(link_offsets), tuple(link_radii)))
        return templates

    spacing_value = metadata.get("collision_sphere_maximum_spacing_m")
    if spacing_value is None:
        spacing_value = metadata.get("collision_sphere_spacing_m")
    if spacing_value is None:
        spacing = _source_runtime_sphere_spacing()
        warnings.warn(
            "HOCBF metadata lacks collision sphere spacing/offset/radius fields; using "
            "Fr3Mujoco::kCollisionSphereMaximumSpacing from the C++ header and the same "
            "zero-configuration construction rule. Regenerate metadata with explicit "
            "sphere fields for a self-contained oracle.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        spacing = float(spacing_value)
    if spacing <= 0.0 or not np.isfinite(spacing):
        raise ValueError("Collision sphere spacing must be positive and finite.")

    # Fr3Mujoco constructs sphere offsets/radii once from zero-configuration
    # endpoint lengths.  This mirrors that one runtime construction site; the
    # centers themselves are evaluated from the current q during each rollout.
    zero = mujoco.MjData(model)
    mujoco.mj_forward(model, zero)
    templates = []
    for link, capsule_radius in enumerate(capsule_radii):
        endpoints = _link_endpoints(model, zero)[link]
        length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
        intervals = 0 if length <= 1e-12 else max(1, int(np.ceil(length / spacing)))
        if intervals == 0:
            offsets_for_link = (0.0,)
            radii_for_link = (float(capsule_radius),)
        else:
            actual_spacing = length / intervals
            sphere_radius = float(np.sqrt(capsule_radius**2 + 0.25 * actual_spacing**2))
            offsets_for_link = tuple(index / intervals for index in range(intervals + 1))
            radii_for_link = tuple(sphere_radius for _ in offsets_for_link)
        templates.append(CollisionSphereTemplate(offsets_for_link, radii_for_link))
    return templates


def _obstacle_barrier(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
    center: np.ndarray,
    radius: float,
    safety_distance: float,
) -> float:
    geom_type = int(model.geom_type[geom_id])
    position = data.geom_xpos[geom_id]
    orientation = data.geom_xmat[geom_id].reshape(3, 3)
    size = model.geom_size[geom_id]
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        centerline_distance = float(np.linalg.norm(center - position))
        margin = radius + float(size[0]) + safety_distance
        if margin <= 0.0 or not np.isfinite(margin):
            raise ValueError("Squared-distance HOCBF margin must be positive and finite.")
        return (centerline_distance**2 - margin**2) / (2.0 * margin)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        axis = orientation[:, 2]
        half_axis = size[1] * axis
        a, b = position - half_axis, position + half_axis
        direction = b - a
        denominator = float(direction @ direction)
        parameter = 0.0 if denominator <= 1e-14 else float(np.clip((center - a) @ direction / denominator, 0.0, 1.0))
        witness = a + parameter * direction
        centerline_distance = float(np.linalg.norm(center - witness))
        margin = radius + float(size[0]) + safety_distance
        if margin <= 0.0 or not np.isfinite(margin):
            raise ValueError("Squared-distance HOCBF margin must be positive and finite.")
        return (centerline_distance**2 - margin**2) / (2.0 * margin)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        local = orientation.T @ (center - position)
        delta = np.abs(local) - size[:3]
        outside = np.maximum(delta, 0.0)
        distance = float(np.linalg.norm(outside))
        if np.any(delta > 0.0):
            margin = radius + safety_distance
            if margin <= 0.0 or not np.isfinite(margin):
                raise ValueError("Squared-distance HOCBF margin must be positive and finite.")
            return (distance**2 - margin**2) / (2.0 * margin)
        # Match C++'s signed-clearance branch for box interiors.  Do not
        # square this value: the opposite side must remain unsafe.
        return float(np.max(delta) - radius - safety_distance)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
        normal = orientation[:, 2]
        return float(normal @ (center - position) - radius - safety_distance)
    raise ValueError(f"Unsupported obstacle geom type {geom_type}")


def _obstacle_geom_ids(model: mujoco.MjModel) -> list[int]:
    geom_ids = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name is not None and name.startswith("static_obstacle"):
            geom_ids.append(geom_id)
    if not geom_ids:
        raise ValueError("Model contains no static_obstacle* geometry")
    return geom_ids


def _minimum_h(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sphere_templates: list[CollisionSphereTemplate],
    safety_distance: float,
) -> float:
    return _minimum_h_with_pair(
        model, data, sphere_templates, safety_distance
    )[0]


def _minimum_h_with_pair(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sphere_templates: list[CollisionSphereTemplate],
    safety_distance: float,
) -> tuple[float, tuple[int, int] | None]:
    minimum = np.inf
    minimum_pair = None
    obstacle_geom_ids = _obstacle_geom_ids(model)
    for link_index, (endpoints, template) in enumerate(
        zip(_link_endpoints(model, data), sphere_templates)
    ):
        first, second = endpoints
        for sphere_index, (offset, radius) in enumerate(
            zip(template.offsets, template.radii)
        ):
            center = first + offset * (second - first)
            for geom_id in obstacle_geom_ids:
                value = _obstacle_barrier(
                    model,
                    data,
                    geom_id,
                    center,
                    radius,
                    safety_distance,
                )
                if value < minimum:
                    minimum = value
                    minimum_pair = (link_index, sphere_index)
    return float(minimum), minimum_pair


def _model_state_addresses(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{i}") for i in range(1, 8)]
    )
    if np.any(joint_ids < 0):
        raise ValueError("Model is missing an FR3 joint")
    return model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]


def _joint_acceleration_bounds(
    q: np.ndarray,
    qvel: np.ndarray,
    position_lower: np.ndarray,
    position_upper: np.ndarray,
    velocity_lower: np.ndarray,
    velocity_upper: np.ndarray,
    acceleration_lower: np.ndarray,
    acceleration_upper: np.ndarray,
    control_timestep: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt2 = control_timestep * control_timestep
    position_lower_bound = 2.0 * (
        position_lower - q - control_timestep * qvel
    ) / dt2
    position_upper_bound = 2.0 * (
        position_upper - q - control_timestep * qvel
    ) / dt2
    distance_lower = np.maximum(q - position_lower, 0.0)
    distance_upper = np.maximum(position_upper - q, 0.0)
    lower_braking = np.maximum(acceleration_upper, 0.0)
    upper_braking = np.maximum(-acceleration_lower, 0.0)
    safe_velocity_lower = np.maximum(
        velocity_lower, -np.sqrt(2.0 * lower_braking * distance_lower)
    )
    safe_velocity_upper = np.minimum(
        velocity_upper, np.sqrt(2.0 * upper_braking * distance_upper)
    )
    lower_root = np.sqrt(
        np.maximum(
            lower_braking
            * (8.0 * distance_lower + 4.0 * control_timestep * qvel
               + lower_braking * dt2),
            0.0,
        )
    )
    upper_root = np.sqrt(
        np.maximum(
            upper_braking
            * (8.0 * distance_upper - 4.0 * control_timestep * qvel
               + upper_braking * dt2),
            0.0,
        )
    )
    braking_lower = (
        -2.0 * qvel + control_timestep * lower_braking - lower_root
    ) / (2.0 * control_timestep)
    braking_upper = (
        -2.0 * qvel - control_timestep * upper_braking + upper_root
    ) / (2.0 * control_timestep)
    hardware_lower = (velocity_lower - qvel) / control_timestep
    hardware_upper = (velocity_upper - qvel) / control_timestep
    lower = np.maximum.reduce(
        (acceleration_lower, position_lower_bound,
         np.maximum(hardware_lower, braking_lower))
    )
    upper = np.minimum.reduce(
        (acceleration_upper, position_upper_bound,
         np.minimum(hardware_upper, braking_upper))
    )
    return lower, upper


def _braking_acceleration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: np.ndarray,
    qvel: np.ndarray,
    position_lower: np.ndarray,
    position_upper: np.ndarray,
    velocity_lower: np.ndarray,
    velocity_upper: np.ndarray,
    acceleration_lower: np.ndarray,
    acceleration_upper: np.ndarray,
    torque_lower: np.ndarray,
    torque_upper: np.ndarray,
    control_timestep: float,
) -> np.ndarray | None:
    if control_timestep <= 0.0 or not np.isfinite(control_timestep):
        raise ValueError("control_timestep must be positive and finite.")
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    mass = mass[:JOINT_COUNT, :JOINT_COUNT]
    bias = data.qfrc_bias[:JOINT_COUNT].copy()
    passive = data.qfrc_passive[:JOINT_COUNT].copy()
    applied = data.qfrc_applied[:JOINT_COUNT].copy()
    if np.max(np.abs(qvel)) <= STOP_VELOCITY:
        return np.zeros(JOINT_COUNT)
    # Minimize the instantaneous derivative of 1/2 ||qdot||^2.  This is the
    # maximum-braking linear objective subject to the exact acceleration and
    # torque boxes; torque is mapped through the current MuJoCo M(q), bias.
    constraints = np.vstack((mass, -mass))
    # MuJoCo's joint equation is M*qacc = actuator + passive + applied
    # (+ constraint) - bias.  Constraint forces (contacts and Coulomb
    # friction-loss constraints) are not known actuator commands and are not
    # subtracted here; passive/applied forces are explicitly compensable.
    bounds = np.concatenate(
        (
            torque_upper - bias + passive + applied,
            -torque_lower + bias - passive - applied,
        )
    )
    braking_lower, braking_upper = _joint_acceleration_bounds(
        q, qvel, position_lower, position_upper, velocity_lower,
        velocity_upper, acceleration_lower, acceleration_upper, control_timestep
    )
    for index, velocity in enumerate(qvel):
        if abs(velocity) <= STOP_VELOCITY:
            # Do not keep applying a full reverse command to a joint that is
            # already inside the stop band.
            braking_lower[index] = 0.0
            braking_upper[index] = 0.0
        elif velocity > 0.0:
            # 0 <= qdot + dt*qdd <= qdot: brake without crossing zero.
            braking_lower[index] = max(braking_lower[index], -velocity / control_timestep)
            braking_upper[index] = min(braking_upper[index], 0.0)
        else:
            # qdot <= qdot + dt*qdd <= 0: same rule for negative velocity.
            braking_lower[index] = max(braking_lower[index], 0.0)
            braking_upper[index] = min(braking_upper[index], -velocity / control_timestep)
    if np.any(braking_lower > braking_upper + 1e-12):
        return None
    result = linprog(
        qvel,
        A_ub=constraints,
        b_ub=bounds,
        bounds=list(zip(braking_lower, braking_upper)),
        method="highs",
    )
    if not result.success or result.x is None or not np.all(np.isfinite(result.x)):
        return None
    return np.asarray(result.x, dtype=float)


def _physics_steps_per_control(model: mujoco.MjModel, control_period: float) -> int:
    physics_period = float(model.opt.timestep)
    if physics_period <= 0.0 or control_period <= 0.0:
        raise ValueError("MuJoCo and control timesteps must be positive.")
    ratio = control_period / physics_period
    steps = int(round(ratio))
    if steps < 1 or not np.isclose(ratio, steps, rtol=0.0, atol=1e-10):
        raise ValueError(
            "control_period_s must be an integer multiple of model.opt.timestep "
            f"for this runner (control={control_period:g}, physics={physics_period:g})."
        )
    return steps


def braking_rollout(
    model: mujoco.MjModel,
    q: np.ndarray,
    dq: np.ndarray,
    sphere_templates: list[CollisionSphereTemplate],
    safety_distance: float,
    control_period: float,
    position_lower: np.ndarray,
    position_upper: np.ndarray,
    velocity_lower: np.ndarray,
    velocity_upper: np.ndarray,
    acceleration_lower: np.ndarray,
    acceleration_upper: np.ndarray,
    torque_lower: np.ndarray,
    torque_upper: np.ndarray,
    physics_steps_per_control: int = 1,
) -> dict[str, object]:
    data = mujoco.MjData(model)
    qpos_addresses, dof_addresses = _model_state_addresses(model)
    data.qpos[qpos_addresses] = q
    data.qvel[dof_addresses] = dq
    mujoco.mj_forward(model, data)
    initial_h, initial_pair = _minimum_h_with_pair(
        model, data, sphere_templates, safety_distance
    )
    h_values = [initial_h]
    times = [0.0]
    position_margin_values = [float(np.min(data.qpos[qpos_addresses] - position_lower))]
    position_margin_values.append(float(np.min(position_upper - data.qpos[qpos_addresses])))
    velocity_margin_values = [float(np.min(data.qvel[dof_addresses] - velocity_lower))]
    velocity_margin_values.append(float(np.min(velocity_upper - data.qvel[dof_addresses])))
    joint_limit_violation_count = int(
        np.count_nonzero(
            (data.qpos[qpos_addresses] < position_lower - JOINT_LIMIT_TOLERANCE)
            | (data.qpos[qpos_addresses] > position_upper + JOINT_LIMIT_TOLERANCE)
            | (data.qvel[dof_addresses] < velocity_lower - JOINT_LIMIT_TOLERANCE)
            | (data.qvel[dof_addresses] > velocity_upper + JOINT_LIMIT_TOLERANCE)
        )
    )
    if initial_h < 0.0:
        return {
            "braking_viable": False,
            "termination_reason": "boundary_violation",
            "duration": 0.0,
            "minimum_h": initial_h,
            "times": times,
            "h": h_values,
            "stopped": False,
            "velocity_sign_reversal": [False] * JOINT_COUNT,
            "torque_limit_sane": True,
            "torque_limit_violation_count": 0,
            "braking_direction_consistency_fraction": np.nan,
            "final_speed": float(np.max(np.abs(dq))),
            "initial_h_python": initial_h,
            "minimum_h_link": initial_pair[0] if initial_pair else np.nan,
            "minimum_h_sphere": initial_pair[1] if initial_pair else np.nan,
            "boundary_crossing_link": initial_pair[0] if initial_pair else np.nan,
            "boundary_crossing_sphere": initial_pair[1] if initial_pair else np.nan,
            "minimum_joint_position_margin": min(position_margin_values),
            "minimum_joint_velocity_margin": min(velocity_margin_values),
            "joint_limit_violation_count": joint_limit_violation_count,
            "terminal_hold_valid": False,
        }
    steps = int(np.ceil(MAX_ROLLOUT_SECONDS / control_period))
    stopped = False
    solver_failed = False
    torque_limit_sane = True
    torque_limit_violation_count = 0
    braking_direction_checks = []
    velocity_sign_reversal = np.zeros(JOINT_COUNT, dtype=bool)
    minimum_h_link, minimum_h_sphere = initial_pair or (None, None)
    boundary_crossing_link = None
    boundary_crossing_sphere = None
    elapsed = 0.0
    for step in range(steps):
        qvel = data.qvel[dof_addresses].copy()
        q = data.qpos[qpos_addresses].copy()
        if np.max(np.abs(qvel)) <= STOP_VELOCITY:
            stopped = True
            break
        qdd = _braking_acceleration(
            model,
            data,
            q,
            qvel,
            position_lower,
            position_upper,
            velocity_lower,
            velocity_upper,
            acceleration_lower,
            acceleration_upper,
            torque_lower,
            torque_upper,
            control_period,
        )
        if qdd is None:
            solver_failed = True
            break
        torque = np.zeros(model.nu)
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, mass, data.qM)
        torque[:JOINT_COUNT] = (
            mass[:JOINT_COUNT, :JOINT_COUNT] @ qdd
            + data.qfrc_bias[:JOINT_COUNT]
            - data.qfrc_passive[:JOINT_COUNT]
            - data.qfrc_applied[:JOINT_COUNT]
        )
        torque_valid = bool(
            np.all(torque[:JOINT_COUNT] >= torque_lower - 1e-8)
            and np.all(torque[:JOINT_COUNT] <= torque_upper + 1e-8)
        )
        torque_limit_sane = torque_limit_sane and torque_valid
        if not torque_valid:
            torque_limit_violation_count += 1
        for _ in range(physics_steps_per_control):
            data.ctrl[:] = torque
            mujoco.mj_step(model, data)
            # Preserve the acceleration produced by this integration step
            # before refreshing derived quantities for the next state.
            actual_qdd = data.qacc[dof_addresses].copy()
            next_velocity = data.qvel[dof_addresses].copy()
            # mj_step integrates q/qvel, but the next control decision must
            # use derived quantities recomputed for that new state.  This
            # corresponds to the runner's next mj_step1() call; calling
            # mj_forward here makes the state explicit before reading h or
            # constructing the next braking LP.
            mujoco.mj_forward(model, data)
            elapsed += float(model.opt.timestep)
            current_h, current_pair = _minimum_h_with_pair(
                model, data, sphere_templates, safety_distance
            )
            h_values.append(current_h)
            times.append(elapsed)
            minimum_h_link, minimum_h_sphere = current_pair or (minimum_h_link, minimum_h_sphere)
            current_q = data.qpos[qpos_addresses]
            current_dq = data.qvel[dof_addresses]
            position_margin_values.extend(
                [float(np.min(current_q - position_lower)),
                 float(np.min(position_upper - current_q))]
            )
            velocity_margin_values.extend(
                [float(np.min(current_dq - velocity_lower)),
                 float(np.min(velocity_upper - current_dq))]
            )
            joint_limit_violation_count += int(
                np.count_nonzero(
                    (current_q < position_lower - JOINT_LIMIT_TOLERANCE)
                    | (current_q > position_upper + JOINT_LIMIT_TOLERANCE)
                    | (current_dq < velocity_lower - JOINT_LIMIT_TOLERANCE)
                    | (current_dq > velocity_upper + JOINT_LIMIT_TOLERANCE)
                )
            )
            if current_h < 0.0 and boundary_crossing_link is None:
                boundary_crossing_link, boundary_crossing_sphere = current_pair or (None, None)
            velocity_sign_reversal |= (qvel * next_velocity) < -1e-12
            kinetic_rate = float(np.dot(actual_qdd, qvel))
            scale = max(1.0, float(np.linalg.norm(actual_qdd) * np.linalg.norm(qvel)))
            braking_direction_checks.append(kinetic_rate <= 1e-6 * scale)
            if h_values[-1] < 0.0:
                break
            if np.max(np.abs(data.qvel[dof_addresses])) <= STOP_VELOCITY:
                stopped = True
                break
        if h_values[-1] < 0.0 or stopped:
            break
    boundary_before_stop = h_values[-1] < 0.0 and not stopped
    if boundary_before_stop:
        termination_reason = "boundary_violation"
    elif solver_failed:
        termination_reason = "solver_failed"
    elif stopped:
        termination_reason = "safe_stop"
    else:
        termination_reason = "timeout"
    terminal_hold_valid = False
    terminal_hold_failed = False
    if termination_reason == "safe_stop":
        hold_steps = int(np.ceil(TERMINAL_HOLD_SECONDS / float(model.opt.timestep)))
        hold_torque = data.qfrc_bias[:JOINT_COUNT].copy()
        hold_torque -= data.qfrc_passive[:JOINT_COUNT]
        hold_torque -= data.qfrc_applied[:JOINT_COUNT]
        hold_torque_valid = bool(
            np.all(hold_torque >= torque_lower - 1e-8)
            and np.all(hold_torque <= torque_upper + 1e-8)
        )
        hold_speed_limit = max(STOP_VELOCITY * 4.0, STOP_VELOCITY)
        if hold_torque_valid:
            terminal_hold_valid = True
            for _ in range(hold_steps):
                data.ctrl[:] = 0.0
                data.ctrl[:JOINT_COUNT] = hold_torque
                mujoco.mj_step(model, data)
                actual_q = data.qpos[qpos_addresses].copy()
                actual_dq = data.qvel[dof_addresses].copy()
                mujoco.mj_forward(model, data)
                hold_h, hold_pair = _minimum_h_with_pair(
                    model, data, sphere_templates, safety_distance
                )
                h_values.append(hold_h)
                times.append(times[-1] + float(model.opt.timestep))
                if hold_pair is not None and hold_h < min(h_values[:-1]):
                    minimum_h_link, minimum_h_sphere = hold_pair
                position_margin_values.extend(
                    [float(np.min(actual_q - position_lower)),
                     float(np.min(position_upper - actual_q))]
                )
                velocity_margin_values.extend(
                    [float(np.min(actual_dq - velocity_lower)),
                     float(np.min(velocity_upper - actual_dq))]
                )
                joint_limit_violation_count += int(
                    np.count_nonzero(
                        (actual_q < position_lower - JOINT_LIMIT_TOLERANCE)
                        | (actual_q > position_upper + JOINT_LIMIT_TOLERANCE)
                        | (actual_dq < velocity_lower - JOINT_LIMIT_TOLERANCE)
                        | (actual_dq > velocity_upper + JOINT_LIMIT_TOLERANCE)
                    )
                )
                if (
                    hold_h < 0.0
                    or np.any(actual_q < position_lower - JOINT_LIMIT_TOLERANCE)
                    or np.any(actual_q > position_upper + JOINT_LIMIT_TOLERANCE)
                    or np.any(actual_dq < velocity_lower - JOINT_LIMIT_TOLERANCE)
                    or np.any(actual_dq > velocity_upper + JOINT_LIMIT_TOLERANCE)
                    or np.max(np.abs(actual_dq)) > hold_speed_limit
                ):
                    terminal_hold_valid = False
                    break
        if not terminal_hold_valid:
            terminal_hold_failed = True
            termination_reason = "terminal_hold_failed"
    return {
        "braking_viable": (
            True if termination_reason == "safe_stop"
            else False if termination_reason == "boundary_violation"
            else None
        ),
        "termination_reason": termination_reason,
        "duration": float(times[-1]),
        "minimum_h": float(np.min(h_values)),
        "times": times,
        "h": h_values,
        "boundary_before_stop": bool(boundary_before_stop),
        "stopped": bool(stopped),
        "solver_failed": bool(solver_failed),
        "final_speed": float(np.max(np.abs(data.qvel[dof_addresses]))),
        "rollout_timeout": bool(not stopped and not boundary_before_stop and not solver_failed),
        "velocity_sign_reversal": velocity_sign_reversal.tolist(),
        "torque_limit_sane": bool(torque_limit_sane),
        "torque_limit_violation_count": int(torque_limit_violation_count),
        "braking_direction_consistency_fraction": (
            float(np.mean(braking_direction_checks)) if braking_direction_checks else np.nan
        ),
        "model_timestep_s": float(model.opt.timestep),
        "physics_steps_per_control": int(physics_steps_per_control),
        "initial_h_python": initial_h,
        "minimum_h_link": minimum_h_link if minimum_h_link is not None else np.nan,
        "minimum_h_sphere": minimum_h_sphere if minimum_h_sphere is not None else np.nan,
        "boundary_crossing_link": boundary_crossing_link if boundary_crossing_link is not None else np.nan,
        "boundary_crossing_sphere": boundary_crossing_sphere if boundary_crossing_sphere is not None else np.nan,
        "minimum_joint_position_margin": float(np.min(position_margin_values)),
        "minimum_joint_velocity_margin": float(np.min(velocity_margin_values)),
        "joint_limit_violation_count": int(joint_limit_violation_count),
        "terminal_hold_valid": bool(terminal_hold_valid),
        "terminal_hold_failed": bool(terminal_hold_failed),
    }


def _nearest_time_index(time: np.ndarray, target: float) -> int:
    """Return the logged sample nearest to target (no state interpolation)."""
    insertion = int(np.searchsorted(time, target))
    if insertion <= 0:
        return 0
    if insertion >= len(time):
        return len(time) - 1
    before = insertion - 1
    return before if target - time[before] <= time[insertion] - target else insertion


def _indices_at_step(
    time: np.ndarray, start: float, end: float, step: float
) -> set[int]:
    if end < start or not len(time):
        return set()
    targets = np.arange(start, end + 0.5 * step, step)
    return {_nearest_time_index(time, float(target)) for target in targets}


def _first_negative_time(data: pd.DataFrame, column: str) -> float:
    values = data[column].to_numpy(float)
    indices = np.flatnonzero(np.isfinite(values) & (values < 0.0))
    return float(data.iloc[int(indices[0])]["time"]) if indices.size else np.nan


def sparse_scan_indices(
    data: pd.DataFrame, sparse_step: float = SPARSE_SCAN_STEP
) -> list[int]:
    """Select only a coarse, full-trajectory scan."""
    if data.empty:
        return []
    time = data["time"].to_numpy(float)
    return sorted(_indices_at_step(time, float(time[0]), float(time[-1]), sparse_step))


def _first_true_to_false_bracket(
    indices: list[int], evaluations: dict[int, dict[str, object]]
) -> tuple[int, int] | None:
    for previous, current in zip(indices, indices[1:]):
        previous_reason = evaluations[previous].get("termination_reason")
        current_reason = evaluations[current].get("termination_reason")
        if previous_reason == "safe_stop" and current_reason == "boundary_violation":
            return previous, current
    return None


def _transition_brackets(
    indices: list[int], evaluations: dict[int, dict[str, object]]
) -> list[tuple[int, int, str]]:
    brackets = []
    for previous, current in zip(indices, indices[1:]):
        previous_reason = evaluations[previous].get("termination_reason")
        current_reason = evaluations[current].get("termination_reason")
        if previous_reason == "safe_stop" and current_reason == "boundary_violation":
            brackets.append((previous, current, "loss"))
        elif previous_reason == "boundary_violation" and current_reason == "safe_stop":
            brackets.append((previous, current, "recovery"))
    return brackets


def select_state_indices(data: pd.DataFrame, limit: int = 24) -> list[int]:
    h = data["minimum_hocbf_h_m"].to_numpy(float)
    psi1 = data["minimum_hocbf_psi1_m_s"].to_numpy(float)
    selected: set[int] = set()
    # Include the initial state so the timeline can show a true->false
    # transition when one exists before the first barrier event.
    if len(data):
        selected.add(0)
    negative_psi = np.flatnonzero(np.isfinite(psi1) & (psi1 < 0.0))
    if negative_psi.size:
        first = int(negative_psi[0])
        selected.update(range(max(0, first - 3), min(len(data), first + 4)))
    candidates = np.flatnonzero(np.isfinite(h) & np.isfinite(psi1) & (h > 0.0) & (psi1 < 0.0))
    selected.update(candidates[:: max(1, len(candidates) // 6)][:6])
    negative_h = np.flatnonzero(np.isfinite(h) & (h < 0.0))
    if negative_h.size:
        first = int(negative_h[0])
        selected.update(range(max(0, first - 3), min(len(data), first + 4)))
    return sorted(selected)[:limit]


def analyze(
    csv_path: Path,
    output_dir: Path,
    max_states: int = 0,
    sparse_step: float = VALIDATION_SCAN_STEP,
) -> pd.DataFrame:
    analysis_start = time_module.perf_counter()
    if sparse_step <= 0.0:
        raise ValueError("sparse_step must be positive.")
    data = plot_qp.load_experiment(csv_path)
    metadata = data.attrs["metadata"]
    model_path = Path(metadata["model_path"])
    model = mujoco.MjModel.from_xml_path(str(model_path))
    radii = plot_qp.metadata_array(metadata, "link_capsule_radii_m")
    sphere_templates = _collision_sphere_templates(model, metadata, radii)
    safety = float(metadata["hocbf_safety_distance_m"])
    period = float(metadata["control_period_s"])
    physics_steps = _physics_steps_per_control(model, period)
    if not np.isclose(float(model.opt.timestep), period, rtol=0.0, atol=1e-10):
        print(
            "Using %d MuJoCo physics steps per control step (model timestep %.9g s, "
            "control period %.9g s)." % (physics_steps, model.opt.timestep, period)
        )
    else:
        print("MuJoCo model timestep matches control_period_s: %.9g s." % period)
    acceleration_upper = plot_qp.metadata_array(metadata, "joint_acceleration_upper_rad_s2")
    acceleration_lower = plot_qp.metadata_array(metadata, "joint_acceleration_lower_rad_s2")
    position_upper = plot_qp.metadata_array(metadata, "joint_position_upper_rad")
    position_lower = plot_qp.metadata_array(metadata, "joint_position_lower_rad")
    velocity_upper = plot_qp.metadata_array(metadata, "joint_velocity_upper_rad_s")
    velocity_lower = plot_qp.metadata_array(metadata, "joint_velocity_lower_rad_s")
    torque_upper = plot_qp.metadata_array(metadata, "joint_torque_upper_nm")
    torque_lower = plot_qp.metadata_array(metadata, "joint_torque_lower_nm")
    q_columns = plot_qp.RAW_JOINT_POSITION_COLUMNS
    dq_columns = plot_qp.RAW_JOINT_VELOCITY_COLUMNS
    time = data["time"].to_numpy(float)
    evaluations: dict[int, dict[str, object]] = {}

    def evaluate(index: int) -> dict[str, object]:
        if index not in evaluations:
            evaluations[index] = braking_rollout(
                model,
                data.loc[index, q_columns].to_numpy(float),
                data.loc[index, dq_columns].to_numpy(float),
                sphere_templates, safety, period, position_lower, position_upper,
                velocity_lower, velocity_upper, acceleration_lower,
                acceleration_upper, torque_lower, torque_upper, physics_steps,
            )
        return evaluations[index]

    # Keep one independently evaluated near-start state for the low-speed
    # sanity report.  This is the first logged sample after t=0 (typically
    # one control period), even when the coarse scan spacing is much larger.
    if len(time) > 1:
        evaluate(_nearest_time_index(time, float(time[0] + period)))

    sparse_indices = sparse_scan_indices(data, sparse_step)
    if max_states > 0 and len(sparse_indices) > max_states:
        # Explicitly requested caps remain available for quick local probes;
        # the default (zero) performs the complete sparse scan.
        sparse_indices = sparse_indices[:max_states]
    for index in sparse_indices:
        evaluate(index)

    # Do not sweep a danger window.  Once the coarse scan brackets the first
    # true->false transition, binary search evaluates only logged midpoint
    # states until adjacent logged samples remain.
    sampled_indices = sorted(evaluations)
    brackets = _transition_brackets(sampled_indices, evaluations)
    refined = False
    for lower, upper, direction in brackets:
        # Binary search uses actual logged states. Every midpoint is reset
        # independently by evaluate(), so no braking rollout is reused.
        while upper - lower > 1:
            midpoint = (lower + upper) // 2
            midpoint_reason = evaluate(midpoint).get("termination_reason")
            if direction == "loss" and midpoint_reason == "safe_stop":
                lower = midpoint
            elif direction == "loss" and midpoint_reason == "boundary_violation":
                upper = midpoint
            elif direction == "recovery" and midpoint_reason == "boundary_violation":
                lower = midpoint
            elif direction == "recovery" and midpoint_reason == "safe_stop":
                upper = midpoint
            else:
                # Unknown outcomes never become a transition endpoint.
                break
            refined = True
        sampled_indices = sorted(evaluations)

    rows = []
    for index in sampled_indices:
        rollout = evaluations[index]
        psi_columns = [f"hocbf_psi1_link{link + 1}_m_s" for link in range(LINK_COUNT)]
        psi_values = data.loc[index, psi_columns].to_numpy(float)
        finite_psi = np.isfinite(psi_values)
        critical_psi_link = int(np.nanargmin(psi_values)) if finite_psi.any() else np.nan
        critical_psi_sphere = np.nan
        if "critical_hocbf_psi1_link_index" in data:
            critical_psi_link = data.loc[index, "critical_hocbf_psi1_link_index"]
            critical_psi_sphere = data.loc[index, "critical_hocbf_psi1_sphere_index"]
        row = {
            "sample_index": index,
            "time": float(data.loc[index, "time"]),
            "h": float(data.loc[index, "minimum_hocbf_h_m"]),
            "psi1": float(data.loc[index, "minimum_hocbf_psi1_m_s"]),
            "initial_time_s": float(data.loc[index, "time"]),
            "initial_h_m": float(data.loc[index, "minimum_hocbf_h_m"]),
            "initial_psi1_m_s": float(data.loc[index, "minimum_hocbf_psi1_m_s"]),
            "braking_viable": rollout["braking_viable"],
            "termination_reason": rollout.get("termination_reason", "unknown"),
            "braking_duration": rollout["duration"],
            "braking_duration_s": rollout["duration"],
            "minimum_h_during_braking": rollout["minimum_h"],
            "minimum_h_during_braking_m": rollout["minimum_h"],
            "minimum_h_link": rollout.get("minimum_h_link", np.nan),
            "minimum_h_sphere": rollout.get("minimum_h_sphere", np.nan),
            "critical_psi1_link": critical_psi_link,
            "critical_psi1_sphere": critical_psi_sphere,
            "boundary_crossing_link": rollout.get("boundary_crossing_link", np.nan),
            "boundary_crossing_sphere": rollout.get("boundary_crossing_sphere", np.nan),
            "minimum_joint_position_margin": rollout.get(
                "minimum_joint_position_margin", np.nan
            ),
            "minimum_joint_velocity_margin": rollout.get(
                "minimum_joint_velocity_margin", np.nan
            ),
            "joint_limit_violation_count": rollout.get(
                "joint_limit_violation_count", 0
            ),
            "terminal_hold_valid": rollout.get("terminal_hold_valid", False),
            "initial_h_cpp_m": float(data.loc[index, "minimum_hocbf_h_m"]),
            "initial_h_python_m": float(rollout["initial_h_python"]),
            "initial_h_error_m": float(
                rollout["initial_h_python"] - data.loc[index, "minimum_hocbf_h_m"]
            ),
            "stopped_successfully": rollout.get("stopped", False),
            "safety_boundary_before_stop": rollout.get("boundary_before_stop", False),
            "braking_solver_failed": rollout.get("solver_failed", False),
            "final_speed_inf_norm_rad_s": rollout.get("final_speed", np.nan),
            "rollout_timeout": rollout.get("rollout_timeout", False),
            "torque_limit_sane": rollout.get("torque_limit_sane", True),
            "torque_limit_violation_count": rollout.get(
                "torque_limit_violation_count", 0
            ),
            "braking_direction_consistency_fraction": rollout.get(
                "braking_direction_consistency_fraction", np.nan
            ),
            "velocity_sign_reversal_joints": ",".join(
                str(index + 1)
                for index, reversed_velocity in enumerate(
                    rollout.get("velocity_sign_reversal", [False] * JOINT_COUNT)
                )
                if reversed_velocity
            ),
        }
        row.update({column: float(data.loc[index, column]) for column in q_columns})
        row.update({column: float(data.loc[index, column]) for column in dq_columns})
        rows.append(row)
    results = pd.DataFrame(rows)
    if not results.empty:
        finite_errors = results["initial_h_error_m"].to_numpy(float)
        finite_errors = finite_errors[np.isfinite(finite_errors)]
        if finite_errors.size:
            max_error = float(np.max(np.abs(finite_errors)))
            if max_error > INITIAL_H_TOLERANCE:
                raise RuntimeError(
                    "Python/C++ initial HOCBF h mismatch: "
                    f"max error {max_error:.6g} m exceeds tolerance "
                    f"{INITIAL_H_TOLERANCE:.6g} m; geometry/barrier contract is not aligned."
                )
        if "torque_limit_sane" in results and not results["torque_limit_sane"].astype(bool).all():
            bad = results.loc[~results["torque_limit_sane"].astype(bool), "time"].to_numpy(float)
            raise RuntimeError(
                "Braking oracle actuator torque limits were violated at samples: "
                + ", ".join(f"{value:.6g}s" for value in bad)
            )
        if "braking_direction_consistency_fraction" in results:
            direction = results["braking_direction_consistency_fraction"].to_numpy(float)
            if np.isfinite(direction).any() and np.nanmin(direction) < 0.99:
                raise RuntimeError(
                    "Braking direction consistency is below 0.99 for at least one rollout; "
                    "do not interpret viability transitions until the oracle is diagnosed."
                )
        if "terminal_hold_valid" in results:
            safe_without_hold = results["termination_reason"].eq("safe_stop") & ~results[
                "terminal_hold_valid"
            ].astype(bool)
            if safe_without_hold.any():
                raise RuntimeError("A safe_stop rollout failed terminal hold validation.")
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "braking_viability_results.csv", index=False)
    analysis_duration = time_module.perf_counter() - analysis_start
    summary = build_summary(
        data,
        results,
        refined,
        rollout_count=len(evaluations),
        analysis_duration_s=analysis_duration,
    )
    summary.to_csv(output_dir / "braking_viability_summary.csv", index=False)
    build_encounter_episodes(data, results).to_csv(
        output_dir / "braking_viability_episodes.csv", index=False
    )
    plot_timeline(data, results, output_dir, summary.iloc[0].to_dict())
    print_summary(data, results, summary.iloc[0].to_dict())
    return results


def build_summary(
    data: pd.DataFrame,
    results: pd.DataFrame,
    refined: bool,
    rollout_count: int | None = None,
    analysis_duration_s: float | None = None,
) -> pd.DataFrame:
    t_psi1 = _first_negative_time(data, "minimum_hocbf_psi1_m_s")
    t_h = _first_negative_time(data, "minimum_hocbf_h_m")
    loss_rows = (
        results.loc[results["termination_reason"] == "boundary_violation"]
        if not results.empty and "termination_reason" in results
        else results.iloc[0:0]
    )
    transition_rows = []
    if not results.empty:
        reasons = results["termination_reason"].to_numpy()
        for row_index in np.flatnonzero(
            (reasons[:-1] == "safe_stop") & (reasons[1:] == "boundary_violation")
        ):
            transition_rows.append(results.iloc[int(row_index) + 1])
    transition_observed = bool(transition_rows)
    # Normally this is the first false sample after a true sample.  If the
    # log starts outside the approximation, retain the first false sample but
    # expose that no true->false transition was observed.
    t_loss = (
        float(transition_rows[0]["time"])
        if transition_observed
        else (float(loss_rows["time"].min()) if not loss_rows.empty else np.nan)
    )
    loss_row = None
    if np.isfinite(t_loss):
        loss_row = results.loc[results["time"].sub(t_loss).abs().idxmin()]

    summary: dict[str, object] = {
        "t_viability_loss": t_loss,
        "t_psi1_negative": t_psi1,
        "t_h_negative": t_h,
        "viability_loss_earlier_than_psi1_ms": (
            1000.0 * (t_psi1 - t_loss) if np.isfinite(t_loss) and np.isfinite(t_psi1) else np.nan
        ),
        "viability_loss_earlier_than_h_ms": (
            1000.0 * (t_h - t_loss) if np.isfinite(t_loss) and np.isfinite(t_h) else np.nan
        ),
        "sample_count": int(len(results)),
        "safe_stop_count": int((results["termination_reason"] == "safe_stop").sum())
        if "termination_reason" in results
        else 0,
        "boundary_violation_count": int(
            (results["termination_reason"] == "boundary_violation").sum()
        )
        if "termination_reason" in results
        else 0,
        "solver_failed_count": int((results["termination_reason"] == "solver_failed").sum())
        if "termination_reason" in results
        else 0,
        "timeout_count": int((results["termination_reason"] == "timeout").sum())
        if "termination_reason" in results
        else 0,
        "rollout_count": int(rollout_count) if rollout_count is not None else int(len(results)),
        "analysis_duration_s": (
            float(analysis_duration_s) if analysis_duration_s is not None else np.nan
        ),
        "transition_refined": bool(refined),
        "viability_transition_observed": transition_observed,
        "torque_limit_sanity_all": (
            bool(results["torque_limit_sane"].astype(bool).all())
            if "torque_limit_sane" in results
            else True
        ),
        "number_of_torque_limit_violations": int(
            results["torque_limit_violation_count"].sum()
            if "torque_limit_violation_count" in results
            else 0
        ),
        "violating_sample_times": ";".join(
            f"{time:.6g}"
            for time in results.loc[
                results["torque_limit_violation_count"] > 0, "time"
            ].to_numpy(float)
        ) if "torque_limit_violation_count" in results else "",
        "minimum_braking_direction_consistency_fraction": (
            float(results["braking_direction_consistency_fraction"].min())
            if "braking_direction_consistency_fraction" in results
            and results["braking_direction_consistency_fraction"].notna().any()
            else np.nan
        ),
        "max_initial_h_error_m": (
            float(np.max(np.abs(results["initial_h_error_m"].to_numpy(float))))
            if not results.empty
            and "initial_h_error_m" in results
            and results["initial_h_error_m"].notna().any()
            else np.nan
        ),
        "mean_initial_h_error_m": (
            float(np.mean(np.abs(results["initial_h_error_m"].to_numpy(float))))
            if not results.empty
            and "initial_h_error_m" in results
            and results["initial_h_error_m"].notna().any()
            else np.nan
        ),
        "mean_braking_direction_consistency_fraction": (
            float(results["braking_direction_consistency_fraction"].mean())
            if "braking_direction_consistency_fraction" in results
            and results["braking_direction_consistency_fraction"].notna().any()
            else np.nan
        ),
        "samples_with_direction_consistency_below_threshold": int(
            (results["braking_direction_consistency_fraction"] < 0.99).sum()
            if "braking_direction_consistency_fraction" in results else 0
        ),
        "minimum_joint_position_margin": (
            float(results["minimum_joint_position_margin"].min())
            if "minimum_joint_position_margin" in results else np.nan
        ),
        "minimum_joint_velocity_margin": (
            float(results["minimum_joint_velocity_margin"].min())
            if "minimum_joint_velocity_margin" in results else np.nan
        ),
        "joint_limit_violation_count": int(
            results["joint_limit_violation_count"].sum()
            if "joint_limit_violation_count" in results else 0
        ),
        "terminal_hold_failed_count": int(
            (results["termination_reason"] == "terminal_hold_failed").sum()
            if "termination_reason" in results else 0
        ),
    }
    if loss_row is not None:
        summary.update(
            {
                "viability_loss_h": float(loss_row["h"]),
                "viability_loss_psi1": float(loss_row["psi1"]),
            }
        )
        for column in plot_qp.RAW_JOINT_POSITION_COLUMNS:
            summary[f"viability_loss_{column}"] = float(loss_row[column])
        for column in plot_qp.RAW_JOINT_VELOCITY_COLUMNS:
            summary[f"viability_loss_{column}"] = float(loss_row[column])
    else:
        summary.update({"viability_loss_h": np.nan, "viability_loss_psi1": np.nan})
        for column in (*plot_qp.RAW_JOINT_POSITION_COLUMNS, *plot_qp.RAW_JOINT_VELOCITY_COLUMNS):
            summary[f"viability_loss_{column}"] = np.nan
    return pd.DataFrame([summary])


def build_encounter_episodes(
    data: pd.DataFrame, results: pd.DataFrame, minimum_separation_s: float = 1.0
) -> pd.DataFrame:
    time = data["time"].to_numpy(float)
    h = data["minimum_hocbf_h_m"].to_numpy(float)
    candidates = np.flatnonzero(
        np.isfinite(h)
        & ((np.r_[True, h[1:] <= h[:-1]]) & (np.r_[h[:-1] <= h[1:], True]))
    )
    selected: list[int] = []
    for index in candidates[np.argsort(h[candidates])]:
        if all(abs(time[index] - time[other]) >= minimum_separation_s for other in selected):
            selected.append(int(index))
    selected.sort()
    rows = []
    for episode_id, valley in enumerate(selected, start=1):
        left = (
            (time[selected[episode_id - 2]] + time[valley]) / 2.0
            if episode_id > 1 else time[0]
        )
        right = (
            (time[valley] + time[selected[episode_id]]) / 2.0
            if episode_id < len(selected) else time[-1]
        )
        data_window = data.loc[(data["time"] >= left) & (data["time"] <= right)]
        result_window = results.loc[(results["time"] >= left) & (results["time"] <= right)]
        psi_negative = data_window.loc[data_window["minimum_hocbf_psi1_m_s"] < 0.0, "time"]
        h_negative = data_window.loc[data_window["minimum_hocbf_h_m"] < 0.0, "time"]
        transitions = _transition_brackets(
            result_window.index.to_list(), {index: results.loc[index].to_dict() for index in result_window.index}
        ) if len(result_window) > 1 else []
        loss_times = [float(results.loc[upper, "time"]) for lower, upper, direction in transitions if direction == "loss"]
        critical_h = result_window.loc[result_window["h"].idxmin()] if len(result_window) else None
        critical_psi = result_window.loc[result_window["psi1"].idxmin()] if len(result_window) else None
        boundary = result_window.loc[result_window["termination_reason"].eq("boundary_violation")]
        boundary = boundary.iloc[0] if len(boundary) else None
        rows.append(
            {
                "episode_id": episode_id,
                "episode_start_s": left,
                "episode_end_s": right,
                "minimum_h": float(data_window["minimum_hocbf_h_m"].min()),
                "t_psi1_negative": float(psi_negative.iloc[0]) if len(psi_negative) else np.nan,
                "t_viability_loss": min(loss_times) if loss_times else np.nan,
                "t_h_negative": float(h_negative.iloc[0]) if len(h_negative) else np.nan,
                "viability_loss_minus_psi1_ms": (
                    1000.0 * (min(loss_times) - float(psi_negative.iloc[0]))
                    if loss_times and len(psi_negative) else np.nan
                ),
                "h_negative_minus_viability_loss_ms": (
                    1000.0 * (float(h_negative.iloc[0]) - min(loss_times))
                    if loss_times and len(h_negative) else np.nan
                ),
                "critical_h_link": critical_h.get("minimum_h_link", np.nan) if critical_h is not None else np.nan,
                "critical_h_sphere": critical_h.get("minimum_h_sphere", np.nan) if critical_h is not None else np.nan,
                "critical_psi1_link": critical_psi.get("critical_psi1_link", np.nan) if critical_psi is not None else np.nan,
                "critical_psi1_sphere": critical_psi.get("critical_psi1_sphere", np.nan) if critical_psi is not None else np.nan,
                "boundary_crossing_link": boundary.get("boundary_crossing_link", np.nan) if boundary is not None else np.nan,
                "boundary_crossing_sphere": boundary.get("boundary_crossing_sphere", np.nan) if boundary is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_timeline(
    data: pd.DataFrame,
    results: pd.DataFrame,
    output_dir: Path,
    summary: dict[str, object],
) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    time = data["time"].to_numpy(float)
    h = data["minimum_hocbf_h_m"].to_numpy(float)
    psi1 = data["minimum_hocbf_psi1_m_s"].to_numpy(float)
    axes[0].plot(time, h, label="minimum h")
    axes[0].axhline(0.0, color="black", linestyle="--")
    axes[1].plot(time, psi1, color="#EE7733", label="minimum psi1")
    axes[1].axhline(0.0, color="black", linestyle="--")
    if not results.empty:
        reason = results["termination_reason"].astype(str).to_numpy()
        status_value = np.where(
            reason == "safe_stop",
            1.0,
            np.where(reason == "boundary_violation", 0.0, 0.5),
        )
        colors = np.where(
            reason == "safe_stop",
            "#228833",
            np.where(reason == "boundary_violation", "#CC6677", "#999999"),
        )
        axes[2].scatter(results["time"], status_value, c=colors, s=24)
        axes[2].set_yticks([0.0, 0.5, 1.0], ["boundary", "unknown", "safe stop"])
    axes[2].set_ylabel("braking outcome")
    axes[0].set_ylabel("h [m]")
    axes[1].set_ylabel("psi1 [m/s]")
    axes[2].set_xlabel("Time [s]")
    viability_label = (
        "first viability true→false"
        if bool(summary.get("viability_transition_observed", False))
        else "first non-viable sampled state"
    )
    events = (
        (summary.get("t_viability_loss"), viability_label, "#4477AA", "-"),
        (summary.get("t_psi1_negative"), "first psi1<0", "#EE7733", ":"),
        (summary.get("t_h_negative"), "first h<0", "#CC6677", "-."),
    )
    for event_time, label, color, style in events:
        if event_time is not None and np.isfinite(float(event_time)):
            for axis in axes:
                axis.axvline(float(event_time), color=color, linestyle=style, label=label)
    for axis in axes:
        axis.legend()
    figure.suptitle("Maximum-braking viability approximation")
    figure.savefig(output_dir / "braking_viability_timeline.png", bbox_inches="tight")


def print_summary(
    data: pd.DataFrame, results: pd.DataFrame, summary: dict[str, object]
) -> None:
    viable = (
        (results["termination_reason"] == "safe_stop").to_numpy()
        if not results.empty and "termination_reason" in results
        else np.array([], dtype=bool)
    )
    print(
        f"Sampled states: {len(results)}; safe_stop={int(summary.get('safe_stop_count', viable.sum()))}, "
        f"boundary_violation={int(summary.get('boundary_violation_count', 0))}, "
        f"solver_failed={int(summary.get('solver_failed_count', 0))}, "
        f"timeout={int(summary.get('timeout_count', 0))}"
    )
    print(
        f"Independent braking rollouts: {int(summary.get('rollout_count', len(results)))}; "
        f"total analysis time: {float(summary.get('analysis_duration_s', np.nan)):.3f} s"
    )
    print(
        "initial h cross-check: "
        f"max error={float(summary.get('max_initial_h_error_m', np.nan)):.6g} m, "
        f"mean absolute error={float(summary.get('mean_initial_h_error_m', np.nan)):.6g} m"
    )
    print(
        "oracle sanity: torque violations="
        f"{summary.get('number_of_torque_limit_violations', 0)}, "
        "direction consistency min/mean="
        f"{float(summary.get('minimum_braking_direction_consistency_fraction', np.nan)):.6g}/"
        f"{float(summary.get('mean_braking_direction_consistency_fraction', np.nan)):.6g}, "
        f"joint-limit violations={int(summary.get('joint_limit_violation_count', 0))}, "
        f"terminal_hold_failed={int(summary.get('terminal_hold_failed_count', 0))}"
    )
    for key in ("t_viability_loss", "t_psi1_negative", "t_h_negative"):
        value = summary.get(key, np.nan)
        print(f"{key} = {float(value):.6g} s" if np.isfinite(float(value)) else f"{key} = NaN")
    print(
        "viability loss lead vs psi1<0 = "
        f"{float(summary['viability_loss_earlier_than_psi1_ms']):.3f} ms"
        if np.isfinite(float(summary["viability_loss_earlier_than_psi1_ms"]))
        else "viability loss lead vs psi1<0 = NaN"
    )
    print(
        "viability loss lead vs h<0 = "
        f"{float(summary['viability_loss_earlier_than_h_ms']):.3f} ms"
        if np.isfinite(float(summary["viability_loss_earlier_than_h_ms"]))
        else "viability loss lead vs h<0 = NaN"
    )
    if np.isfinite(float(summary.get("t_viability_loss", np.nan))):
        print("State at first viability loss (logged q,dq):")
        print("h =", summary["viability_loss_h"], "psi1 =", summary["viability_loss_psi1"])
        q = [summary[f"viability_loss_q_{index}"] for index in range(1, JOINT_COUNT + 1)]
        dq = [summary[f"viability_loss_dq_{index}"] for index in range(1, JOINT_COUNT + 1)]
        print("q =", np.asarray(q))
        print("dq =", np.asarray(dq))
    if not results.empty:
        initial_time = float(results["time"].min())
        low_speed = results.loc[results["time"] > initial_time + 1e-12]
        if low_speed.empty:
            low_speed = results.iloc[[0]]
        row = low_speed.iloc[0]
        dq = row[[f"dq_{index}" for index in range(1, JOINT_COUNT + 1)]].to_numpy(float)
        print("Low-speed start sanity sample:")
        print(
            f"time={row['time']:.6g} s, initial speed={np.max(np.abs(dq)):.6g} rad/s, "
            f"duration={row['braking_duration_s']:.6g} s, "
            f"termination={row['termination_reason']}, "
            f"minimum h={row['minimum_h_during_braking_m']:.6g} m, "
            f"final speed={row['final_speed_inf_norm_rad_s']:.6g} rad/s, "
            f"velocity sign-reversal joints: {row['velocity_sign_reversal_joints'] or 'none'}"
        )
    print(
        "Interpretation: braking_viable=false means outside the maximum-braking "
        "viability approximation, not outside the true viability kernel."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--max-states",
        type=int,
        default=0,
        help="Optional cap for quick probes; default 0 scans the full coarse trajectory.",
    )
    parser.add_argument(
        "--sparse-step",
        type=float,
        default=VALIDATION_SCAN_STEP,
        help="Validation full-trajectory scan spacing in seconds (default: 0.05).",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or args.csv_path.parent
    analyze(
        args.csv_path,
        output_dir,
        args.max_states,
        args.sparse_step,
    )
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
