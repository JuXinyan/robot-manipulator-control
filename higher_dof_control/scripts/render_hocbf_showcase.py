from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs" / "hocbf"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT.parent / "docs" / "media" / "hocbf"
DEFAULT_MODEL = (
    PROJECT_ROOT
    / "models"
    / "franka_fr3"
    / "obstacle_scene.xml"
)
JOINT_COLUMNS = [f"q_{index}" for index in range(1, 8)]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay HOCBF experiment logs through MuJoCo's offscreen renderer "
            "and encode the README showcase videos."
        )
    )
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--baseline-log", default="baseline_qp_residual_off.csv")
    parser.add_argument("--hocbf-log", default="hocbf_qp_residual_on.csv")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-azimuth", type=float, default=30.0)
    parser.add_argument("--camera-elevation", type=float, default=-35.0)
    parser.add_argument("--camera-distance", type=float, default=1.7)
    return parser.parse_args()


def load_log(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"time", "minimum_evaluated_clearance_m", *JOINT_COLUMNS}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    if data.empty or not np.all(np.isfinite(data[["time", *JOINT_COLUMNS]])):
        raise ValueError(f"{path} contains no finite trajectory to replay.")
    metadata_path = path.with_suffix(".metadata")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing experiment metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        data.attrs["metadata"] = dict(
            line.strip().split("=", 1)
            for line in metadata_file
            if "=" in line
        )
    return data


def joint_addresses(model: mujoco.MjModel) -> list[int]:
    addresses = []
    for index in range(1, 8):
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{index}"
        )
        if joint_id < 0:
            raise ValueError(f"Model does not contain fr3_joint{index}.")
        addresses.append(int(model.jnt_qposadr[joint_id]))
    return addresses


def frame_rows(data: pd.DataFrame, fps: int) -> pd.DataFrame:
    duration = float(data["time"].iloc[-1])
    frame_times = np.arange(0.0, duration + 0.5 / fps, 1.0 / fps)
    indices = np.searchsorted(data["time"].to_numpy(float), frame_times)
    indices = np.clip(indices, 0, len(data) - 1)
    return data.iloc[indices].reset_index(drop=True)


def add_safety_shells(
    renderer: mujoco.Renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    safety_distance: float,
) -> None:
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name is None or not name.startswith("static_obstacle"):
            continue
        geom_type = model.geom_type[geom_id]
        if geom_type not in (
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
        ):
            continue
        if renderer.scene.ngeom >= renderer.scene.maxgeom:
            return
        color = np.append(model.geom_rgba[geom_id, :3], 0.16)
        geom = renderer.scene.geoms[renderer.scene.ngeom]
        size = model.geom_size[geom_id].copy()
        size[0] += safety_distance
        mujoco.mjv_initGeom(
            geom,
            geom_type,
            size,
            data.geom_xpos[geom_id],
            data.geom_xmat[geom_id].reshape(-1),
            color,
        )
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        renderer.scene.ngeom += 1


def encode_replay(
    model_path: Path,
    data: pd.DataFrame,
    output_path: Path,
    title: str,
    ffmpeg: str,
    fps: int,
    width: int,
    height: int,
    safety_distance: float,
    camera_azimuth: float,
    camera_elevation: float,
    camera_distance: float,
) -> None:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    simulation = mujoco.MjData(model)
    addresses = joint_addresses(model)
    rows = frame_rows(data, fps)

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.0, -0.10, 0.48]
    camera.distance = camera_distance
    camera.azimuth = camera_azimuth
    camera.elevation = camera_elevation

    title_filter = (
        "drawbox=x=18:y=18:w=330:h=48:color=black@0.58:t=fill,"
        f"drawtext=text='{title}':x=36:y=31:fontsize=24:fontcolor=white"
    )
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-vf",
        title_filter,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]

    renderer = mujoco.Renderer(model, height=height, width=width)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for _, row in rows.iterrows():
            simulation.qpos[addresses] = row[JOINT_COLUMNS].to_numpy(float)
            mujoco.mj_forward(model, simulation)
            renderer.update_scene(simulation, camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            add_safety_shells(
                renderer, model, simulation, safety_distance
            )
            process.stdin.write(renderer.render().tobytes())
        process.stdin.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg exited with status {return_code}.")
    except BaseException:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        raise
    finally:
        renderer.close()


def encode_comparison(
    baseline: Path,
    hocbf: Path,
    output: Path,
    ffmpeg: str,
) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(baseline),
            "-i",
            str(hocbf),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        check=True,
    )


def encode_gif(comparison: Path, output: Path, ffmpeg: str) -> None:
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(comparison),
            "-vf",
            (
                "fps=12,scale=900:-2:flags=lanczos,split[s0][s1];"
                "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
            ),
            "-loop",
            "0",
            str(output),
        ],
        check=True,
    )


def main() -> None:
    arguments = parse_arguments()
    if arguments.fps <= 0 or arguments.width <= 0 or arguments.height <= 0:
        raise ValueError("FPS and output dimensions must be positive.")
    if (
        not np.isfinite(arguments.camera_azimuth)
        or not np.isfinite(arguments.camera_elevation)
        or not np.isfinite(arguments.camera_distance)
        or arguments.camera_distance <= 0.0
    ):
        raise ValueError("Camera parameters must be finite and distance positive.")
    ffmpeg = shutil.which(arguments.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError(
            f"Could not find ffmpeg executable: {arguments.ffmpeg}"
        )

    baseline_data = load_log(
        arguments.log_dir / arguments.baseline_log
    )
    hocbf_data = load_log(
        arguments.log_dir / arguments.hocbf_log
    )
    recorded_models = {
        Path(data.attrs["metadata"]["model_path"]).name
        for data in (baseline_data, hocbf_data)
    }
    if recorded_models != {arguments.model.name}:
        raise ValueError(
            "Selected model does not match the model_path recorded by both "
            f"showcase logs: selected={arguments.model.name}, "
            f"recorded={sorted(recorded_models)}"
        )
    safety_distance = float(
        hocbf_data.attrs["metadata"]["hocbf_safety_distance_m"]
    )
    baseline_safety_distance = float(
        baseline_data.attrs["metadata"]["hocbf_safety_distance_m"]
    )
    if (
        not np.isfinite(safety_distance)
        or safety_distance < 0.0
        or not np.isclose(safety_distance, baseline_safety_distance)
    ):
        raise ValueError(
            "Showcase logs must contain the same finite, non-negative "
            "hocbf_safety_distance_m metadata."
        )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_video = arguments.output_dir / "baseline_qp.mp4"
    hocbf_video = arguments.output_dir / "hocbf_qp.mp4"
    comparison_video = arguments.output_dir / "baseline_vs_hocbf.mp4"
    comparison_gif = arguments.output_dir / "baseline_vs_hocbf.gif"

    encode_replay(
        arguments.model,
        baseline_data,
        baseline_video,
        "Baseline QP",
        ffmpeg,
        arguments.fps,
        arguments.width,
        arguments.height,
        safety_distance,
        arguments.camera_azimuth,
        arguments.camera_elevation,
        arguments.camera_distance,
    )
    encode_replay(
        arguments.model,
        hocbf_data,
        hocbf_video,
        "QP + HOCBF + Residual",
        ffmpeg,
        arguments.fps,
        arguments.width,
        arguments.height,
        safety_distance,
        arguments.camera_azimuth,
        arguments.camera_elevation,
        arguments.camera_distance,
    )
    encode_comparison(baseline_video, hocbf_video, comparison_video, ffmpeg)
    encode_gif(comparison_video, comparison_gif, ffmpeg)
    print(f"Wrote showcase media to {arguments.output_dir}")


if __name__ == "__main__":
    main()
