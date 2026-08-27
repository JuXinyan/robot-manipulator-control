from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "plot_qp.py"
SPEC = importlib.util.spec_from_file_location("plot_qp", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_qp = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = plot_qp
SPEC.loader.exec_module(plot_qp)


class HocbfAblationAnalysisTest(unittest.TestCase):
    def test_ellipse_arc_target_reconstruction(self) -> None:
        home_position = np.array([0.4, -0.2, 0.7])
        angular_speed = 0.5
        start_angle = -0.5 * np.pi
        end_angle = 0.5 * np.pi
        traversal_duration = (end_angle - start_angle) / angular_speed
        half_period = traversal_duration + 1.0
        time = np.array([0.0, half_period, 2.0 * half_period])
        metadata = {
            "trajectory_type": "home_started_ellipse_arc",
            "ellipse_arc_axes_length_m": "[0.3,0.2]",
            "ellipse_arc_center_shift_m": "[0.0,0.0,0.0]",
            "ellipse_arc_rotation_degrees": "[0.0,0.0,0.0]",
            "ellipse_arc_angular_speed_rad_s": str(angular_speed),
            "ellipse_arc_start_angle_rad": str(start_angle),
            "ellipse_arc_end_angle_rad": str(end_angle),
        }
        target = plot_qp.reconstruct_target_position(
            time, home_position, np.eye(3), metadata
        )
        expected_end = home_position + np.array([0.0, 0.4, 0.0])
        np.testing.assert_allclose(
            target,
            np.vstack((home_position, expected_end, home_position)),
            rtol=0.0,
            atol=1e-12,
        )

    def test_linear_and_hold_target_reconstruction(self) -> None:
        home_position = np.array([1.0, 2.0, 3.0])
        displacement = np.array([0.3, -0.6, 0.15])
        time = np.array([0.0, 1.0, 2.5, 3.5, 5.0])
        metadata = {
            "trajectory_type": "home_started_linear_oscillation",
            "linear_cycle_period_s": "5.0",
            "linear_displacement_m": "[0.3,-0.6,0.15]",
        }
        target = plot_qp.reconstruct_target_position(
            time, home_position, np.eye(3), metadata
        )
        expected = np.vstack(
            (
                home_position,
                home_position + displacement / 3.0,
                home_position + displacement,
                home_position + 2.0 * displacement / 3.0,
                home_position,
            )
        )
        np.testing.assert_allclose(target, expected, rtol=0.0, atol=1e-12)

        hold = plot_qp.reconstruct_target_position(
            time,
            home_position,
            np.eye(3),
            {"trajectory_type": "hold_current_pose"},
        )
        np.testing.assert_allclose(
            hold,
            np.repeat(home_position[None, :], len(time), axis=0),
            rtol=0.0,
            atol=0.0,
        )

    def test_ablation_contract_checks_time_grid_and_writes_outputs(self) -> None:
        baseline = self.make_analysis_frame(False)
        hocbf = self.make_analysis_frame(True)
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(directory)
            plot_qp.analyze_hocbf_ablation(
                baseline, hocbf, output_directory, start_time=0.0
            )
            self.assertTrue((output_directory / "hocbf_ablation.png").is_file())
            self.assertTrue(
                (output_directory / "hocbf_ablation_summary.csv").is_file()
            )

        hocbf.loc[1, "time"] = 0.002
        with self.assertRaisesRegex(ValueError, "sample time grid"):
            plot_qp.analyze_hocbf_ablation(
                baseline, hocbf, Path(tempfile.gettempdir()), start_time=0.0
            )

    @staticmethod
    def make_analysis_frame(hocbf_enabled: bool) -> pd.DataFrame:
        data = pd.DataFrame(
            {
                "time": [0.0, 0.001],
                "position_error_mm": [1.0, 2.0],
                "condition_number": [3.0, 4.0],
                "minimum_evaluated_clearance_m": [0.1, 0.09],
                "minimum_hocbf_h_m": [0.08, 0.07],
                "minimum_hocbf_psi1_m_s": [0.2, 0.1],
                "minimum_hocbf_phi2_m_s2": [0.3, 0.2],
                "maximum_hocbf_constraint_violation_m_s2": [0.0, 0.0],
            }
        )
        for column in (
            *plot_qp.RAW_JOINT_POSITION_COLUMNS,
            *plot_qp.RAW_JOINT_VELOCITY_COLUMNS,
        ):
            data[column] = 0.0
        data.attrs["metadata"] = {
            "controller_name": "HOCBF" if hocbf_enabled else "baseline",
            "controller_type": (
                "inverse_dynamics_qp_hocbf"
                if hocbf_enabled
                else "inverse_dynamics_qp"
            ),
            "ablation_group": "qp_hocbf" if hocbf_enabled else "baseline_qp",
            "hocbf_constraints_enabled": "true" if hocbf_enabled else "false",
            "hocbf_safety_distance_m": "0.02",
            "shared_setting": "identical",
        }
        return data


if __name__ == "__main__":
    unittest.main()
