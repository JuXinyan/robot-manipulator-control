from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_braking_viability.py"
SPEC = importlib.util.spec_from_file_location("analyze_braking_viability", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class BrakingViabilityAnalysisTest(unittest.TestCase):
    def test_enumerates_all_static_obstacles(self) -> None:
        model = MODULE.mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <geom name="floor" type="plane" size="1 1 0.1"/>
                <geom name="static_obstacle_wrist_geom" type="sphere" size="0.03"/>
                <geom name="static_obstacle_elbow_geom" type="sphere" size="0.02"/>
              </worldbody>
            </mujoco>
            """
        )
        names = {
            MODULE.mujoco.mj_id2name(
                model, MODULE.mujoco.mjtObj.mjOBJ_GEOM, geom_id
            )
            for geom_id in MODULE._obstacle_geom_ids(model)
        }
        self.assertEqual(
            names,
            {"static_obstacle_wrist_geom", "static_obstacle_elbow_geom"},
        )

    def test_selects_psi1_and_h_events(self) -> None:
        data = pd.DataFrame(
            {
                "minimum_hocbf_h_m": [0.3, 0.2, 0.1, 0.02, -0.01, -0.02, -0.03],
                "minimum_hocbf_psi1_m_s": [0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.5],
            }
        )
        indices = MODULE.select_state_indices(data, limit=24)
        self.assertIn(0, indices)
        self.assertIn(2, indices)  # first psi1 < 0
        self.assertIn(4, indices)  # first h < 0

    def test_sphere_cover_is_conservative(self) -> None:
        first = np.zeros(3)
        second = np.array([0.37, 0.0, 0.0])
        spheres = MODULE._capsule_spheres((first, second), 0.08, 0.08)
        for parameter in np.linspace(0.0, 1.0, 501):
            point = first + parameter * (second - first)
            self.assertLessEqual(
                min(np.linalg.norm(point - center) - radius for center, radius in spheres),
                1e-12,
            )

    def test_coarse_scan_and_summary_report_transition(self) -> None:
        data = pd.DataFrame(
            {
                "time": np.arange(0.0, 1.01, 0.1),
                "minimum_hocbf_h_m": np.linspace(0.2, -0.1, 11),
                "minimum_hocbf_psi1_m_s": np.linspace(0.1, -0.2, 11),
            }
        )
        indices = MODULE.sparse_scan_indices(data, sparse_step=0.5)
        self.assertIn(0, indices)
        self.assertIn(10, indices)
        self.assertLessEqual(len(indices), len(data))
        result_values = {
            "sample_index": [0, 5, 6],
            "time": [0.0, 0.5, 0.6],
            "h": [0.2, 0.05, -0.01],
            "psi1": [0.1, -0.02, -0.03],
            "braking_viable": [True, True, False],
            "termination_reason": ["safe_stop", "safe_stop", "boundary_violation"],
        }
        for index in range(1, 8):
            result_values[f"q_{index}"] = [0.0, 0.1, 0.2]
            result_values[f"dq_{index}"] = [0.0, 0.1, 0.2]
        results = pd.DataFrame(result_values)
        summary = MODULE.build_summary(data, results, refined=True).iloc[0]
        self.assertAlmostEqual(summary["t_viability_loss"], 0.6)
        self.assertAlmostEqual(summary["t_psi1_negative"], 0.4)
        self.assertAlmostEqual(summary["t_h_negative"], 0.7)
        self.assertAlmostEqual(summary["viability_loss_earlier_than_h_ms"], 100.0)
        self.assertEqual(summary["safe_stop_count"], 2)
        self.assertEqual(summary["boundary_violation_count"], 1)

    def test_true_to_false_bracket_is_detected(self) -> None:
        evaluations = {
            0: {"termination_reason": "safe_stop"},
            3: {"termination_reason": "safe_stop"},
            6: {"termination_reason": "boundary_violation"},
        }
        self.assertEqual(
            MODULE._first_true_to_false_bracket([0, 3, 6], evaluations), (3, 6)
        )
        self.assertIsNone(
            MODULE._first_true_to_false_bracket(
                [0, 3, 6],
                {
                    0: {"termination_reason": "safe_stop"},
                    3: {"termination_reason": "timeout"},
                    6: {"termination_reason": "boundary_violation"},
                },
            )
        )


if __name__ == "__main__":
    unittest.main()
