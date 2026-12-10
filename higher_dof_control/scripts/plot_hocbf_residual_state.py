#!/usr/bin/env python3
"""
Diagnostic plot — HOCBF layer states before vs after residual compensation.

Reads the two HOCBF-controller ablation logs written by fr3_hocbf_demo:

    higher_dof_control/logs/hocbf/hocbf_qp_residual_off.csv   -> "residual OFF" (before)
    higher_dof_control/logs/hocbf/hocbf_qp_residual_on.csv    -> "residual ON"  (after)

and draws the three HOCBF layer states stacked on a shared time axis:

    phi0 = h    [m]      barrier value (clearance minus safety margin)
    phi1 = psi1 [m/s]    first-order HOCBF state  (h_dot + k1 * h)
    phi2        [m/s^2]  second-order HOCBF state / constraint LHS
                         (commanded = solid, actual = dashed)

By default each panel shows the run-wide worst case (the ``minimum_hocbf_*``
columns), which is what makes the "barrier violated vs. barrier held" contrast
obvious. Pass --critical to instead follow the critical link reported each step.

The image is written next to the logs (logs/hocbf/) unless --out-dir is given.

Run it from higher_dof_control/ with a Python that has pandas + matplotlib:

    python scripts/plot_hocbf_residual_state.py
    python scripts/plot_hocbf_residual_state.py --critical --start 1.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # higher_dof_control/
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs" / "hocbf"
DEFAULT_OUT_DIR = DEFAULT_LOG_DIR

BEFORE = ("hocbf_qp_residual_off.csv", "residual OFF (before)", "#1f77b4")
AFTER = ("hocbf_qp_residual_on.csv", "residual ON (after)", "#d62728")

N_LINKS = 7


def read_metadata(csv_path: Path) -> dict[str, str]:
    meta_path = csv_path.with_suffix(".metadata")
    values: dict[str, str] = {}
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if "=" in line:
                key, _, val = line.partition("=")
                values[key.strip()] = val.strip()
    return values


def critical_link_series(data: pd.DataFrame, prefix: str, suffix: str) -> np.ndarray:
    """Per-row value of ``{prefix}{link}{suffix}`` for the step's critical link."""
    indices = pd.to_numeric(
        data["critical_hocbf_link_index"], errors="coerce"
    ).to_numpy(float)
    result = np.full(len(data), np.nan)
    for link in range(N_LINKS):
        column = f"{prefix}{link + 1}{suffix}"
        if column in data.columns:
            mask = np.isfinite(indices) & (indices == link)
            result[mask] = data.loc[mask, column].to_numpy(float)
    return result


def series_for(data: pd.DataFrame, layer: str, use_critical: bool) -> np.ndarray:
    """layer in {"h", "psi1", "phi2_commanded", "phi2_actual"}."""
    if use_critical:
        prefix, suffix = {
            "h": ("hocbf_h_link", "_m"),
            "psi1": ("hocbf_psi1_link", "_m_s"),
            "phi2_commanded": ("hocbf_phi2_commanded_link", "_m_s2"),
            "phi2_actual": ("hocbf_phi2_actual_link", "_m_s2"),
        }[layer]
        return critical_link_series(data, prefix, suffix)
    # run-wide worst case
    if layer in ("phi2_commanded", "phi2_actual"):
        column = "minimum_hocbf_phi2_m_s2"
    else:
        column = {"h": "minimum_hocbf_h_m", "psi1": "minimum_hocbf_psi1_m_s"}[layer]
    return pd.to_numeric(data[column], errors="coerce").to_numpy(float)


def load(csv_path: Path, start: float) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(
            f"missing log: {csv_path}\n"
            "run the demo first:  (cd higher_dof_control && ./build/fr3_hocbf_demo)"
        )
    data = pd.read_csv(csv_path)
    if start > 0.0:
        data = data.loc[data["time"] >= start].reset_index(drop=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="folder holding the *.csv logs")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where to write the image (default: logs/hocbf/)")
    parser.add_argument("--start", type=float, default=0.0, help="drop the first N seconds (settling transient)")
    parser.add_argument("--critical", action="store_true", help="follow the per-step critical link instead of the run-wide minimum")
    parser.add_argument("--name", default="hocbf_ablation_state_diagnostic", help="output file stem")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    runs = []
    for filename, label, color in (BEFORE, AFTER):
        csv_path = args.log_dir / filename
        frame = load(csv_path, args.start)
        runs.append((frame, label, color, read_metadata(csv_path)))

    safety = np.nan
    for _, _, _, meta in runs:
        try:
            safety = float(meta.get("hocbf_safety_distance_m", "nan"))
        except ValueError:
            pass
        if np.isfinite(safety):
            break

    scope = "critical link" if args.critical else "run-wide minimum"
    figure, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained")

    for frame, label, color, _ in runs:
        t = frame["time"].to_numpy(float)
        axes[0].plot(t, series_for(frame, "h", args.critical), color=color, label=label)
        axes[1].plot(t, series_for(frame, "psi1", args.critical), color=color, label=label)
        if args.critical:
            # per-link logs carry both the commanded and the realised phi2
            axes[2].plot(t, series_for(frame, "phi2_commanded", True), color=color, label=f"{label}: commanded")
            axes[2].plot(t, series_for(frame, "phi2_actual", True), color=color, linestyle="--", label=f"{label}: actual")
        else:
            # only one run-wide phi2 aggregate exists
            axes[2].plot(t, series_for(frame, "phi2_commanded", False), color=color, label=label)

    for axis in axes:
        axis.axhline(0.0, color="0.4", linestyle="--", linewidth=1.0)
    if np.isfinite(safety) and not args.critical:
        axes[0].axhline(-safety, color="0.7", linestyle=":", linewidth=1.0, label=f"-safety ({safety:g} m)")

    axes[0].set_ylabel("phi0 = h  [m]")
    axes[1].set_ylabel("phi1 = psi1  [m/s]")
    axes[2].set_ylabel("phi2  [m/s^2]")
    axes[2].set_xlabel("time [s]")
    axes[0].set_title(f"HOCBF barrier state phi0 = h  ({scope})")
    axes[1].set_title(f"First-order HOCBF state phi1 = psi1  ({scope})")
    phi2_note = "; solid = commanded, dashed = actual" if args.critical else ""
    axes[2].set_title(f"Second-order HOCBF state phi2  ({scope}{phi2_note})")
    for axis in axes:
        axis.legend(fontsize=8, ncol=2)
        axis.grid(alpha=0.25)

    figure.suptitle("HOCBF layer states: residual compensation OFF vs ON", fontweight="bold")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name + ("_critical" if args.critical else "")
    out_path = args.out_dir / f"{stem}.png"
    figure.savefig(out_path, dpi=args.dpi)
    print(f"wrote {out_path}")

    # quick numeric summary of the contrast
    print(f"\n{'run':24s}  {'min h [m]':>12s}  {'min psi1 [m/s]':>15s}  {'h<0 samples':>12s}")
    for frame, label, _, _ in runs:
        h = series_for(frame, "h", args.critical)
        psi1 = series_for(frame, "psi1", args.critical)
        print(f"{label:24s}  {np.nanmin(h):12.5f}  {np.nanmin(psi1):15.5f}  {int(np.nansum(h < 0.0)):12d}")


if __name__ == "__main__":
    main()
