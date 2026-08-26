#!/usr/bin/env python3

import argparse
import csv
import itertools
import subprocess
from pathlib import Path


SCENARIOS = ("slow", "nominal", "fast")
NORMALIZATION = {
    "position_rmse_m": 0.005,
    "position_max_error_m": 0.01,
    "commanded_torque_rms_nm": 15.0,
    "commanded_torque_max_abs_nm": 87.0,
}
WEIGHTS = {
    "position_rmse_m": 0.45,
    "position_max_error_m": 0.25,
    "commanded_torque_rms_nm": 0.15,
    "commanded_torque_max_abs_nm": 0.15,
}


def number(value):
    return f"{value:.8g}".replace(".", "p")


def read_result(path):
    with path.open(newline="") as stream:
        return next(csv.DictReader(stream))


def scenario_loss(result):
    tracking_and_effort = sum(
        WEIGHTS[name] * float(result[name]) / NORMALIZATION[name]
        for name in WEIGHTS
    )
    return (
        tracking_and_effort
        + 2.0 * float(result["commanded_torque_violation_fraction"])
        + 0.20 * float(result["peak_commanded_torque_utilization"])
        + 0.10 * float(result["joint_velocity_max_abs_rad_s"]) / 5.24
    )


def run_scenario(args, kp, kd, scenario):
    stem = f"kp{number(kp)}_kd{number(kd)}_{scenario}"
    result_path = args.output_dir / f"{stem}.csv"
    command = [
        str(args.executable),
        "--kp", *([str(kp)] * 3),
        "--kd", *([str(kd)] * 3),
        "--trajectory", "linear",
        "--linear-displacement", *map(str, args.displacement),
        "--amplitude-scale", str(args.amplitude_scale),
        "--period", str(args.period),
        "--scenario", scenario,
        "--duration", str(args.duration),
        "--run-id", stem,
        "--output", str(result_path),
    ]
    if args.orientation_kp is not None:
        command.extend(
            ["--orientation-kp", *([str(args.orientation_kp)] * 3)]
        )
    if args.orientation_kd is not None:
        command.extend(
            ["--orientation-kd", *([str(args.orientation_kd)] * 3)]
        )
    completed = subprocess.run(command, capture_output=True, text=True)
    if not result_path.exists():
        raise RuntimeError(
            completed.stderr.strip() or "Evaluator did not write a result."
        )
    result = read_result(result_path)
    result["evaluator_return_code"] = completed.returncode
    result["scenario_loss"] = scenario_loss(result)
    return result


def evaluate_candidate(args, kp, kd):
    results = [
        run_scenario(args, kp, kd, scenario)
        for scenario in SCENARIOS
    ]
    failed = sum(result["status"] != "success" for result in results)
    losses = [result["scenario_loss"] for result in results]
    score = 100.0 * failed + sum(losses) / len(losses) + max(losses)
    for result in results:
        result["candidate_score"] = score
        result["failed_scenarios"] = failed
    return results


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_results(output_dir, results):
    raw_fields = list(results[0])
    write_rows(output_dir / "evaluations.csv", results, raw_fields)

    candidates = {}
    for result in results:
        key = (float(result["kp_x"]), float(result["kd_x"]))
        candidates[key] = {
            "kp": key[0],
            "kd": key[1],
            "failed_scenarios": result["failed_scenarios"],
            "candidate_score": result["candidate_score"],
        }
    ranked = sorted(
        candidates.values(),
        key=lambda candidate: candidate["candidate_score"],
    )
    write_rows(
        output_dir / "ranked_candidates.csv",
        ranked,
        ("kp", "kd", "failed_scenarios", "candidate_score"),
    )
    return ranked


def parse_arguments():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run and rank Cartesian position PD candidates."
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=project_root / "build" / "fr3_cartesian_pd_tuning",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "logs" / "tuning" / "linear_position_search",
    )
    parser.add_argument("--mode", choices=("grid", "bayes"), default="grid")
    parser.add_argument(
        "--candidate",
        nargs=2,
        action="append",
        type=float,
        metavar=("KP", "KD"),
        help="Evaluate one exact Kp/Kd pair; repeat for more pairs.",
    )
    parser.add_argument("--kp", nargs="+", type=float)
    parser.add_argument("--kd", nargs="+", type=float)
    parser.add_argument("--kp-range", nargs=2, type=float, default=(2600, 3200))
    parser.add_argument("--kd-range", nargs=2, type=float, default=(200, 750))
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--orientation-kp", type=float)
    parser.add_argument("--orientation-kd", type=float)
    parser.add_argument(
        "--displacement",
        nargs=3,
        type=float,
        default=(0.0, 0.2, 0.0),
    )
    parser.add_argument("--amplitude-scale", type=float, default=1.0)
    parser.add_argument("--period", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=15.0)
    return parser.parse_args()


def run_grid(args):
    candidates = args.candidate
    if candidates is None:
        if not args.kp or not args.kd:
            raise ValueError(
                "Grid mode requires --candidate or both --kp and --kd."
            )
        candidates = itertools.product(args.kp, args.kd)
    results = []
    for kp, kd in candidates:
        results.extend(evaluate_candidate(args, kp, kd))
    return results


def run_bayes(args):
    from skopt import gp_minimize
    from skopt.space import Real

    seeds = ([2700, 300], [3000, 700], [3150, 500], [2850, 300])
    seeds = [
        seed for seed in seeds
        if args.kp_range[0] <= seed[0] <= args.kp_range[1]
        and args.kd_range[0] <= seed[1] <= args.kd_range[1]
    ]
    if args.calls < len(seeds) + 2:
        raise ValueError("--calls must leave room for seeded and GP evaluations.")

    evaluations = []
    trace = []

    def objective(candidate):
        kp, kd = candidate
        candidate_results = evaluate_candidate(args, kp, kd)
        evaluations.extend(candidate_results)
        score = candidate_results[0]["candidate_score"]
        trace.append({"kp": kp, "kd": kd, "candidate_score": score})
        return score

    result = gp_minimize(
        objective,
        [
            Real(*args.kp_range, name="kp"),
            Real(*args.kd_range, name="kd"),
        ],
        x0=seeds,
        n_calls=args.calls,
        n_initial_points=4,
        acq_func="EI",
        random_state=42,
    )
    write_rows(
        args.output_dir / "optimizer_trace.csv",
        trace,
        ("kp", "kd", "candidate_score"),
    )
    print(
        f"GP best observed: Kp={result.x[0]:.6g}, "
        f"Kd={result.x[1]:.6g}, score={result.fun:.6f}"
    )
    return evaluations


def main():
    args = parse_arguments()
    if args.amplitude_scale <= 0 or not any(args.displacement):
        raise ValueError(
            "Amplitude scale must be positive and displacement non-zero."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_grid(args) if args.mode == "grid" else run_bayes(args)
    ranked = write_results(args.output_dir, results)
    for candidate in ranked:
        print(
            f"Kp={candidate['kp']:g}, Kd={candidate['kd']:g}, "
            f"failed={candidate['failed_scenarios']}, "
            f"score={candidate['candidate_score']:.6f}"
        )


if __name__ == "__main__":
    main()
