"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import run_cointegration_monte_carlo, run_reference_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rscoin",
        description="Regime-switching cointegration research experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    experiment = subparsers.add_parser("experiment", help="run the reference experiment")
    experiment.add_argument("--output", type=Path, default=Path("results"))
    experiment.add_argument("--n", type=int, default=8_000)
    experiment.add_argument("--seed", type=int, default=42)
    experiment.add_argument("--replications", type=int, default=100)

    monte_carlo = subparsers.add_parser(
        "monte-carlo", help="run Engle-Granger Monte Carlo diagnostics"
    )
    monte_carlo.add_argument("--output", type=Path, default=Path("results"))
    monte_carlo.add_argument("--n", type=int, default=1_500)
    monte_carlo.add_argument("--replications", type=int, default=100)
    monte_carlo.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.command == "experiment":
        summary = run_reference_experiment(
            args.output,
            n=args.n,
            seed=args.seed,
            monte_carlo_replications=args.replications,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        results = run_cointegration_monte_carlo(
            replications=args.replications,
            n=args.n,
            seed=args.seed,
        )
        results.to_csv(args.output / "cointegration_monte_carlo.csv", index=False)
        print(results.groupby("dgp")["rejected"].mean().to_string())


if __name__ == "__main__":
    main()
