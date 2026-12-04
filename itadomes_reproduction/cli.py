import argparse
import os
import runpy
import sys
from pathlib import Path

MODULE_PROFILES = {
    "weather": "funcs.era5_weather",
    "paired": "funcs.paired_survey_pilot",
    "full-cohort": "funcs.reduced_household_full",
    "calibration": "funcs.setpoint_campaign",
    "stock-2021": "funcs.stock_2021",
}


def main():
    parser = argparse.ArgumentParser(
        description="Run the ita-domes manuscript or simulation profiles."
    )
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    commands = parser.add_subparsers(dest="profile")
    manuscript = commands.add_parser(
        "manuscript", help="Reproduce the verified manuscript from archived checkpoints"
    )
    manuscript.add_argument("--output", type=Path, default=Path("output/manuscript"))
    manuscript.add_argument("--tables-only", action="store_true")
    archetypes = commands.add_parser(
        "archetypes", help="Export the manuscript's demographic archetype results"
    )
    archetypes.add_argument(
        "--from-surveys",
        action="store_true",
        help="Recompute the frozen assignments from local survey records",
    )
    archetypes.add_argument(
        "--output", type=Path, default=Path("output/manuscript_archetypes")
    )
    for name in MODULE_PROFILES:
        command = commands.add_parser(
            name, help=f"Run the {name} simulation workflow", add_help=False
        )
        command.add_argument("arguments", nargs=argparse.REMAINDER)
    args, remaining = parser.parse_known_args()
    if args.profile is None:
        parser.print_help()
        return 0
    if args.profile in MODULE_PROFILES:
        os.environ["ITA_DOMES_DATASETS"] = str(args.datasets.resolve())
        sys.argv = [
            MODULE_PROFILES[args.profile],
            *sys.argv[sys.argv.index(args.profile) + 1 :],
        ]
        runpy.run_module(MODULE_PROFILES[args.profile], run_name="__main__")
        return 0
    if remaining:
        parser.error(f"unexpected arguments: {' '.join(remaining)}")
    from . import archetype_results, report

    try:
        if args.profile == "archetypes":
            if args.from_surveys:
                from .classify import run

                run(args.datasets, args.output)
            else:
                archetype_results.run(args.datasets / "manuscript", args.output)
        else:
            result = report.run(
                args.datasets / "manuscript", args.output, plots=not args.tables_only
            )
            print(
                f"2021 calibration RMS deviation: {result['relative_rms_deviation_pct']:.2f}%"
            )
    except (OSError, ValueError) as error:
        print(f"ita-domes: {error}", file=sys.stderr)
        return 1
    print(args.output.resolve())
    return 0
