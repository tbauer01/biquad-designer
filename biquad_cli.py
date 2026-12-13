"""Design and export measured miniDSP Flex systems."""
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown", "matplotlib", "numpy", "scipy>=1.15"]
# ///

import argparse
import json
from pathlib import Path
import sys

from run_bundle import SOURCE_FILES, capture_run, stereo_input_files


COMMANDS = {
    "align-subs": "Align individual subwoofers across seats",
    "design-crossover": "Integrate mains with an already-aligned mono sub system",
    "design-system": "Align individual subs and fit the complete 2.1 system",
}
CLI_SOURCES = (*SOURCE_FILES, "biquad_cli.py", "sub_optimizer.py", "sub_report.py", "system_design.py")


def run_command(command, config_path, destination):
    from fit_report import write_report
    from flex_export import export_system_flex
    from optimizer import read_inputs
    from plot_response import SMOOTHINGS, crossover_report, draw_filters, draw_system_paths
    from sub_optimizer import fit_sub_alignment, input_files as sub_files
    from sub_report import write_sub_report
    from system_design import design_system, input_files as system_files

    sources = {"align-subs": sub_files, "design-crossover": stereo_input_files, "design-system": system_files}
    with capture_run(config_path, destination, "biquad_cli.py", input_files=sources[command],
                     source_files=CLI_SOURCES, subcommand=command) as (snapshot, output, revision):
        if command == "design-crossover":
            config, sweeps, curve = read_inputs(snapshot)
            crossover_report(config, sweeps, curve, output.with_suffix(".png"), revision)
        elif command == "align-subs":
            config = json.loads(snapshot.read_text())
            model, variants, report = fit_sub_alignment(config, snapshot.parent, revision)
            write_sub_report(output, report, model, variants)
        else:
            config = json.loads(snapshot.read_text())
            smoothing = config["crossover"].get("plot", {}).get("smoothing", "None")
            if smoothing not in SMOOTHINGS:
                raise ValueError(f"plot.smoothing must be one of {', '.join(SMOOTHINGS)}")
            system = design_system(config, snapshot.parent, revision)
            result = system.crossover
            report_path = output.with_suffix(".json")
            sub_fit = system.sub_report
            flex = export_system_flex(system.config, result, sub_fit["outputs"], report_path)
            acoustic = output.with_suffix(".png")
            filters = output.with_name(output.stem + "-filters.jpg")
            draw_system_paths(system, acoustic)
            draw_filters(result, flex, filters, sub_fit["outputs"])
            write_sub_report(output.with_name("sub-alignment.html"), sub_fit, system.sub_model,
                             system.sub_variants, export=False)
            report = {**result.report, "smoothing": smoothing, "flex_export": flex, "reproduction": revision}
            write_report(report_path, report, [
                ("Predicted left-only, right-only, centered and individual subs", acoustic),
                ("Electrical filters and output paths", filters),
            ])
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(prog="biquad-designer", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in COMMANDS.items():
        subparser = subparsers.add_parser(command, description=help_text, help=help_text)
        subparser.add_argument("config", type=Path, help="JSON design configuration")
        subparser.add_argument("--output", type=Path, default=Path("results") / f"{command}.html",
                               help="HTML report name and parent directory for the timestamped run")
    args = parser.parse_args(argv)
    if args.output.suffix != ".html":
        parser.error("--output must end in .html")
    if args.command == "design-system" and args.output.stem == "sub-alignment":
        parser.error("Use a different report name. sub-alignment.html is reserved for the intermediate report.")
    try:
        output = run_command(args.command, args.config, args.output)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"biquad-designer: {error}\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
